package gguf

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// GGUF metadata value types per the GGUF v2/v3 specification.
const (
	ggufTypeUint8   uint32 = 0
	ggufTypeInt8    uint32 = 1
	ggufTypeUint16  uint32 = 2
	ggufTypeInt16   uint32 = 3
	ggufTypeUint32  uint32 = 4
	ggufTypeInt32   uint32 = 5
	ggufTypeFloat32 uint32 = 6
	ggufTypeBool    uint32 = 7
	ggufTypeString  uint32 = 8
	ggufTypeArray   uint32 = 9
	ggufTypeUint64  uint32 = 10
	ggufTypeInt64   uint32 = 11
	ggufTypeFloat64 uint32 = 12
)

// ModelInfo summarizes architectural and memory characteristics extracted from a GGUF header.
type ModelInfo struct {
	FilePath          string
	FileName          string
	FileSizeBytes     int64
	Version           uint32
	Architecture      string
	Name              string
	BlockCount        int
	ContextLength     int
	ExpertCount       int
	ExpertUsedCount   int
	IsMoE             bool
	HasLoopedLayers   bool
	LoopStartLayer    int
	LoopEndLayer      int
	LoopRepeats       int
	BlockExpertBytes  map[int]uint64
	NonExpertBytes    uint64
	EstimatedLayerMiB int
}

var blkRegex = regexp.MustCompile("^blk\\.(\\d+)\\.")

// FallbackInfo builds conservative metadata when a GGUF file is not yet available on disk.
func FallbackInfo(path string) ModelInfo {
	var size int64
	if st, err := os.Stat(path); err == nil {
		size = st.Size()
	}
	name := filepath.Base(path)
	lower := strings.ToLower(name)
	isInkling := strings.Contains(lower, "inkling")
	info := ModelInfo{
		FilePath:          path,
		FileName:          name,
		FileSizeBytes:     size,
		Architecture:      "unknown",
		Name:              name,
		BlockCount:        24,
		ContextLength:     32768,
		BlockExpertBytes:  map[int]uint64{},
		EstimatedLayerMiB: 450,
	}
	if isInkling {
		info.Architecture = "inkling2"
		info.IsMoE = true
		info.ExpertCount = 128
		info.ExpertUsedCount = 8
		info.HasLoopedLayers = true
		info.LoopStartLayer = 6
		info.LoopEndLayer = 17
		info.LoopRepeats = 3
		info.ContextLength = 131072
	}
	return info
}

// Inspect reads a GGUF file header and tensor directory from disk in milliseconds.
func Inspect(path string) (ModelInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return ModelInfo{}, err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return ModelInfo{}, err
	}

	info, err := ParseReader(bufio.NewReader(f))
	if err != nil {
		return ModelInfo{}, err
	}
	info.FilePath = path
	info.FileName = filepath.Base(path)
	info.FileSizeBytes = st.Size()
	if info.Name == "" {
		info.Name = info.FileName
	}
	return info, nil
}

// ParseReader decodes a GGUF v2/v3 stream into ModelInfo.
func ParseReader(r io.Reader) (ModelInfo, error) {
	magic := make([]byte, 4)
	if _, err := io.ReadFull(r, magic); err != nil {
		return ModelInfo{}, fmt.Errorf("read GGUF magic: %w", err)
	}
	if string(magic) != "GGUF" {
		return ModelInfo{}, errors.New("invalid GGUF magic header")
	}

	var version uint32
	if err := binary.Read(r, binary.LittleEndian, &version); err != nil {
		return ModelInfo{}, err
	}
	if version < 2 || version > 3 {
		return ModelInfo{}, fmt.Errorf("unsupported GGUF version %d", version)
	}

	var tensorCount uint64
	var kvCount uint64
	if err := binary.Read(r, binary.LittleEndian, &tensorCount); err != nil {
		return ModelInfo{}, err
	}
	if err := binary.Read(r, binary.LittleEndian, &kvCount); err != nil {
		return ModelInfo{}, err
	}

	kv := make(map[string]any, kvCount)
	for i := uint64(0); i < kvCount; i++ {
		key, err := readString(r)
		if err != nil {
			return ModelInfo{}, fmt.Errorf("read kv key %d: %w", i, err)
		}
		var valType uint32
		if err := binary.Read(r, binary.LittleEndian, &valType); err != nil {
			return ModelInfo{}, fmt.Errorf("read kv type for %s: %w", key, err)
		}
		val, err := readValue(r, valType)
		if err != nil {
			return ModelInfo{}, fmt.Errorf("read kv value for %s: %w", key, err)
		}
		// Keep scalar metadata; drop large vocabulary arrays to keep memory tiny.
		if valType != ggufTypeArray {
			kv[key] = val
		}
	}

	info := ModelInfo{
		Version:          version,
		BlockExpertBytes: make(map[int]uint64),
	}

	if arch, ok := kv["general.architecture"].(string); ok {
		info.Architecture = arch
	}
	if name, ok := kv["general.name"].(string); ok {
		info.Name = name
	}

	archPrefix := info.Architecture
	if archPrefix == "" {
		archPrefix = "llama"
	}
	info.BlockCount = intFromKV(kv, archPrefix+".block_count", 24)
	info.ContextLength = intFromKV(kv, archPrefix+".context_length", 32768)
	info.ExpertCount = intFromKV(kv, archPrefix+".expert_count", 0)
	info.ExpertUsedCount = intFromKV(kv, archPrefix+".expert_used_count", 0)
	info.IsMoE = info.ExpertCount > 1

	// Detect looped-layer architectures (e.g. Inkling 2 Mini middle layers 6..17 x3)
	loopRepeats := intFromKV(kv, archPrefix+".loop_repeats", 0)
	if loopRepeats > 1 {
		info.HasLoopedLayers = true
		info.LoopRepeats = loopRepeats
		info.LoopStartLayer = intFromKV(kv, archPrefix+".loop_start_layer", 6)
		info.LoopEndLayer = intFromKV(kv, archPrefix+".loop_end_layer", 17)
	} else if strings.Contains(strings.ToLower(info.Architecture+" "+info.Name), "inkling") {
		info.HasLoopedLayers = true
		info.LoopStartLayer = 6
		info.LoopEndLayer = 17
		info.LoopRepeats = 3
	}

	// Read tensor headers to estimate exact MiB per block.
	for i := uint64(0); i < tensorCount; i++ {
		tName, err := readString(r)
		if err != nil {
			break
		}
		var nDims uint32
		if err := binary.Read(r, binary.LittleEndian, &nDims); err != nil {
			break
		}
		var elements uint64 = 1
		for d := uint32(0); d < nDims; d++ {
			var dim uint64
			if err := binary.Read(r, binary.LittleEndian, &dim); err != nil {
				break
			}
			elements *= dim
		}
		var ggmlType uint32
		if err := binary.Read(r, binary.LittleEndian, &ggmlType); err != nil {
			break
		}
		var offset uint64
		if err := binary.Read(r, binary.LittleEndian, &offset); err != nil {
			break
		}

		approxBytes := estimateTensorBytes(elements, ggmlType)
		if m := blkRegex.FindStringSubmatch(tName); len(m) == 2 && strings.Contains(tName, "_exps") {
			blkIdx, _ := strconv.Atoi(m[1])
			info.BlockExpertBytes[blkIdx] += approxBytes
			info.IsMoE = true
		} else {
			info.NonExpertBytes += approxBytes
		}
	}

	if len(info.BlockExpertBytes) > 0 {
		var sum uint64
		for _, b := range info.BlockExpertBytes {
			sum += b
		}
		avgBytes := sum / uint64(len(info.BlockExpertBytes))
		info.EstimatedLayerMiB = int(avgBytes / (1024 * 1024))
	}
	if info.EstimatedLayerMiB <= 0 {
		info.EstimatedLayerMiB = 450
	}

	return info, nil
}

func estimateTensorBytes(elements uint64, ggmlType uint32) uint64 {
	// Approximate bits-per-weight for common GGML quantization types.
	switch ggmlType {
	case 0: // F32
		return elements * 4
	case 1: // F16
		return elements * 2
	case 8: // Q8_0
		return elements * 9 / 8
	case 12, 13, 23: // Q4_K, IQ4_XS
		return elements * 5 / 8
	case 11, 18, 19: // Q3_K, IQ3_XXS, IQ3_S
		return elements * 4 / 8
	case 10, 16, 17: // Q2_K, IQ2_XXS
		return elements * 3 / 8
	default:
		return elements * 5 / 8
	}
}

func intFromKV(kv map[string]any, key string, fallback int) int {
	raw, ok := kv[key]
	if !ok {
		return fallback
	}
	switch v := raw.(type) {
	case uint32:
		return int(v)
	case int32:
		return int(v)
	case uint64:
		return int(v)
	case int64:
		return int(v)
	default:
		return fallback
	}
}

func readString(r io.Reader) (string, error) {
	var length uint64
	if err := binary.Read(r, binary.LittleEndian, &length); err != nil {
		return "", err
	}
	if length > 16*1024*1024 {
		return "", fmt.Errorf("string length %d exceeds safety bound", length)
	}
	buf := make([]byte, length)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func readValue(r io.Reader, valType uint32) (any, error) {
	switch valType {
	case ggufTypeUint8:
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeInt8:
		var v int8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeUint16:
		var v uint16
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeInt16:
		var v int16
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeUint32:
		var v uint32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeInt32:
		var v int32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeFloat32:
		var v float32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeBool:
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v != 0, err
	case ggufTypeString:
		return readString(r)
	case ggufTypeUint64:
		var v uint64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeInt64:
		var v int64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeFloat64:
		var v float64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufTypeArray:
		var elemType uint32
		var count uint64
		if err := binary.Read(r, binary.LittleEndian, &elemType); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
			return nil, err
		}
		for i := uint64(0); i < count; i++ {
			if _, err := readValue(r, elemType); err != nil {
				return nil, err
			}
		}
		return nil, nil
	default:
		return nil, fmt.Errorf("unknown GGUF metadata type %d", valType)
	}
}
