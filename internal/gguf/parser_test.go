package gguf

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func writeGGUFString(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

func writeKVString(buf *bytes.Buffer, key, val string) {
	writeGGUFString(buf, key)
	_ = binary.Write(buf, binary.LittleEndian, ggufTypeString)
	writeGGUFString(buf, val)
}

func writeKVUint32(buf *bytes.Buffer, key string, val uint32) {
	writeGGUFString(buf, key)
	_ = binary.Write(buf, binary.LittleEndian, ggufTypeUint32)
	_ = binary.Write(buf, binary.LittleEndian, val)
}

func TestParseReaderSyntheticGGUF(t *testing.T) {
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3)) // version 3
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1)) // 1 tensor
	_ = binary.Write(&buf, binary.LittleEndian, uint64(5)) // 5 kv pairs

	writeKVString(&buf, "general.architecture", "inkling2")
	writeKVString(&buf, "general.name", "Inkling-2-Mini")
	writeKVUint32(&buf, "inkling2.block_count", 24)
	writeKVUint32(&buf, "inkling2.expert_count", 128)
	writeKVUint32(&buf, "inkling2.context_length", 131072)

	// Add 1 expert tensor for blk.6 (~450 MiB in Q3_K)
	writeGGUFString(&buf, "blk.6.ffn_gate_exps.weight")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(2))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1024*1024))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(900))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(18)) // IQ3_XXS
	_ = binary.Write(&buf, binary.LittleEndian, uint64(0))

	info, err := ParseReader(&buf)
	if err != nil {
		t.Fatalf("ParseReader failed: %v", err)
	}
	if info.Architecture != "inkling2" {
		t.Fatalf("expected architecture inkling2, got %q", info.Architecture)
	}
	if !info.IsMoE || info.ExpertCount != 128 {
		t.Fatalf("expected MoE with 128 experts, got IsMoE=%v experts=%d", info.IsMoE, info.ExpertCount)
	}
	if !info.HasLoopedLayers || info.LoopStartLayer != 6 || info.LoopEndLayer != 17 {
		t.Fatalf("expected looped layers 6..17, got %+v", info)
	}
	if info.EstimatedLayerMiB != 450 {
		t.Fatalf("expected EstimatedLayerMiB=450, got %d", info.EstimatedLayerMiB)
	}
}

func TestParseReaderRejectsInvalidMagic(t *testing.T) {
	_, err := ParseReader(bytes.NewReader([]byte("NOPE0000")))
	if err == nil {
		t.Fatal("expected error for non-GGUF header")
	}
}
