APP := llamarun
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo "dev")
LDFLAGS := -s -w -X main.version=$(VERSION)

.PHONY: apply-patches test vet build build-all clean

apply-patches:
	bash ./scripts/apply_patches.sh --patches-dir patches --skip-applied

test: apply-patches
	go test -race -v ./...

vet:
	go vet ./...

build: apply-patches
	CGO_ENABLED=0 go build -ldflags="$(LDFLAGS)" -o bin/$(APP) ./cmd/llamarun

build-all: apply-patches
	mkdir -p dist
	CGO_ENABLED=0 GOOS=linux   GOARCH=amd64 go build -ldflags="$(LDFLAGS)" -o dist/$(APP)-linux-amd64 ./cmd/llamarun
	CGO_ENABLED=0 GOOS=linux   GOARCH=arm64 go build -ldflags="$(LDFLAGS)" -o dist/$(APP)-linux-arm64 ./cmd/llamarun
	CGO_ENABLED=0 GOOS=darwin  GOARCH=amd64 go build -ldflags="$(LDFLAGS)" -o dist/$(APP)-darwin-amd64 ./cmd/llamarun
	CGO_ENABLED=0 GOOS=darwin  GOARCH=arm64 go build -ldflags="$(LDFLAGS)" -o dist/$(APP)-darwin-arm64 ./cmd/llamarun
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -ldflags="$(LDFLAGS)" -o dist/$(APP)-windows-amd64.exe ./cmd/llamarun
	CGO_ENABLED=0 GOOS=windows GOARCH=arm64 go build -ldflags="$(LDFLAGS)" -o dist/$(APP)-windows-arm64.exe ./cmd/llamarun

clean:
	rm -rf bin dist
