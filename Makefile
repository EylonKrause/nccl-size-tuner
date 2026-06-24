# Standalone build for the size-aware NCCL tuner plugin.
# Pure C compiled against the vendored NCCL tuner ABI headers in nccl/ — no
# CUDA toolkit or NCCL build tree required.
CC ?= gcc

build: libnccl-tuner-eylon.so

libnccl-tuner-eylon.so: plugin.c
	$(CC) -Inccl -fPIC -shared -Wall -o $@ $<

clean:
	rm -f libnccl-tuner-eylon.so

.PHONY: build clean
