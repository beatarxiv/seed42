ifeq ($(origin CC), default)
CC := gcc
endif
CFLAGS ?= -O3 -fopenmp -Wall -Wextra
LDLIBS ?= -lm
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -arch=native

TOOLS := rseed_scan rseed_index numpy_index rseed_deep rseed_stride rseed_filter rseed_fold_any rseed_int rseed_sorted
SEQINDEX_TOOLS := rseed_index numpy_index rseed_deep rseed_stride rseed_filter rseed_fold_any
CUDA_TOOLS := rseed_deep_cuda numpy_deep_cuda seasonal_corr_cuda

.PHONY: all cuda clean

all: $(TOOLS)

rseed_scan: rseed_scan.c
	$(CC) $(CFLAGS) -o $@ $<

$(SEQINDEX_TOOLS): %: %.c seqindex.h
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

rseed_int: rseed_int.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

rseed_sorted: rseed_sorted.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

cuda:
	@if command -v $(NVCC) >/dev/null 2>&1; then \
		$(MAKE) $(CUDA_TOOLS); \
	else \
		echo "nvcc not found; skipping $(CUDA_TOOLS)" >&2; \
	fi

rseed_deep_cuda: rseed_deep_cuda.cu seqindex.h
	$(CC) $(CFLAGS) -x c -c -o rseed_deep_cuda_index.o rseed_deep_cuda.cu
	$(NVCC) $(NVCCFLAGS) -o $@ rseed_deep_cuda.cu rseed_deep_cuda_index.o $(LDLIBS)
	rm -f rseed_deep_cuda_index.o

numpy_deep_cuda: numpy_deep_cuda.cu seqindex.h
	$(CC) $(CFLAGS) -x c -c -o numpy_deep_cuda_index.o numpy_deep_cuda.cu
	$(NVCC) $(NVCCFLAGS) -o $@ numpy_deep_cuda.cu numpy_deep_cuda_index.o $(LDLIBS)
	rm -f numpy_deep_cuda_index.o

seasonal_corr_cuda: seasonal_corr_cuda.cu
	$(NVCC) $(NVCCFLAGS) -o $@ seasonal_corr_cuda.cu $(LDLIBS)

clean:
	rm -f $(TOOLS) $(CUDA_TOOLS) rseed_deep_cuda_index.o numpy_deep_cuda_index.o
