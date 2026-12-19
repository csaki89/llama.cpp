#pragma once

#include "common.cuh"

// the host exchange (dual-buffer fork, the expert cache's CPU helper): ggml_host_send, ggml_host_recv
void ggml_cuda_op_host_send(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_host_recv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// host memory for the exchange: pinned, fine-grained (coherent while a kernel runs), the device uses the host pointer;
// nullptr if the device cannot (the device pointer differs, or the allocation failed)
void * ggml_cuda_host_xchg_alloc(int device, size_t size);
void   ggml_cuda_host_xchg_free(void * ptr);
