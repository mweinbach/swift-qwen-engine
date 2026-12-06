#ifndef QWEN_CUDA_BRIDGE_H
#define QWEN_CUDA_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t QwenDevicePtr;
typedef void* QwenStream;
typedef void* QwenEvent;
typedef void* QwenModule;
typedef void* QwenFunction;
typedef void* QwenCublasHandle;
typedef void* QwenGraph;
typedef void* QwenGraphExec;
typedef void* QwenFileHandle;

typedef struct {
    char name[128];
    int32_t major;
    int32_t minor;
    int32_t sm_count;
    int32_t l2_cache_bytes;
    int32_t is_integrated;
    int32_t mem_bus_width_bits;
    int32_t mem_clock_khz;
    uint64_t total_vram;
    uint64_t free_vram;
    int32_t driver_version;
} QwenGpuInfo;

typedef struct {
    int32_t ok;
    uint32_t gpu_util_pct;
    uint32_t mem_util_pct;
    uint32_t temp_c;
    uint32_t power_mw;
    uint32_t power_limit_mw;
    uint32_t sm_clock_mhz;
    uint32_t mem_clock_mhz;
    uint64_t mem_used_bytes;
    uint64_t mem_total_bytes;
    uint64_t mem_free_bytes;
} QwenNvmlStats;

// CUDA Driver + NVRTC + cuBLAS + NVML initialization
int32_t qwen_cuda_init(int32_t device_ordinal, QwenGpuInfo* out_info, char* err_buf, size_t err_cap);
int32_t qwen_cuda_mem_info(uint64_t* out_free, uint64_t* out_total);
int32_t qwen_nvml_poll(int32_t device_ordinal, QwenNvmlStats* out_stats);

// Memory management
int32_t qwen_cuda_alloc(uint64_t bytes, QwenDevicePtr* out_ptr);
int32_t qwen_cuda_free(QwenDevicePtr ptr);
int32_t qwen_cuda_memset_zero(QwenDevicePtr ptr, uint64_t bytes, QwenStream stream);
int32_t qwen_cuda_alloc_pinned(uint64_t bytes, void** out_host_ptr);
int32_t qwen_cuda_free_pinned(void* host_ptr);
int32_t qwen_cuda_memcpy_h2d(QwenDevicePtr dst, const void* src, uint64_t bytes);
int32_t qwen_cuda_memcpy_h2d_async(QwenDevicePtr dst, const void* src, uint64_t bytes, QwenStream stream);
int32_t qwen_cuda_memcpy_d2h(void* dst, QwenDevicePtr src, uint64_t bytes);
int32_t qwen_cuda_memcpy_d2h_async(void* dst, QwenDevicePtr src, uint64_t bytes, QwenStream stream);
int32_t qwen_cuda_memcpy_d2d_async(QwenDevicePtr dst, QwenDevicePtr src, uint64_t bytes, QwenStream stream);

// Streams & Events
int32_t qwen_cuda_stream_create(QwenStream* out_stream);
int32_t qwen_cuda_stream_destroy(QwenStream stream);
int32_t qwen_cuda_stream_sync(QwenStream stream);
int32_t qwen_cuda_event_create(QwenEvent* out_event);
int32_t qwen_cuda_event_destroy(QwenEvent event);
int32_t qwen_cuda_event_record(QwenEvent event, QwenStream stream);
int32_t qwen_cuda_event_sync(QwenEvent event);
int32_t qwen_cuda_event_elapsed_ms(QwenEvent start, QwenEvent end, float* out_ms);

// CUDA Graphs
int32_t qwen_cuda_graph_begin_capture(QwenStream stream);
int32_t qwen_cuda_graph_end_capture(QwenStream stream, QwenGraph* out_graph);
int32_t qwen_cuda_graph_instantiate(QwenGraph graph, QwenGraphExec* out_exec);
int32_t qwen_cuda_graph_launch(QwenGraphExec exec, QwenStream stream);
int32_t qwen_cuda_graph_destroy(QwenGraph graph);
int32_t qwen_cuda_graph_exec_destroy(QwenGraphExec exec);

// NVRTC compilation + Module loading + Kernel launch
int32_t qwen_nvrtc_compile_cubin(
    const char* cu_source,
    const char* arch, // e.g. "sm_120a"
    uint8_t** out_cubin,
    size_t* out_cubin_len,
    char* log_buf,
    size_t log_cap
);
void qwen_nvrtc_free_buffer(uint8_t* buf);

int32_t qwen_cuda_module_load_data(const void* image, QwenModule* out_mod);
int32_t qwen_cuda_module_unload(QwenModule mod);
int32_t qwen_cuda_module_get_function(QwenModule mod, const char* name, QwenFunction* out_fn);

int32_t qwen_cuda_launch(
    QwenFunction fn,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t block_y, uint32_t block_z,
    uint32_t shared_mem_bytes,
    QwenStream stream,
    void** kernel_params
);

// cuBLAS BF16 Tensor Core GEMM (Row-major wrapper: C[M, N] = alpha * A[M, K] @ B^T[K, N] + beta * C[M, N])
int32_t qwen_cublas_create(QwenCublasHandle* out_handle);
int32_t qwen_cublas_destroy(QwenCublasHandle handle);
int32_t qwen_cublas_set_stream(QwenCublasHandle handle, QwenStream stream);

/// Row-major BF16 GEMM: C[M, N] (bf16 or f32) = alpha * A[M, K] (bf16) @ W[N, K]^T (bf16) + beta * C[M, N]
/// Uses native Blackwell BF16 Tensor Cores with FP32 accumulation!
int32_t qwen_cublas_gemm_bf16_nt(
    QwenCublasHandle handle,
    int32_t m, int32_t n, int32_t k,
    float alpha, float beta,
    QwenDevicePtr a_bf16,
    QwenDevicePtr w_bf16,
    QwenDevicePtr c_out,
    int32_t c_is_f32
);

// Win32 High-Performance Storage I/O (Direct SSD / Random Access / Memory Mapping)
QwenFileHandle qwen_file_open_random(const char* path, int32_t direct_no_buffering);
void qwen_file_close(QwenFileHandle h);
int32_t qwen_file_pread(QwenFileHandle h, uint64_t offset, void* dst, uint32_t len);
int32_t qwen_file_pread_direct_aligned(QwenFileHandle h, uint64_t offset, void* dst, uint32_t len, uint8_t* aligned_4k_scratch);
int32_t qwen_file_pread_batch(
    const QwenFileHandle* handles,
    const uint64_t* offsets,
    uint8_t* const* dsts,
    uint32_t len,
    int32_t count,
    int32_t direct_no_buffering
);

typedef struct {
    void* file_handle;
    void* map_handle;
    const uint8_t* view;
    uint64_t size;
} QwenMmap;

int32_t qwen_mmap_open(const char* path, QwenMmap* out_map);
void qwen_mmap_close(QwenMmap* map);

// Win32 Winsock2 minimal blocking HTTP server socket helpers for OpenAI API
int32_t qwen_net_init(void);
int64_t qwen_net_listen(const char* host, uint16_t port);
int64_t qwen_net_accept(int64_t listen_sock);
int32_t qwen_net_recv(int64_t sock, uint8_t* buf, int32_t cap);
int32_t qwen_net_send_all(int64_t sock, const uint8_t* buf, int32_t len);
void qwen_net_close(int64_t sock);

#ifdef __cplusplus
}
#endif

#endif
