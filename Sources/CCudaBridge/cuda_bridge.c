#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <signal.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cuda_bridge.h"

// ---- Platform Dynamic Library & TLS Abstractions ----
#ifdef _WIN32
typedef HMODULE QwenLibHandle;
#define QWEN_TLS __declspec(thread)
#define QWEN_FORCEINLINE __forceinline
static void* qwen_dlsym(QwenLibHandle h, const char* sym) {
    return (void*)GetProcAddress(h, sym);
}
#else
typedef void* QwenLibHandle;
#define QWEN_TLS _Thread_local
#define QWEN_FORCEINLINE static inline __attribute__((always_inline))
static void* qwen_dlsym(QwenLibHandle h, const char* sym) {
    return dlsym(h, sym);
}
#endif

// ---- Minimal CUDA Driver API ABI ----
typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* CUevent;
typedef void* CUgraph;
typedef void* CUgraphExec;

#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_INTEGRATED 18
#define CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE 36
#define CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH 37
#define CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE 38
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_MEMHOSTALLOC_PORTABLE 0x01
#define CU_MEMHOSTALLOC_DEVICEMAP 0x02
#define CU_STREAM_NON_BLOCKING 0x01
#define CU_EVENT_DEFAULT 0x0
#define CU_STREAM_CAPTURE_MODE_THREAD_LOCAL 1

typedef CUresult (*pfn_cuInit)(unsigned int);
typedef CUresult (*pfn_cuDriverGetVersion)(int*);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice*, int);
typedef CUresult (*pfn_cuDeviceGetName)(char*, int, CUdevice);
typedef CUresult (*pfn_cuDeviceTotalMem_v2)(size_t*, CUdevice);
typedef CUresult (*pfn_cuDeviceGetAttribute)(int*, int, CUdevice);
typedef CUresult (*pfn_cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
typedef CUresult (*pfn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*pfn_cuMemGetInfo_v2)(size_t*, size_t*);
typedef CUresult (*pfn_cuMemAlloc_v2)(uint64_t*, size_t);
typedef CUresult (*pfn_cuMemFree_v2)(uint64_t);
typedef CUresult (*pfn_cuMemsetD8Async)(uint64_t, unsigned char, size_t, CUstream);
typedef CUresult (*pfn_cuMemHostAlloc)(void**, size_t, unsigned int);
typedef CUresult (*pfn_cuMemFreeHost)(void*);
typedef CUresult (*pfn_cuMemcpyHtoD_v2)(uint64_t, const void*, size_t);
typedef CUresult (*pfn_cuMemcpyHtoDAsync_v2)(uint64_t, const void*, size_t, CUstream);
typedef CUresult (*pfn_cuMemcpyDtoH_v2)(void*, uint64_t, size_t);
typedef CUresult (*pfn_cuMemcpyDtoHAsync_v2)(void*, uint64_t, size_t, CUstream);
typedef CUresult (*pfn_cuMemcpyDtoDAsync_v2)(uint64_t, uint64_t, size_t, CUstream);
typedef CUresult (*pfn_cuStreamCreate)(CUstream*, unsigned int);
typedef CUresult (*pfn_cuStreamDestroy_v2)(CUstream);
typedef CUresult (*pfn_cuStreamSynchronize)(CUstream);
typedef CUresult (*pfn_cuEventCreate)(CUevent*, unsigned int);
typedef CUresult (*pfn_cuEventDestroy_v2)(CUevent);
typedef CUresult (*pfn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*pfn_cuEventSynchronize)(CUevent);
typedef CUresult (*pfn_cuEventElapsedTime)(float*, CUevent, CUevent);
typedef CUresult (*pfn_cuStreamBeginCapture_v2)(CUstream, int);
typedef CUresult (*pfn_cuStreamEndCapture)(CUstream, CUgraph*);
typedef CUresult (*pfn_cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, uint64_t);
typedef CUresult (*pfn_cuGraphLaunch)(CUgraphExec, CUstream);
typedef CUresult (*pfn_cuGraphDestroy)(CUgraph);
typedef CUresult (*pfn_cuGraphExecDestroy)(CUgraphExec);
typedef CUresult (*pfn_cuModuleLoadData)(CUmodule*, const void*);
typedef CUresult (*pfn_cuModuleUnload)(CUmodule);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (*pfn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                     unsigned int, unsigned int, unsigned int,
                                     unsigned int, CUstream, void**, void**);

// ---- NVRTC API ----
typedef int nvrtcResult;
typedef void* nvrtcProgram;
typedef nvrtcResult (*pfn_nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
typedef nvrtcResult (*pfn_nvrtcDestroyProgram)(nvrtcProgram*);
typedef nvrtcResult (*pfn_nvrtcCompileProgram)(nvrtcProgram, int, const char* const*);
typedef nvrtcResult (*pfn_nvrtcGetProgramLogSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*pfn_nvrtcGetProgramLog)(nvrtcProgram, char*);
typedef nvrtcResult (*pfn_nvrtcGetCUBINSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*pfn_nvrtcGetCUBIN)(nvrtcProgram, char*);

// ---- cuBLAS API ----
typedef int cublasStatus_t;
typedef void* cublasHandle_t;
#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1
#define CUDA_R_32F 0
#define CUDA_R_16BF 14
#define CUBLAS_COMPUTE_32F 68
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP 99

typedef cublasStatus_t (*pfn_cublasCreate_v2)(cublasHandle_t*);
typedef cublasStatus_t (*pfn_cublasDestroy_v2)(cublasHandle_t);
typedef cublasStatus_t (*pfn_cublasSetStream_v2)(cublasHandle_t, CUstream);
typedef cublasStatus_t (*pfn_cublasGemmEx)(
    cublasHandle_t, int, int, int, int, int,
    const void*, const void*, int, int,
    const void*, int, int,
    const void*, void*, int, int,
    int, int
);

// ---- NVML API ----
typedef int nvmlReturn_t;
typedef void* nvmlDevice_t;
typedef struct { unsigned int gpu; unsigned int memory; } nvmlUtilization_t;
typedef struct { uint64_t total; uint64_t free; uint64_t used; } nvmlMemory_t;
typedef nvmlReturn_t (*pfn_nvmlInit_v2)(void);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetHandleByIndex_v2)(unsigned int, nvmlDevice_t*);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetUtilizationRates)(nvmlDevice_t, nvmlUtilization_t*);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetTemperature)(nvmlDevice_t, int, unsigned int*);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetPowerUsage)(nvmlDevice_t, unsigned int*);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetEnforcedPowerLimit)(nvmlDevice_t, unsigned int*);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetClockInfo)(nvmlDevice_t, int, unsigned int*);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetMemoryInfo)(nvmlDevice_t, nvmlMemory_t*);

static struct {
    int initialized;
    QwenLibHandle hCuda;
    QwenLibHandle hNvrtc;
    QwenLibHandle hCublas;
    QwenLibHandle hNvml;
    CUcontext ctx;

    pfn_cuInit cuInit;
    pfn_cuDriverGetVersion cuDriverGetVersion;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuDeviceGetName cuDeviceGetName;
    pfn_cuDeviceTotalMem_v2 cuDeviceTotalMem_v2;
    pfn_cuDeviceGetAttribute cuDeviceGetAttribute;
    pfn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    pfn_cuCtxSetCurrent cuCtxSetCurrent;
    pfn_cuMemGetInfo_v2 cuMemGetInfo_v2;
    pfn_cuMemAlloc_v2 cuMemAlloc_v2;
    pfn_cuMemFree_v2 cuMemFree_v2;
    pfn_cuMemsetD8Async cuMemsetD8Async;
    pfn_cuMemHostAlloc cuMemHostAlloc;
    pfn_cuMemFreeHost cuMemFreeHost;
    pfn_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2;
    pfn_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync_v2;
    pfn_cuMemcpyDtoH_v2 cuMemcpyDtoH_v2;
    pfn_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync_v2;
    pfn_cuMemcpyDtoDAsync_v2 cuMemcpyDtoDAsync_v2;
    pfn_cuStreamCreate cuStreamCreate;
    pfn_cuStreamDestroy_v2 cuStreamDestroy_v2;
    pfn_cuStreamSynchronize cuStreamSynchronize;
    pfn_cuEventCreate cuEventCreate;
    pfn_cuEventDestroy_v2 cuEventDestroy_v2;
    pfn_cuEventRecord cuEventRecord;
    pfn_cuEventSynchronize cuEventSynchronize;
    pfn_cuEventElapsedTime cuEventElapsedTime;
    pfn_cuStreamBeginCapture_v2 cuStreamBeginCapture_v2;
    pfn_cuStreamEndCapture cuStreamEndCapture;
    pfn_cuGraphInstantiateWithFlags cuGraphInstantiateWithFlags;
    pfn_cuGraphLaunch cuGraphLaunch;
    pfn_cuGraphDestroy cuGraphDestroy;
    pfn_cuGraphExecDestroy cuGraphExecDestroy;
    pfn_cuModuleLoadData cuModuleLoadData;
    pfn_cuModuleUnload cuModuleUnload;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuLaunchKernel cuLaunchKernel;

    pfn_nvrtcCreateProgram nvrtcCreateProgram;
    pfn_nvrtcDestroyProgram nvrtcDestroyProgram;
    pfn_nvrtcCompileProgram nvrtcCompileProgram;
    pfn_nvrtcGetProgramLogSize nvrtcGetProgramLogSize;
    pfn_nvrtcGetProgramLog nvrtcGetProgramLog;
    pfn_nvrtcGetCUBINSize nvrtcGetCUBINSize;
    pfn_nvrtcGetCUBIN nvrtcGetCUBIN;

    pfn_cublasCreate_v2 cublasCreate_v2;
    pfn_cublasDestroy_v2 cublasDestroy_v2;
    pfn_cublasSetStream_v2 cublasSetStream_v2;
    pfn_cublasGemmEx cublasGemmEx;

    int nvml_ok;
    pfn_nvmlInit_v2 nvmlInit_v2;
    pfn_nvmlDeviceGetHandleByIndex_v2 nvmlDeviceGetHandleByIndex_v2;
    pfn_nvmlDeviceGetUtilizationRates nvmlDeviceGetUtilizationRates;
    pfn_nvmlDeviceGetTemperature nvmlDeviceGetTemperature;
    pfn_nvmlDeviceGetPowerUsage nvmlDeviceGetPowerUsage;
    pfn_nvmlDeviceGetEnforcedPowerLimit nvmlDeviceGetEnforcedPowerLimit;
    pfn_nvmlDeviceGetClockInfo nvmlDeviceGetClockInfo;
    pfn_nvmlDeviceGetMemoryInfo nvmlDeviceGetMemoryInfo;
} g = {0};

static QWEN_TLS CUcontext tls_ctx = NULL;

#ifdef _WIN32
static __forceinline void ensure_ctx(void) {
#else
static inline __attribute__((always_inline)) void ensure_ctx(void) {
#endif
    if (tls_ctx != g.ctx && g.ctx) {
        g.cuCtxSetCurrent(g.ctx);
        tls_ctx = g.ctx;
    }
}

#ifdef _WIN32
static QwenLibHandle try_load_win_dll_from_dir(const char* dir, const char* name) {
    char full[512];
    snprintf(full, sizeof(full), "%s\\%s", dir, name);
    HMODULE m = LoadLibraryExA(full, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (m) {
        // Ensure sibling runtime DLLs (e.g. nvrtc-builtins64_135.dll, cublasLt64_13.dll) resolve cleanly
        SetDllDirectoryA(dir);
    }
    return m;
}

static QwenLibHandle load_cuda_lib_candidates(const char* const* names, int count) {
    const char* cuda_path = getenv("CUDA_PATH");
    const char* user_profile = getenv("USERPROFILE");
    const char* local_app = getenv("LOCALAPPDATA");
    char exe_dir[512] = {0};
    DWORD exe_len = GetModuleFileNameA(NULL, exe_dir, (DWORD)(sizeof(exe_dir) - 1));
    if (exe_len > 0) {
        char* slash = strrchr(exe_dir, '\\');
        if (slash) *slash = '\0';
        else exe_dir[0] = '\0';
    }
    const char* subdirs[] = { "bin\\arm64", "bin\\x64", "bin" };
    const char* vers[] = { "v13.5", "v13.4", "v13.2", "v13.1", "v13.0", "v12.9", "v12.8" };

    for (int i = 0; i < count; ++i) {
        HMODULE m = LoadLibraryA(names[i]);
        if (m) return m;
        if (exe_dir[0]) {
            m = try_load_win_dll_from_dir(exe_dir, names[i]);
            if (m) return m;
        }
        if (cuda_path && cuda_path[0]) {
            for (int s = 0; s < 3; ++s) {
                char dir[512];
                snprintf(dir, sizeof(dir), "%s\\%s", cuda_path, subdirs[s]);
                m = try_load_win_dll_from_dir(dir, names[i]);
                if (m) return m;
            }
        }
        if (user_profile && user_profile[0]) {
            const char* user_dirs[] = { "cuda-13.5-arm64\\bin", "cuda-13.5\\bin", "cuda\\bin" };
            for (int u = 0; u < 3; ++u) {
                char dir[512];
                snprintf(dir, sizeof(dir), "%s\\%s", user_profile, user_dirs[u]);
                m = try_load_win_dll_from_dir(dir, names[i]);
                if (m) return m;
            }
        }
        if (local_app && local_app[0]) {
            char dir[512];
            snprintf(dir, sizeof(dir), "%s\\CUDA\\bin", local_app);
            m = try_load_win_dll_from_dir(dir, names[i]);
            if (m) return m;
        }
        for (int v = 0; v < (int)(sizeof(vers) / sizeof(vers[0])); ++v) {
            for (int s = 0; s < 3; ++s) {
                char dir[512];
                snprintf(dir, sizeof(dir), "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%s\\%s", vers[v], subdirs[s]);
                m = try_load_win_dll_from_dir(dir, names[i]);
                if (m) return m;
            }
        }
    }
    return NULL;
}
#else
static QwenLibHandle load_cuda_lib_candidates(const char* const* names, int count) {
    const char* cuda_home = getenv("CUDA_HOME");
    if (!cuda_home || !cuda_home[0]) cuda_home = getenv("CUDA_PATH");
    const char* dirs[] = {
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-13.2/lib64",
        "/usr/local/cuda-13.1/lib64",
        "/usr/local/cuda-13.0/lib64",
        "/usr/local/cuda-12.9/lib64",
        "/usr/local/cuda-12.8/lib64",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu",
    };
    for (int i = 0; i < count; ++i) {
        void* m = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (m) return m;
        if (cuda_home && cuda_home[0]) {
            char full[512];
            snprintf(full, sizeof(full), "%s/lib64/%s", cuda_home, names[i]);
            m = dlopen(full, RTLD_NOW | RTLD_LOCAL);
            if (m) return m;
        }
        for (int d = 0; d < (int)(sizeof(dirs) / sizeof(dirs[0])); ++d) {
            char full[512];
            snprintf(full, sizeof(full), "%s/%s", dirs[d], names[i]);
            m = dlopen(full, RTLD_NOW | RTLD_LOCAL);
            if (m) return m;
        }
    }
    return NULL;
}
#endif

#define LOAD_SYM(mod, field, sym) do { \
    g.field = (pfn_##sym)qwen_dlsym(mod, #sym); \
    if (!g.field) { \
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Missing symbol: %s", #sym); \
        return -10; \
    } \
} while (0)

int32_t qwen_cuda_init(int32_t device_ordinal, QwenGpuInfo* out_info, char* err_buf, size_t err_cap) {
    if (!g.initialized) {
#ifdef _WIN32
        const char* cuda_names[] = { "nvcuda.dll" };
        const char* nvrtc_names[] = { "nvrtc64_130_0.dll", "nvrtc64_120_0.dll" };
        const char* cublas_names[] = { "cublas64_13.dll", "cublas64_12.dll" };
        const char* nvml_names[] = { "nvml.dll", "C:\\Windows\\System32\\nvml.dll" };
#else
        const char* cuda_names[] = { "libcuda.so.1", "libcuda.so" };
        const char* nvrtc_names[] = { "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so" };
        const char* cublas_names[] = { "libcublas.so.13", "libcublas.so.12", "libcublas.so" };
        const char* nvml_names[] = { "libnvidia-ml.so.1", "libnvidia-ml.so" };
#endif
        g.hCuda = load_cuda_lib_candidates(cuda_names, (int)(sizeof(cuda_names) / sizeof(cuda_names[0])));
        if (!g.hCuda) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "Failed to load CUDA driver library");
            return -1;
        }
        LOAD_SYM(g.hCuda, cuInit, cuInit);
        LOAD_SYM(g.hCuda, cuDriverGetVersion, cuDriverGetVersion);
        LOAD_SYM(g.hCuda, cuDeviceGet, cuDeviceGet);
        LOAD_SYM(g.hCuda, cuDeviceGetName, cuDeviceGetName);
        LOAD_SYM(g.hCuda, cuDeviceTotalMem_v2, cuDeviceTotalMem_v2);
        LOAD_SYM(g.hCuda, cuDeviceGetAttribute, cuDeviceGetAttribute);
        LOAD_SYM(g.hCuda, cuDevicePrimaryCtxRetain, cuDevicePrimaryCtxRetain);
        LOAD_SYM(g.hCuda, cuCtxSetCurrent, cuCtxSetCurrent);
        LOAD_SYM(g.hCuda, cuMemGetInfo_v2, cuMemGetInfo_v2);
        LOAD_SYM(g.hCuda, cuMemAlloc_v2, cuMemAlloc_v2);
        LOAD_SYM(g.hCuda, cuMemFree_v2, cuMemFree_v2);
        LOAD_SYM(g.hCuda, cuMemsetD8Async, cuMemsetD8Async);
        LOAD_SYM(g.hCuda, cuMemHostAlloc, cuMemHostAlloc);
        LOAD_SYM(g.hCuda, cuMemFreeHost, cuMemFreeHost);
        LOAD_SYM(g.hCuda, cuMemcpyHtoD_v2, cuMemcpyHtoD_v2);
        LOAD_SYM(g.hCuda, cuMemcpyHtoDAsync_v2, cuMemcpyHtoDAsync_v2);
        LOAD_SYM(g.hCuda, cuMemcpyDtoH_v2, cuMemcpyDtoH_v2);
        LOAD_SYM(g.hCuda, cuMemcpyDtoHAsync_v2, cuMemcpyDtoHAsync_v2);
        LOAD_SYM(g.hCuda, cuMemcpyDtoDAsync_v2, cuMemcpyDtoDAsync_v2);
        LOAD_SYM(g.hCuda, cuStreamCreate, cuStreamCreate);
        LOAD_SYM(g.hCuda, cuStreamDestroy_v2, cuStreamDestroy_v2);
        LOAD_SYM(g.hCuda, cuStreamSynchronize, cuStreamSynchronize);
        LOAD_SYM(g.hCuda, cuEventCreate, cuEventCreate);
        LOAD_SYM(g.hCuda, cuEventDestroy_v2, cuEventDestroy_v2);
        LOAD_SYM(g.hCuda, cuEventRecord, cuEventRecord);
        LOAD_SYM(g.hCuda, cuEventSynchronize, cuEventSynchronize);
        LOAD_SYM(g.hCuda, cuEventElapsedTime, cuEventElapsedTime);
        LOAD_SYM(g.hCuda, cuStreamBeginCapture_v2, cuStreamBeginCapture_v2);
        LOAD_SYM(g.hCuda, cuStreamEndCapture, cuStreamEndCapture);
        LOAD_SYM(g.hCuda, cuGraphInstantiateWithFlags, cuGraphInstantiateWithFlags);
        LOAD_SYM(g.hCuda, cuGraphLaunch, cuGraphLaunch);
        LOAD_SYM(g.hCuda, cuGraphDestroy, cuGraphDestroy);
        LOAD_SYM(g.hCuda, cuGraphExecDestroy, cuGraphExecDestroy);
        LOAD_SYM(g.hCuda, cuModuleLoadData, cuModuleLoadData);
        LOAD_SYM(g.hCuda, cuModuleUnload, cuModuleUnload);
        LOAD_SYM(g.hCuda, cuModuleGetFunction, cuModuleGetFunction);
        LOAD_SYM(g.hCuda, cuLaunchKernel, cuLaunchKernel);

        g.hNvrtc = load_cuda_lib_candidates(nvrtc_names, (int)(sizeof(nvrtc_names) / sizeof(nvrtc_names[0])));
        if (!g.hNvrtc) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "Failed to load NVRTC library");
            return -2;
        }
        LOAD_SYM(g.hNvrtc, nvrtcCreateProgram, nvrtcCreateProgram);
        LOAD_SYM(g.hNvrtc, nvrtcDestroyProgram, nvrtcDestroyProgram);
        LOAD_SYM(g.hNvrtc, nvrtcCompileProgram, nvrtcCompileProgram);
        LOAD_SYM(g.hNvrtc, nvrtcGetProgramLogSize, nvrtcGetProgramLogSize);
        LOAD_SYM(g.hNvrtc, nvrtcGetProgramLog, nvrtcGetProgramLog);
        LOAD_SYM(g.hNvrtc, nvrtcGetCUBINSize, nvrtcGetCUBINSize);
        LOAD_SYM(g.hNvrtc, nvrtcGetCUBIN, nvrtcGetCUBIN);

        g.hCublas = load_cuda_lib_candidates(cublas_names, (int)(sizeof(cublas_names) / sizeof(cublas_names[0])));
        if (!g.hCublas) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "Failed to load cuBLAS library");
            return -3;
        }
        LOAD_SYM(g.hCublas, cublasCreate_v2, cublasCreate_v2);
        LOAD_SYM(g.hCublas, cublasDestroy_v2, cublasDestroy_v2);
        LOAD_SYM(g.hCublas, cublasSetStream_v2, cublasSetStream_v2);
        LOAD_SYM(g.hCublas, cublasGemmEx, cublasGemmEx);

        // NVML (optional telemetry)
        g.hNvml = load_cuda_lib_candidates(nvml_names, (int)(sizeof(nvml_names) / sizeof(nvml_names[0])));
        if (g.hNvml) {
            g.nvmlInit_v2 = (pfn_nvmlInit_v2)qwen_dlsym(g.hNvml, "nvmlInit_v2");
            g.nvmlDeviceGetHandleByIndex_v2 = (pfn_nvmlDeviceGetHandleByIndex_v2)qwen_dlsym(g.hNvml, "nvmlDeviceGetHandleByIndex_v2");
            g.nvmlDeviceGetUtilizationRates = (pfn_nvmlDeviceGetUtilizationRates)qwen_dlsym(g.hNvml, "nvmlDeviceGetUtilizationRates");
            g.nvmlDeviceGetTemperature = (pfn_nvmlDeviceGetTemperature)qwen_dlsym(g.hNvml, "nvmlDeviceGetTemperature");
            g.nvmlDeviceGetPowerUsage = (pfn_nvmlDeviceGetPowerUsage)qwen_dlsym(g.hNvml, "nvmlDeviceGetPowerUsage");
            g.nvmlDeviceGetEnforcedPowerLimit = (pfn_nvmlDeviceGetEnforcedPowerLimit)qwen_dlsym(g.hNvml, "nvmlDeviceGetEnforcedPowerLimit");
            g.nvmlDeviceGetClockInfo = (pfn_nvmlDeviceGetClockInfo)qwen_dlsym(g.hNvml, "nvmlDeviceGetClockInfo");
            g.nvmlDeviceGetMemoryInfo = (pfn_nvmlDeviceGetMemoryInfo)qwen_dlsym(g.hNvml, "nvmlDeviceGetMemoryInfo");
            if (g.nvmlInit_v2 && g.nvmlInit_v2() == 0) {
                g.nvml_ok = 1;
            }
        }

        CUresult rc = g.cuInit(0);
        if (rc != 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "cuInit failed: %d", rc);
            return rc;
        }
        g.initialized = 1;
    }

    CUdevice dev = 0;
    CUresult rc = g.cuDeviceGet(&dev, device_ordinal);
    if (rc != 0) return rc;
    rc = g.cuDevicePrimaryCtxRetain(&g.ctx, dev);
    if (rc != 0) return rc;
    rc = g.cuCtxSetCurrent(g.ctx);
    if (rc != 0) return rc;
    tls_ctx = g.ctx;

    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
        g.cuDeviceGetName(out_info->name, sizeof(out_info->name), dev);
        g.cuDeviceGetAttribute(&out_info->major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        g.cuDeviceGetAttribute(&out_info->minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        g.cuDeviceGetAttribute(&out_info->sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        g.cuDeviceGetAttribute(&out_info->l2_cache_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
        g.cuDeviceGetAttribute(&out_info->is_integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev);
        g.cuDeviceGetAttribute(&out_info->mem_bus_width_bits, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);
        g.cuDeviceGetAttribute(&out_info->mem_clock_khz, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
        g.cuDriverGetVersion(&out_info->driver_version);
        size_t free_b = 0, tot_b = 0;
        g.cuMemGetInfo_v2(&free_b, &tot_b);
        out_info->free_vram = (uint64_t)free_b;
        out_info->total_vram = (uint64_t)tot_b;
    }
    return 0;
}

int32_t qwen_cuda_mem_info(uint64_t* out_free, uint64_t* out_total) {
    if (!g.initialized) return -1;
    ensure_ctx();
    size_t f = 0, t = 0;
    CUresult rc = g.cuMemGetInfo_v2(&f, &t);
    if (out_free) *out_free = (uint64_t)f;
    if (out_total) *out_total = (uint64_t)t;
    return rc;
}

int32_t qwen_nvml_poll(int32_t device_ordinal, QwenNvmlStats* out_stats) {
    if (!out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    if (g.nvml_ok && g.nvmlDeviceGetHandleByIndex_v2) {
        nvmlDevice_t dev = NULL;
        if (g.nvmlDeviceGetHandleByIndex_v2((unsigned int)device_ordinal, &dev) == 0) {
            nvmlUtilization_t util = {0, 0};
            if (g.nvmlDeviceGetUtilizationRates && g.nvmlDeviceGetUtilizationRates(dev, &util) == 0) {
                out_stats->gpu_util_pct = util.gpu;
                out_stats->mem_util_pct = util.memory;
            }
            if (g.nvmlDeviceGetTemperature) g.nvmlDeviceGetTemperature(dev, 0, &out_stats->temp_c);
            if (g.nvmlDeviceGetPowerUsage) g.nvmlDeviceGetPowerUsage(dev, &out_stats->power_mw);
            if (g.nvmlDeviceGetEnforcedPowerLimit) g.nvmlDeviceGetEnforcedPowerLimit(dev, &out_stats->power_limit_mw);
            if (g.nvmlDeviceGetClockInfo) {
                g.nvmlDeviceGetClockInfo(dev, 1 /* SM */, &out_stats->sm_clock_mhz);
                g.nvmlDeviceGetClockInfo(dev, 2 /* MEM */, &out_stats->mem_clock_mhz);
            }
            nvmlMemory_t mem = {0, 0, 0};
            if (g.nvmlDeviceGetMemoryInfo && g.nvmlDeviceGetMemoryInfo(dev, &mem) == 0 && mem.total > 0) {
                out_stats->mem_total_bytes = mem.total;
                out_stats->mem_free_bytes = mem.free;
                out_stats->mem_used_bytes = mem.used;
            }
            out_stats->ok = 1;
        }
    }
    // Unified-memory fallback (e.g. NVIDIA GB10 Blackwell DGX/RTX Spark where NVML memory info returns N/A)
    if (out_stats->mem_total_bytes == 0 && g.initialized) {
        size_t f = 0, t = 0;
        ensure_ctx();
        if (g.cuMemGetInfo_v2(&f, &t) == 0 && t > 0) {
            out_stats->mem_total_bytes = (uint64_t)t;
            out_stats->mem_free_bytes = (uint64_t)f;
            out_stats->mem_used_bytes = (uint64_t)(t >= f ? (t - f) : 0);
            out_stats->ok = 1;
        }
    }
    return out_stats->ok ? 0 : -1;
}

int32_t qwen_cuda_alloc(uint64_t bytes, QwenDevicePtr* out_ptr) {
    ensure_ctx();
    return g.cuMemAlloc_v2(out_ptr, (size_t)bytes);
}

int32_t qwen_cuda_free(QwenDevicePtr ptr) {
    if (!ptr) return 0;
    ensure_ctx();
    return g.cuMemFree_v2(ptr);
}

int32_t qwen_cuda_memset_zero(QwenDevicePtr ptr, uint64_t bytes, QwenStream stream) {
    ensure_ctx();
    return g.cuMemsetD8Async(ptr, 0, (size_t)bytes, stream);
}

int32_t qwen_cuda_alloc_pinned(uint64_t bytes, void** out_host_ptr) {
    ensure_ctx();
    return g.cuMemHostAlloc(out_host_ptr, (size_t)bytes, CU_MEMHOSTALLOC_PORTABLE);
}

int32_t qwen_cuda_free_pinned(void* host_ptr) {
    if (!host_ptr) return 0;
    ensure_ctx();
    return g.cuMemFreeHost(host_ptr);
}

int32_t qwen_cuda_memcpy_h2d(QwenDevicePtr dst, const void* src, uint64_t bytes) {
    ensure_ctx();
    return g.cuMemcpyHtoD_v2(dst, src, (size_t)bytes);
}

int32_t qwen_cuda_memcpy_h2d_async(QwenDevicePtr dst, const void* src, uint64_t bytes, QwenStream stream) {
    ensure_ctx();
    return g.cuMemcpyHtoDAsync_v2(dst, src, (size_t)bytes, stream);
}

int32_t qwen_cuda_memcpy_d2h(void* dst, QwenDevicePtr src, uint64_t bytes) {
    ensure_ctx();
    return g.cuMemcpyDtoH_v2(dst, src, (size_t)bytes);
}

int32_t qwen_cuda_memcpy_d2h_async(void* dst, QwenDevicePtr src, uint64_t bytes, QwenStream stream) {
    ensure_ctx();
    return g.cuMemcpyDtoHAsync_v2(dst, src, (size_t)bytes, stream);
}

int32_t qwen_cuda_memcpy_d2d_async(QwenDevicePtr dst, QwenDevicePtr src, uint64_t bytes, QwenStream stream) {
    ensure_ctx();
    return g.cuMemcpyDtoDAsync_v2(dst, src, (size_t)bytes, stream);
}

int32_t qwen_cuda_stream_create(QwenStream* out_stream) {
    ensure_ctx();
    return g.cuStreamCreate(out_stream, CU_STREAM_NON_BLOCKING);
}

int32_t qwen_cuda_stream_destroy(QwenStream stream) {
    if (!stream) return 0;
    ensure_ctx();
    return g.cuStreamDestroy_v2(stream);
}

int32_t qwen_cuda_stream_sync(QwenStream stream) {
    ensure_ctx();
    return g.cuStreamSynchronize(stream);
}

int32_t qwen_cuda_event_create(QwenEvent* out_event) {
    ensure_ctx();
    return g.cuEventCreate(out_event, CU_EVENT_DEFAULT);
}

int32_t qwen_cuda_event_destroy(QwenEvent event) {
    if (!event) return 0;
    ensure_ctx();
    return g.cuEventDestroy_v2(event);
}

int32_t qwen_cuda_event_record(QwenEvent event, QwenStream stream) {
    ensure_ctx();
    return g.cuEventRecord(event, stream);
}

int32_t qwen_cuda_event_sync(QwenEvent event) {
    ensure_ctx();
    return g.cuEventSynchronize(event);
}

int32_t qwen_cuda_event_elapsed_ms(QwenEvent start, QwenEvent end, float* out_ms) {
    ensure_ctx();
    g.cuEventSynchronize(end);
    return g.cuEventElapsedTime(out_ms, start, end);
}

int32_t qwen_cuda_graph_begin_capture(QwenStream stream) {
    ensure_ctx();
    return g.cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
}

int32_t qwen_cuda_graph_end_capture(QwenStream stream, QwenGraph* out_graph) {
    ensure_ctx();
    return g.cuStreamEndCapture(stream, out_graph);
}

int32_t qwen_cuda_graph_instantiate(QwenGraph graph, QwenGraphExec* out_exec) {
    ensure_ctx();
    return g.cuGraphInstantiateWithFlags(out_exec, graph, 0);
}

int32_t qwen_cuda_graph_launch(QwenGraphExec exec, QwenStream stream) {
    ensure_ctx();
    return g.cuGraphLaunch(exec, stream);
}

int32_t qwen_cuda_graph_destroy(QwenGraph graph) {
    if (!graph) return 0;
    ensure_ctx();
    return g.cuGraphDestroy(graph);
}

int32_t qwen_cuda_graph_exec_destroy(QwenGraphExec exec) {
    if (!exec) return 0;
    ensure_ctx();
    return g.cuGraphExecDestroy(exec);
}

int32_t qwen_nvrtc_compile_cubin(
    const char* cu_source,
    const char* arch,
    uint8_t** out_cubin,
    size_t* out_cubin_len,
    char* log_buf,
    size_t log_cap
) {
    if (!g.initialized) return -1;
    nvrtcProgram prog = NULL;
    nvrtcResult rc = g.nvrtcCreateProgram(&prog, cu_source, "qwen4_kernels.cu", 0, NULL, NULL);
    if (rc != 0) return rc;

    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=%s", arch);
    const char* opts[3] = { arch_opt, "--use_fast_math", "-std=c++17" };
    rc = g.nvrtcCompileProgram(prog, 3, opts);

    size_t log_sz = 0;
    g.nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_buf && log_cap > 0) {
        if (log_sz > 0) {
            char* tmp = (char*)malloc(log_sz + 1);
            if (tmp) {
                g.nvrtcGetProgramLog(prog, tmp);
                tmp[log_sz] = '\0';
                snprintf(log_buf, log_cap, "%s", tmp);
                free(tmp);
            }
        } else {
            log_buf[0] = '\0';
        }
    }

    if (rc != 0) {
        g.nvrtcDestroyProgram(&prog);
        return rc;
    }

    size_t cubin_sz = 0;
    rc = g.nvrtcGetCUBINSize(prog, &cubin_sz);
    if (rc != 0 || cubin_sz == 0) {
        g.nvrtcDestroyProgram(&prog);
        return rc ? rc : -99;
    }
    uint8_t* buf = (uint8_t*)malloc(cubin_sz);
    if (!buf) {
        g.nvrtcDestroyProgram(&prog);
        return -98;
    }
    rc = g.nvrtcGetCUBIN(prog, (char*)buf);
    g.nvrtcDestroyProgram(&prog);
    if (rc != 0) {
        free(buf);
        return rc;
    }
    *out_cubin = buf;
    *out_cubin_len = cubin_sz;
    return 0;
}

void qwen_nvrtc_free_buffer(uint8_t* buf) {
    if (buf) free(buf);
}

int32_t qwen_cuda_module_load_data(const void* image, QwenModule* out_mod) {
    ensure_ctx();
    return g.cuModuleLoadData(out_mod, image);
}

int32_t qwen_cuda_module_unload(QwenModule mod) {
    if (!mod) return 0;
    ensure_ctx();
    return g.cuModuleUnload(mod);
}

int32_t qwen_cuda_module_get_function(QwenModule mod, const char* name, QwenFunction* out_fn) {
    ensure_ctx();
    return g.cuModuleGetFunction(out_fn, mod, name);
}

int32_t qwen_cuda_launch(
    QwenFunction fn,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t block_y, uint32_t block_z,
    uint32_t shared_mem_bytes,
    QwenStream stream,
    void** kernel_params
) {
    ensure_ctx();
    return g.cuLaunchKernel(
        fn,
        grid_x, grid_y, grid_z,
        block_x, block_y, block_z,
        shared_mem_bytes,
        stream,
        kernel_params,
        NULL
    );
}

int32_t qwen_cublas_create(QwenCublasHandle* out_handle) {
    ensure_ctx();
    return g.cublasCreate_v2(out_handle);
}

int32_t qwen_cublas_destroy(QwenCublasHandle handle) {
    if (!handle) return 0;
    ensure_ctx();
    return g.cublasDestroy_v2(handle);
}

int32_t qwen_cublas_set_stream(QwenCublasHandle handle, QwenStream stream) {
    ensure_ctx();
    return g.cublasSetStream_v2(handle, stream);
}

// Row-major C[M, N] = alpha * A[M, K] @ W[N, K]^T + beta * C[M, N]
int32_t qwen_cublas_gemm_bf16_nt(
    QwenCublasHandle handle,
    int32_t m, int32_t n, int32_t k,
    float alpha, float beta,
    QwenDevicePtr a_bf16,
    QwenDevicePtr w_bf16,
    QwenDevicePtr c_out,
    int32_t c_is_f32
) {
    ensure_ctx();
    int c_type = c_is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    return g.cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n, m, k,
        &alpha,
        (const void*)(uintptr_t)w_bf16, CUDA_R_16BF, k,
        (const void*)(uintptr_t)a_bf16, CUDA_R_16BF, k,
        &beta,
        (void*)(uintptr_t)c_out, c_type, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

// ============================================================================
// High-Performance Storage I/O & Memory Mapping (Win32 OVERLAPPED / POSIX pread+mmap)
// ============================================================================
#ifdef _WIN32

static wchar_t* utf8_to_wide(const char* s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    if (n <= 0) return NULL;
    wchar_t* w = (wchar_t*)malloc((size_t)n * sizeof(wchar_t));
    if (w) MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n);
    return w;
}

QwenFileHandle qwen_file_open_random(const char* path, int32_t direct_no_buffering) {
    wchar_t* wpath = utf8_to_wide(path);
    if (!wpath) return NULL;
    DWORD flags = FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED;
    if (direct_no_buffering) {
        flags |= FILE_FLAG_NO_BUFFERING;
    }
    HANDLE h = CreateFileW(
        wpath,
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL,
        OPEN_EXISTING,
        flags,
        NULL
    );
    free(wpath);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    return (QwenFileHandle)h;
}

void qwen_file_close(QwenFileHandle h) {
    if (h) CloseHandle((HANDLE)h);
}

int32_t qwen_file_pread(QwenFileHandle h, uint64_t offset, void* dst, uint32_t len) {
    if (!h) return -1;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(offset & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)(offset >> 32);
    ov.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!ov.hEvent) return -2;

    DWORD read_bytes = 0;
    BOOL ok = ReadFile((HANDLE)h, dst, len, &read_bytes, &ov);
    if (!ok) {
        DWORD err = GetLastError();
        if (err == ERROR_IO_PENDING) {
            ok = GetOverlappedResult((HANDLE)h, &ov, &read_bytes, TRUE);
        }
    }
    CloseHandle(ov.hEvent);
    if (!ok || read_bytes != len) return -3;
    return 0;
}

int32_t qwen_file_pread_direct_aligned(QwenFileHandle h, uint64_t offset, void* dst, uint32_t len, uint8_t* aligned_4k_scratch) {
    uint64_t aligned_off = offset & ~4095ULL;
    uint32_t delta = (uint32_t)(offset - aligned_off);
    uint32_t read_len = ((delta + len) + 4095U) & ~4095U;
    if (read_len > 8192U) return -4;
    int32_t rc = qwen_file_pread(h, aligned_off, aligned_4k_scratch, read_len);
    if (rc != 0) return rc;
    memcpy(dst, aligned_4k_scratch + delta, len);
    return 0;
}

#define QWEN_IO_BATCH_MAX 64
static QWEN_TLS HANDLE tls_io_events[QWEN_IO_BATCH_MAX] = {0};
static QWEN_TLS int tls_io_events_ready = 0;
static QWEN_TLS uint8_t* tls_direct_buf = NULL;

static void ensure_io_pool(int direct) {
    if (!tls_io_events_ready) {
        for (int i = 0; i < QWEN_IO_BATCH_MAX; ++i) {
            tls_io_events[i] = CreateEventW(NULL, TRUE, FALSE, NULL);
        }
        tls_io_events_ready = 1;
    }
    if (direct && !tls_direct_buf) {
        tls_direct_buf = (uint8_t*)VirtualAlloc(NULL, (size_t)QWEN_IO_BATCH_MAX * 8192U, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    }
}

int32_t qwen_file_pread_batch(
    const QwenFileHandle* handles,
    const uint64_t* offsets,
    uint8_t* const* dsts,
    uint32_t len,
    int32_t count,
    int32_t direct_no_buffering
) {
    if (count <= 0) return 0;
    ensure_io_pool(direct_no_buffering);
    OVERLAPPED ovs[QWEN_IO_BATCH_MAX];
    HANDLE pending_events[QWEN_IO_BATCH_MAX];
    int pending_idx[QWEN_IO_BATCH_MAX];
    uint32_t deltas[QWEN_IO_BATCH_MAX];
    uint32_t expected[QWEN_IO_BATCH_MAX];

    int base = 0;
    while (base < count) {
        int chunk = count - base;
        if (chunk > QWEN_IO_BATCH_MAX) chunk = QWEN_IO_BATCH_MAX;
        int n_pending = 0;

        for (int i = 0; i < chunk; ++i) {
            int idx = base + i;
            HANDLE h = (HANDLE)handles[idx];
            if (!h) return -1;
            ResetEvent(tls_io_events[i]);
            memset(&ovs[i], 0, sizeof(OVERLAPPED));
            ovs[i].hEvent = tls_io_events[i];

            uint64_t off = offsets[idx];
            void* target = dsts[idx];
            uint32_t rlen = len;
            deltas[i] = 0;
            if (direct_no_buffering) {
                uint64_t aoff = off & ~4095ULL;
                uint32_t delta = (uint32_t)(off - aoff);
                rlen = ((delta + len) + 4095U) & ~4095U;
                if (rlen > 8192U || !tls_direct_buf) return -4;
                off = aoff;
                deltas[i] = delta;
                target = tls_direct_buf + (size_t)i * 8192U;
            }
            expected[i] = rlen;
            ovs[i].Offset = (DWORD)(off & 0xFFFFFFFFULL);
            ovs[i].OffsetHigh = (DWORD)(off >> 32);

            DWORD got = 0;
            BOOL ok = ReadFile(h, target, rlen, &got, &ovs[i]);
            if (!ok) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    pending_events[n_pending] = tls_io_events[i];
                    pending_idx[n_pending] = i;
                    ++n_pending;
                } else {
                    return -3;
                }
            } else if (got != rlen) {
                return -3;
            }
        }

        if (n_pending > 0) {
            WaitForMultipleObjects((DWORD)n_pending, pending_events, TRUE, INFINITE);
            for (int p = 0; p < n_pending; ++p) {
                int i = pending_idx[p];
                DWORD got = 0;
                if (!GetOverlappedResult((HANDLE)handles[base + i], &ovs[i], &got, FALSE) || got != expected[i]) {
                    return -3;
                }
            }
        }

        if (direct_no_buffering) {
            for (int i = 0; i < chunk; ++i) {
                memcpy(dsts[base + i], tls_direct_buf + (size_t)i * 8192U + deltas[i], len);
            }
        }
        base += chunk;
    }
    return 0;
}

int32_t qwen_mmap_open(const char* path, QwenMmap* out_map) {
    if (!out_map) return -1;
    memset(out_map, 0, sizeof(*out_map));
    wchar_t* wpath = utf8_to_wide(path);
    if (!wpath) return -1;
    HANDLE hf = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    free(wpath);
    if (hf == INVALID_HANDLE_VALUE) return -2;

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hf, &sz)) {
        CloseHandle(hf);
        return -3;
    }
    HANDLE hm = CreateFileMappingW(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) {
        CloseHandle(hf);
        return -4;
    }
    const uint8_t* view = (const uint8_t*)MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(hm);
        CloseHandle(hf);
        return -5;
    }
    out_map->file_handle = hf;
    out_map->map_handle = hm;
    out_map->view = view;
    out_map->size = (uint64_t)sz.QuadPart;
    return 0;
}

void qwen_mmap_close(QwenMmap* map) {
    if (!map) return;
    if (map->view) UnmapViewOfFile(map->view);
    if (map->map_handle) CloseHandle((HANDLE)map->map_handle);
    if (map->file_handle) CloseHandle((HANDLE)map->file_handle);
    memset(map, 0, sizeof(*map));
}

// ---- Win32 Winsock2 Helpers ----
int32_t qwen_net_init(void) {
    WSADATA wsa;
    return (int32_t)WSAStartup(MAKEWORD(2, 2), &wsa);
}

int64_t qwen_net_listen(const char* host, uint16_t port) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return -1;
    int opt = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, host ? host : "127.0.0.1", &addr.sin_addr);
    if (bind(s, (struct sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        closesocket(s);
        return -2;
    }
    if (listen(s, 32) == SOCKET_ERROR) {
        closesocket(s);
        return -3;
    }
    return (int64_t)s;
}

int64_t qwen_net_accept(int64_t listen_sock) {
    SOCKET c = accept((SOCKET)listen_sock, NULL, NULL);
    if (c == INVALID_SOCKET) return -1;
    int nodelay = 1;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));
    return (int64_t)c;
}

int32_t qwen_net_recv(int64_t sock, uint8_t* buf, int32_t cap) {
    return (int32_t)recv((SOCKET)sock, (char*)buf, cap, 0);
}

int32_t qwen_net_send_all(int64_t sock, const uint8_t* buf, int32_t len) {
    int32_t sent = 0;
    while (sent < len) {
        int r = send((SOCKET)sock, (const char*)(buf + sent), len - sent, 0);
        if (r <= 0) return -1;
        sent += r;
    }
    return sent;
}

void qwen_net_close(int64_t sock) {
    if (sock >= 0) closesocket((SOCKET)sock);
}

#else
// ============================================================================
// Linux / POSIX Storage I/O, mmap, and TCP Socket Helpers (GB10 RTX Spark!)
// ============================================================================

QwenFileHandle qwen_file_open_random(const char* path, int32_t direct_no_buffering) {
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct_no_buffering) flags |= O_DIRECT;
#endif
    int fd = open(path, flags);
    if (fd < 0 && direct_no_buffering) {
        fd = open(path, O_RDONLY);
    }
    if (fd < 0) return NULL;
    return (QwenFileHandle)(uintptr_t)(fd + 1);
}

void qwen_file_close(QwenFileHandle h) {
    if (!h) return;
    int fd = (int)((uintptr_t)h) - 1;
    if (fd >= 0) close(fd);
}

int32_t qwen_file_pread(QwenFileHandle h, uint64_t offset, void* dst, uint32_t len) {
    if (!h) return -1;
    int fd = (int)((uintptr_t)h) - 1;
    uint8_t* out = (uint8_t*)dst;
    uint32_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, out + done, (size_t)(len - done), (off_t)(offset + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -3;
        }
        done += (uint32_t)r;
    }
    return 0;
}

int32_t qwen_file_pread_direct_aligned(QwenFileHandle h, uint64_t offset, void* dst, uint32_t len, uint8_t* aligned_4k_scratch) {
    uint64_t aligned_off = offset & ~4095ULL;
    uint32_t delta = (uint32_t)(offset - aligned_off);
    uint32_t read_len = ((delta + len) + 4095U) & ~4095U;
    if (read_len > 8192U) return -4;
    int32_t rc = qwen_file_pread(h, aligned_off, aligned_4k_scratch, read_len);
    if (rc != 0) return rc;
    memcpy(dst, aligned_4k_scratch + delta, len);
    return 0;
}

static QWEN_TLS uint8_t* tls_direct_buf_posix = NULL;

int32_t qwen_file_pread_batch(
    const QwenFileHandle* handles,
    const uint64_t* offsets,
    uint8_t* const* dsts,
    uint32_t len,
    int32_t count,
    int32_t direct_no_buffering
) {
    if (count <= 0) return 0;
    if (direct_no_buffering && !tls_direct_buf_posix) {
        void* p = NULL;
        if (posix_memalign(&p, 4096, 8192) == 0) {
            tls_direct_buf_posix = (uint8_t*)p;
        }
    }
    for (int32_t i = 0; i < count; ++i) {
        if (direct_no_buffering && tls_direct_buf_posix) {
            int32_t rc = qwen_file_pread_direct_aligned(handles[i], offsets[i], dsts[i], len, tls_direct_buf_posix);
            if (rc != 0) return rc;
        } else {
            int32_t rc = qwen_file_pread(handles[i], offsets[i], dsts[i], len);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

int32_t qwen_mmap_open(const char* path, QwenMmap* out_map) {
    if (!out_map) return -1;
    memset(out_map, 0, sizeof(*out_map));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -3;
    }
    size_t sz = (size_t)st.st_size;
    void* view = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        close(fd);
        return -5;
    }
    madvise(view, sz, MADV_SEQUENTIAL);
    out_map->file_handle = (void*)(uintptr_t)(fd + 1);
    out_map->map_handle = NULL;
    out_map->view = (const uint8_t*)view;
    out_map->size = (uint64_t)sz;
    return 0;
}

void qwen_mmap_close(QwenMmap* map) {
    if (!map) return;
    if (map->view && map->size > 0) munmap((void*)map->view, (size_t)map->size);
    if (map->file_handle) {
        int fd = (int)((uintptr_t)map->file_handle) - 1;
        if (fd >= 0) close(fd);
    }
    memset(map, 0, sizeof(*map));
}

int32_t qwen_net_init(void) {
    signal(SIGPIPE, SIG_IGN);
    return 0;
}

int64_t qwen_net_listen(const char* host, uint16_t port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return -1;
    int opt = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, host ? host : "127.0.0.1", &addr.sin_addr);
    if (bind(s, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        close(s);
        return -2;
    }
    if (listen(s, 64) < 0) {
        close(s);
        return -3;
    }
    return (int64_t)s;
}

int64_t qwen_net_accept(int64_t listen_sock) {
    int c = accept((int)listen_sock, NULL, NULL);
    if (c < 0) return -1;
    int nodelay = 1;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    return (int64_t)c;
}

int32_t qwen_net_recv(int64_t sock, uint8_t* buf, int32_t cap) {
    return (int32_t)recv((int)sock, buf, (size_t)cap, 0);
}

int32_t qwen_net_send_all(int64_t sock, const uint8_t* buf, int32_t len) {
    int32_t sent = 0;
    while (sent < len) {
        ssize_t r = send((int)sock, buf + sent, (size_t)(len - sent), MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (int32_t)r;
    }
    return sent;
}

void qwen_net_close(int64_t sock) {
    if (sock >= 0) close((int)sock);
}
#endif
