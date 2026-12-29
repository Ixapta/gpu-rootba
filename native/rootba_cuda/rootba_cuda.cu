// CUDA backend: one warp runs a team program. In landmark programs it owns one landmark: residuals,
// Jacobian rows, Householder vectors and thin Q1 stay in shared memory from evaluation through projection.
#include <cuda_runtime.h>

#include <memory>
#include <vector>

#include "rootba_kernel.hpp"

namespace rba {

template <class Program>
__global__ void run_team(Program program) {
  extern __shared__ float workspace[];
  program(int(blockIdx.x), Lanes{int(threadIdx.x)}, workspace);
}

inline void require_cuda(cudaError_t error, rba_status status) {
  if (error != cudaSuccess) throw error == cudaErrorMemoryAllocation ? RBA_OUT_OF_MEMORY : status;
}

class Backend {
 public:
  static constexpr int kKind = RBA_BACKEND_CUDA;

  Backend() {
    int count = 0;
    require_cuda(cudaGetDeviceCount(&count), RBA_DEVICE_UNAVAILABLE);
  }

  template <class T>
  T* allocate(Size count) {
    void* memory = nullptr;
    require_cuda(cudaMalloc(&memory, count * sizeof(T)), RBA_OUT_OF_MEMORY);
    memory_.emplace_back(memory);
    return static_cast<T*>(memory);
  }
  template <class T>
  T* store(const T* source, Size count) {
    T* target = allocate<T>(count);
    require_cuda(cudaMemcpy(target, source, count * sizeof(T), cudaMemcpyHostToDevice), RBA_DEVICE_SYNC);
    return target;
  }
  // Also reports the errors of queued programs.
  template <class T>
  void load(T* target, const T* source, Size count) {
    require_cuda(cudaDeviceSynchronize(), RBA_DEVICE_SYNC);
    require_cuda(cudaMemcpy(target, source, count * sizeof(T), cudaMemcpyDeviceToHost), RBA_DEVICE_SYNC);
  }
  template <class Program>
  void run(int teams, const Program& program, int floats = 0) {
    run_team<Program><<<teams, kLanes, floats * sizeof(float)>>>(program);
    require_cuda(cudaGetLastError(), RBA_DEVICE_LAUNCH);
  }

 private:
  struct Free {
    void operator()(void* memory) const { cudaFree(memory); }
  };
  std::vector<std::unique_ptr<void, Free>> memory_;
};

}

#define RBA_CUDA_BACKEND
#include "rootba_host.cpp"
