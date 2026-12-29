// FP64 boundary conversion, input validation and the CUDA memory pool.
#pragma once

namespace rba {

// ---------------- Host Helpers & Memory Manager ----------------

static inline Float2 split_f64(double v) {
  const float hi = static_cast<float>(v);
  const float lo = static_cast<float>(v - static_cast<double>(hi));
  return {hi, lo};
}
static inline double merge_f2(Float2 v) { return static_cast<double>(v.hi) + static_cast<double>(v.lo); }

void check(bool condition, rba_status status) {
  if (!condition) throw status;
}

inline void require_cuda(cudaError_t error, rba_status status) {
  if (error != cudaSuccess) throw error == cudaErrorMemoryAllocation ? RBA_OUT_OF_MEMORY : status;
}

template <class Real>
void check_finite_host(const Real* values, Size count) {
  check(std::all_of(values, values + count, [](Real v) { return std::isfinite(v); }), RBA_NON_FINITE_INPUT);
}

template <class T>
void check_struct(const T* value) {
  check(value, RBA_NULL_POINTER);
  check(value->struct_size == sizeof(T), RBA_STRUCT_SIZE);
}

void check_setting(bool condition) { check(condition, RBA_UNSUPPORTED_SETTING); }
void check_block_rows(int rows) { check_setting(rows >= 8 && rows <= 128 && rows % 2 == 0); }

template <class Prob>
void check_inputs_common(const Prob* problem, const rba_settings* settings) {
  check_struct(problem);
  check_struct(settings);
  const auto& p = *problem;
  const auto& s = *settings;
  check(p.cameras && p.points && p.observations && p.camera_index && p.point_index, RBA_NULL_POINTER);
  check_block_rows(s.qr_block_rows);
  for (float value : {s.huber_delta, s.initial_damping, s.damping_decrease, s.damping_increase, s.pcg_tolerance,
                      s.pcg_restart_threshold})
    check_setting(value > 0.0f && value < HUGE_VALF);
  check_setting(s.damping_decrease < 1.0f && s.damping_increase > 1.0f && s.pcg_tolerance < 1.0f);
  check_setting(s.loss == RBA_LOSS_L2 || s.loss == RBA_LOSS_HUBER);
  check_setting(s.preconditioner == RBA_BLOCK_JACOBI || s.preconditioner == RBA_POWER_SERIES);
  check_setting(s.power_order >= 0 && s.power_order <= 16 && s.max_lm_steps > 0 && s.max_pcg_iterations > 0);
  const int counts[3] = {p.camera_count, p.point_count, p.observation_count};
  for (int count : counts) check(count > 0 && count <= 100000000, RBA_INVALID_COUNT);
  for (int i = 0; i < p.observation_count; ++i) {
    const int camera = p.camera_index[i], point = p.point_index[i];
    check(camera >= 0 && camera < p.camera_count && point >= 0 && point < p.point_count, RBA_INDEX_OUT_OF_RANGE);
  }
  check_finite_host(p.cameras, 9 * Size(p.camera_count));
  check_finite_host(p.points, 3 * Size(p.point_count));
  check_finite_host(p.observations, 2 * Size(p.observation_count));
}

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

class CudaPool {
 public:
  CudaPool() {
    int count = 0;
    require_cuda(cudaGetDeviceCount(&count), RBA_DEVICE_UNAVAILABLE);
    check(count > 0, RBA_DEVICE_UNAVAILABLE);
    require_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), RBA_DEVICE_SYNC);
    require_cuda(cudaHostAlloc(&h_scalars_, sizeof(Scalars), cudaHostAllocMapped), RBA_OUT_OF_MEMORY);
    require_cuda(cudaHostGetDevicePointer(&d_scalars_mapped_, h_scalars_, 0), RBA_DEVICE_SYNC);
    require_cuda(cudaHostAlloc(&h_f2_, sizeof(Float2), cudaHostAllocMapped), RBA_OUT_OF_MEMORY);
    require_cuda(cudaHostGetDevicePointer(&d_f2_mapped_, h_f2_, 0), RBA_DEVICE_SYNC);
    require_cuda(cudaHostAlloc(&h_int_, 2 * sizeof(int), cudaHostAllocMapped), RBA_OUT_OF_MEMORY);
    require_cuda(cudaHostGetDevicePointer(&d_int_mapped_, h_int_, 0), RBA_DEVICE_SYNC);
  }
  ~CudaPool() {
    if (stream_) {
      cudaStreamSynchronize(stream_);
      cudaStreamDestroy(stream_);
    }
    if (h_scalars_) cudaFreeHost(h_scalars_);
    if (h_f2_) cudaFreeHost(h_f2_);
    if (h_int_) cudaFreeHost(h_int_);
  }

  template <class T>
  T* allocate(Size count) {
    void* mem = nullptr;
    const Size bytes = std::max<Size>(1, count) * sizeof(T);
    require_cuda(cudaMalloc(&mem, bytes), RBA_OUT_OF_MEMORY);
    memory_.emplace_back(mem);
    alloc_bytes_ += bytes;
    return static_cast<T*>(mem);
  }
  template <class T>
  T* store(const T* src, Size count) {
    T* dst = allocate<T>(count);
    require_cuda(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyHostToDevice, stream_), RBA_DEVICE_SYNC);
    return dst;
  }
  template <class T>
  void load(T* dst, const T* src, Size count) {
    require_cuda(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost, stream_), RBA_DEVICE_SYNC);
    require_cuda(cudaStreamSynchronize(stream_), RBA_DEVICE_SYNC);
  }
  void memset_zero(void* dst, Size bytes) {
    require_cuda(cudaMemsetAsync(dst, 0, bytes, stream_), RBA_DEVICE_SYNC);
  }
  void sync() { require_cuda(cudaStreamSynchronize(stream_), RBA_DEVICE_SYNC); }

  template <class P>
  void launch(int grid, int block, const P& prog, Size smem_bytes = 0) {
    if (grid <= 0) return;
    run_k<P><<<grid, block, smem_bytes, stream_>>>(prog);
    require_cuda(cudaGetLastError(), RBA_DEVICE_LAUNCH);
  }

  Scalars* h_scalars() const { return h_scalars_; }
  Scalars* d_scalars_mapped() const { return d_scalars_mapped_; }
  Float2* h_f2() const { return h_f2_; }
  Float2* d_f2_mapped() const { return d_f2_mapped_; }
  int* h_int() const { return h_int_; }
  int* d_int_mapped() const { return d_int_mapped_; }
  uint64_t peak_vram_bytes() const { return static_cast<uint64_t>(alloc_bytes_); }

 private:
  struct Free {
    void operator()(void* m) const { cudaFree(m); }
  };
  std::vector<std::unique_ptr<void, Free>> memory_;
  cudaStream_t stream_{};
  Scalars *h_scalars_{}, *d_scalars_mapped_{};
  Float2 *h_f2_{}, *d_f2_mapped_{};
  int *h_int_{}, *d_int_mapped_{};
  Size alloc_bytes_ = 0;
};

}  // namespace rba
