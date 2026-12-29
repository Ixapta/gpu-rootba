// Pair CSR construction, the hybrid Schur engine and the Levenberg-Marquardt loop.
#pragma once

namespace rba {

class Engine : public CudaPool {
  static constexpr float kMinDamping = 1e-6f, kMaxDamping = 1e16f, kObjectiveTolerance = 1e-7f;

 public:
  const rba_settings s;
  const int C, P, N, size;
  int P_short = 0, long_obs_base = 0, num_cam_chunks = 0;
  bool use_dense_schur = false;
  int num_off_blocks = 0;
  int last_bad_obs = 0, last_jac_masked = 0;
  double setup_ms = 0.0;
  Float2 cost{0.0f, 0.0f};
  float slope = 0.0f;

  template <class Real>
  Engine(int cam_cnt, int pt_cnt, int obs_cnt, const Real* h_cams, const Real* h_pts, const Real* h_obs,
         const int32_t* h_cidx, const int32_t* h_pidx, const rba_settings& settings, bool allow_dense = true)
      : s(settings), C(cam_cnt), P(pt_cnt), N(obs_cnt), size(9 * cam_cnt) {
    const auto t_setup0 = std::chrono::steady_clock::now();

    std::vector<int> counts(P, 0);
    for (int i = 0; i < N; ++i) ++counts[h_pidx[i]];

    old_to_new_.resize(P);
    new_to_old_.resize(P);
    int short_idx = 0;
    for (int i = 0; i < P; ++i) {
      if (counts[i] <= kShortMaxObs) {
        old_to_new_[i] = short_idx;
        new_to_old_[short_idx] = i;
        ++short_idx;
      }
    }
    P_short = short_idx;
    int long_idx = P_short;
    for (int i = 0; i < P; ++i) {
      if (counts[i] > kShortMaxObs) {
        old_to_new_[i] = long_idx;
        new_to_old_[long_idx] = i;
        ++long_idx;
      }
    }

    std::vector<int> track_off(P + 1, 0);
    for (int i = 0; i < P; ++i) track_off[i + 1] = track_off[i] + counts[new_to_old_[i]];
    long_obs_base = track_off[P_short];

    std::vector<int> cursor = track_off;
    std::vector<int> view_t(N), owner_t(N);
    std::vector<Float2> px_t(2 * Size(N));
    std::vector<int> cam_counts(C, 0);
    for (int i = 0; i < N; ++i) {
      const int np = old_to_new_[h_pidx[i]];
      const int slot = cursor[np]++;
      const int c = h_cidx[i];
      view_t[slot] = c;
      owner_t[slot] = np;
      px_t[2 * Size(slot)] = split_f64(static_cast<double>(h_obs[2 * Size(i)]));
      px_t[2 * Size(slot) + 1] = split_f64(static_cast<double>(h_obs[2 * Size(i) + 1]));
      ++cam_counts[c];
    }

    // Sort each landmark's observations by ascending camera index (deterministic & enables dense pair CSR)
    bool has_dup_cam = false;
    Size total_off_pairs = 0;
    for (int p = 0; p < P; ++p) {
      const int b = track_off[p], e = track_off[p + 1], deg = e - b;
      // Insertion sort by view_t[slot]
      for (int i = b + 1; i < e; ++i) {
        const int vc = view_t[i];
        const Float2 px0 = px_t[2 * Size(i)], px1 = px_t[2 * Size(i) + 1];
        int j = i - 1;
        while (j >= b && view_t[j] > vc) {
          view_t[j + 1] = view_t[j];
          px_t[2 * Size(j + 1)] = px_t[2 * Size(j)];
          px_t[2 * Size(j + 1) + 1] = px_t[2 * Size(j) + 1];
          --j;
        }
        view_t[j + 1] = vc;
        px_t[2 * Size(j + 1)] = px0;
        px_t[2 * Size(j + 1) + 1] = px1;
      }
      for (int i = b + 1; i < e; ++i) {
        if (view_t[i] == view_t[i - 1]) has_dup_cam = true;
      }
      total_off_pairs += Size(deg) * Size(deg > 0 ? deg - 1 : 0) / 2;
    }

    std::vector<int> cam_off(C + 1, 0);
    for (int c = 0; c < C; ++c) cam_off[c + 1] = cam_off[c] + cam_counts[c];
    std::vector<int> cam_cur = cam_off;
    std::vector<int> cam_slot(N);
    for (int slot = 0; slot < N; ++slot) cam_slot[cam_cur[view_t[slot]]++] = slot;

    std::vector<int> cam_chunk_off(C + 1, 0);
    std::vector<CamChunkDesc> cam_chunks;
    cam_chunks.reserve(C + N / kCamChunk + 1);
    for (int c = 0; c < C; ++c) {
      cam_chunk_off[c] = int(cam_chunks.size());
      const int b = cam_off[c], cnt = cam_off[c + 1] - b;
      for (int off = 0; off < cnt; off += kCamChunk) {
        cam_chunks.push_back({c, b + off, std::min(kCamChunk, cnt - off)});
      }
    }
    cam_chunk_off[C] = int(cam_chunks.size());
    num_cam_chunks = int(cam_chunks.size());

    // Split cameras & permuted points into Float2 (48-bit mantissa)
    std::vector<Float2> cams_f2(size);
    for (int i = 0; i < size; ++i) cams_f2[i] = split_f64(static_cast<double>(h_cams[i]));
    std::vector<Float2> pts_f2(3 * Size(P));
    for (int np = 0; np < P; ++np) {
      const int op = new_to_old_[np];
      for (int d = 0; d < 3; ++d) pts_f2[3 * Size(np) + d] = split_f64(static_cast<double>(h_pts[3 * Size(op) + d]));
    }

    d_cam_ = store(cams_f2.data(), size);
    d_pt_ = store(pts_f2.data(), 3 * Size(P));
    d_px_ = store(px_t.data(), 2 * Size(N));
    d_view_ = store(view_t.data(), N);
    d_owner_ = store(owner_t.data(), N);
    d_track_off_ = store(track_off.data(), P + 1);
    d_cam_off_ = store(cam_off.data(), C + 1);
    d_cam_slot_ = store(cam_slot.data(), N);
    d_cam_chunk_off_ = store(cam_chunk_off.data(), C + 1);
    d_cam_chunks_ = store(cam_chunks.data(), num_cam_chunks);

    d_R_ = allocate<Float2>(size);
    d_rec_ = allocate<float4>(6 * Size(N));
    d_jl_ = allocate<float>(6 * Size(N));
    d_r_obs_ = allocate<float>(2 * Size(N));
    d_grad_ = allocate<float>(Size(size) + 3 * Size(P));
    d_scale_ = allocate<float>(size);
    d_pt_norm_ = allocate<float>(3 * Size(P));
    d_H_ = allocate<float>(45 * Size(C));
    d_L_ = allocate<float>(45 * Size(C));
    d_upper_ = allocate<float>(6 * Size(P));
    d_u0_ = allocate<float4>(P);
    d_u_ = allocate<float4>(P);
    d_energy_ = allocate<Float2>(P);
    d_chunk_out_ = allocate<Float2>(10 * Size(std::max(1, num_cam_chunks)));

    const Size long_scratch_elems = 3 * (2 * Size(N - long_obs_base) + 3 * Size(P - P_short));
    d_qr_scratch_ = (P > P_short) ? allocate<float>(long_scratch_elems) : nullptr;

    const int max_chunks = std::max({ceil_div(N, kChunk), ceil_div(P, kChunk), ceil_div(size + 3 * P, kChunk), size});
    d_f2_buf_ = allocate<Float2>(Size(std::max(3 * C, max_chunks)));
    d_f2_buf2_ = allocate<Float2>(Size(std::max(size, max_chunks)));
    d_max_buf_ = allocate<float>(ceil_div(size + 3 * P, kChunk));
    d_scalars_ = allocate<Scalars>(1);

    // Hybrid Explicit Dense Schur S setup for C <= 512 (pre-built deterministic pair CSR)
    if (allow_dense && s.preconditioner == RBA_BLOCK_JACOBI && C <= kDenseMaxCameras && C >= 2 && !has_dup_cam &&
        total_off_pairs > 0 && total_off_pairs <= kDenseMaxPairs) {
      const int max_buckets = C * (C - 1) / 2;
      auto pair_bucket = [this](int c1, int c2) -> int {
        return c1 * (2 * C - c1 - 1) / 2 + (c2 - c1 - 1);
      };
      std::vector<int> bcnt(max_buckets, 0);
      for (int p = 0; p < P; ++p) {
        const int b = track_off[p], e = track_off[p + 1];
        for (int i = b; i < e; ++i) {
          const int c1 = view_t[i];
          for (int j = i + 1; j < e; ++j) ++bcnt[pair_bucket(c1, view_t[j])];
        }
      }
      std::vector<int> b_to_id(max_buckets, -1);
      std::vector<int> block_c1, block_c2, pair_off;
      block_c1.reserve(max_buckets);
      block_c2.reserve(max_buckets);
      pair_off.reserve(max_buckets + 1);
      int running = 0;
      for (int c1 = 0; c1 < C; ++c1) {
        for (int c2 = c1 + 1; c2 < C; ++c2) {
          const int bk = pair_bucket(c1, c2);
          if (bcnt[bk] > 0) {
            b_to_id[bk] = int(block_c1.size());
            block_c1.push_back(c1);
            block_c2.push_back(c2);
            pair_off.push_back(running);
            running += bcnt[bk];
          }
        }
      }
      pair_off.push_back(running);
      num_off_blocks = int(block_c1.size());

      std::vector<int> pcur = pair_off;
      std::vector<int> pair_e(running), pair_f(running);
      for (int p = 0; p < P; ++p) {
        const int b = track_off[p], e = track_off[p + 1];
        for (int i = b; i < e; ++i) {
          const int c1 = view_t[i];
          for (int j = i + 1; j < e; ++j) {
            const int id = b_to_id[pair_bucket(c1, view_t[j])];
            const int dst = pcur[id]++;
            pair_e[dst] = i;
            pair_f[dst] = j;
          }
        }
      }

      d_block_c1_ = store(block_c1.data(), num_off_blocks);
      d_block_c2_ = store(block_c2.data(), num_off_blocks);
      d_pair_off_ = store(pair_off.data(), num_off_blocks + 1);
      d_pair_e_ = store(pair_e.data(), running);
      d_pair_f_ = store(pair_f.data(), running);
      d_Y_ = allocate<float>(32 * Size(N));
      d_S_ = allocate<float>(Size(size) * Size(size));
      use_dense_schur = true;
    }

    launch(ceil_div(C, 128), 128, PrecomputeRotations{d_cam_, d_R_, C});
    int bad = 0;
    cost = eval_objective(d_cam_, d_R_, d_pt_, bad);
    last_bad_obs = bad;
    check(bad == 0 && std::isfinite(merge_f2(cost)), RBA_UNDEFINED_OBJECTIVE);
    linearize_state();
    const auto t_setup1 = std::chrono::steady_clock::now();
    setup_ms = std::chrono::duration<double, std::milli>(t_setup1 - t_setup0).count();
  }

  Float2 eval_objective(const Float2* cam, const Float2* R, const Float2* pt, int& bad_out) {
    h_int()[0] = 0;
    const int chunks = ceil_div(N, kChunk);
    launch(ceil_div(chunks, 4), 128, LossSum{make_scene(cam, R, pt), d_f2_buf_, d_int_mapped()});
    launch(1, 32, ReduceFloat2Final{d_f2_buf_, chunks, d_f2_mapped()});
    sync();
    bad_out = h_int()[0];
    return *h_f2();
  }

  Float2 sum_f2_array(const Float2* arr, int count) {
    const int chunks = ceil_div(count, kChunk);
    launch(ceil_div(chunks, 4), 128, SumFloat2Chunks{arr, count, d_f2_buf2_});
    launch(1, 32, ReduceFloat2Final{d_f2_buf2_, chunks, d_f2_mapped()});
    sync();
    return *h_f2();
  }

  Float2 dot2_vec(const float* a, const float* b, int count) {
    const int chunks = ceil_div(count, kChunk);
    launch(ceil_div(chunks, 4), 128, Dot2Chunks{a, b, count, d_f2_buf2_});
    launch(1, 32, ReduceFloat2Final{d_f2_buf2_, chunks, d_f2_mapped()});
    sync();
    return *h_f2();
  }

  float diff_norm2(const float* a, const float* b, int count) {
    const int chunks = ceil_div(count, kChunk);
    launch(ceil_div(chunks, 4), 128, SubVecNorm2{a, b, count, d_f2_buf2_});
    launch(1, 32, ReduceFloat2Final{d_f2_buf2_, chunks, d_f2_mapped()});
    sync();
    return h_f2()->hi + h_f2()->lo;
  }

  void linearize_state() {
    h_int()[1] = 0;
    launch(ceil_div(N, 256), 256,
           Linearize{make_scene(d_cam_, d_R_, d_pt_), d_rec_, d_jl_, d_r_obs_, d_int_mapped() + 1});
    const Size cam_norm_smem = Size(4 * 4 * 9) * sizeof(float);
    launch(C, 128, CameraNormals{Csr{d_cam_off_, d_cam_slot_}, d_rec_, d_r_obs_, d_grad_, d_scale_}, cam_norm_smem);
    launch(ceil_div(P, 256), 256, LandmarkNormals{P, N, d_track_off_, d_jl_, d_r_obs_, d_grad_ + size, d_pt_norm_});

    const int total_g = size + 3 * P;
    const int chunks = ceil_div(total_g, kChunk);
    launch(ceil_div(chunks, 4), 128, ReduceMaxAbs{d_grad_, total_g, d_max_buf_});
    std::vector<float> h_max(chunks);
    load(h_max.data(), d_max_buf_, chunks);
    last_jac_masked = h_int()[1];
    float hi = 0.0f;
    for (float v : h_max) {
      check(std::isfinite(v), RBA_UNDEFINED_OBJECTIVE);
      hi = std::max(hi, v);
    }
    slope = hi;

    if (s.preconditioner == RBA_POWER_SERIES) {
      const Size blk_smem = Size(4 * 45) * sizeof(float);
      launch(C, 128, CameraBlocks<false>{Csr{d_cam_off_, d_cam_slot_}, d_rec_, d_H_}, blk_smem);
    }
  }

  void factor_damping(float damping, bool need_camera_chol, bool build_dense) {
    if (P_short > 0) {
      const int max_rows = 2 * kShortMaxObs;
      const Size smem = Size(4 * 96 * (max_rows + 3)) * sizeof(float);
      launch(ceil_div(P_short, 128), 128,
             FactorLandmarks<1>{0, P_short, max_rows, N, 0, d_track_off_, d_jl_, d_r_obs_, d_pt_norm_, damping, d_rec_,
                                nullptr, d_upper_, d_u0_, d_energy_},
             smem);
    }
    if (P > P_short) {
      launch(ceil_div(P - P_short, 4), 128,
             FactorLandmarks<32>{P_short, P, 0, N, long_obs_base, d_track_off_, d_jl_, d_r_obs_, d_pt_norm_, damping,
                                 d_rec_, d_qr_scratch_, d_upper_, d_u0_, d_energy_});
    }
    if (!need_camera_chol) return;

    if (s.preconditioner == RBA_BLOCK_JACOBI) {
      const Size blk_smem = Size(4 * 45) * sizeof(float);
      launch(C, 128, CameraBlocks<true>{Csr{d_cam_off_, d_cam_slot_}, d_rec_, d_H_}, blk_smem);
    }
    launch(ceil_div(C, 128), 128, FactorCameras{d_H_, damping, d_L_, C});

    if (build_dense && use_dense_schur) {
      memset_zero(d_S_, Size(size) * Size(size) * sizeof(float));
      launch(ceil_div(N, 256), 256, BuildY{N, d_rec_, d_Y_});
      launch(ceil_div(num_off_blocks, 4), 128,
             AssembleOffDiagS{num_off_blocks, size, d_block_c1_, d_block_c2_, d_pair_off_, d_pair_e_, d_pair_f_, d_Y_,
                              d_S_});
      launch(ceil_div(C, 128), 128, WriteDiagS{C, size, d_H_, damping, d_S_});
    }
  }

  void run_landmark_reduce(const float* x_vec, const Scalars* guard = nullptr) {
    if (P_short > 0) {
      launch(ceil_div(P_short, 256), 256,
             LandmarkReduce<1>{0, P_short, d_track_off_, d_view_, d_rec_, x_vec, d_u_, guard});
    }
    if (P > P_short) {
      launch(ceil_div(P - P_short, 4), 128,
             LandmarkReduce<32>{P_short, P, d_track_off_, d_view_, d_rec_, x_vec, d_u_, guard});
    }
  }

  template <GatherMode M>
  void run_camera_gather(const float4* u_vec, const float* x_vec, const float* r_vec, float damping, float* out_vec,
                         float* z_vec, Float2* partial, const Scalars* guard) {
    const Size smem = Size(4 * 2 * 10) * sizeof(float);
    launch(num_cam_chunks, 128,
           CameraGatherChunk<M>{d_cam_chunks_, d_cam_slot_, d_owner_, d_rec_, u_vec, x_vec, r_vec, d_chunk_out_, guard},
           smem);
    launch(ceil_div(C, 128), 128,
           CameraFinalize<M>{C, d_cam_chunk_off_, d_chunk_out_, x_vec, r_vec, d_L_, damping, out_vec, z_vec, partial,
                             guard});
  }

  float apply_operator_abi(const float* d_x, float damping, float* d_y) {
    factor_damping(damping, false, false);
    run_landmark_reduce(d_x, nullptr);
    run_camera_gather<MODE_SCHUR>(d_u_, d_x, nullptr, damping, d_y, nullptr, d_f2_buf_, nullptr);
    const Float2 curv = sum_f2_array(d_f2_buf_, C);
    return curv.hi + curv.lo;
  }

  double compare_dense_vs_implicit(const float* d_x, float damping) {
    factor_damping(damping, true, true);
    float* d_y_imp = allocate<float>(size);
    float* d_y_dns = allocate<float>(size);
    run_landmark_reduce(d_x, nullptr);
    run_camera_gather<MODE_SCHUR>(d_u_, d_x, nullptr, damping, d_y_imp, nullptr, d_f2_buf_, nullptr);
    launch(ceil_div(size, 4), 128, DenseGemvSchur{size, d_S_, d_x, d_y_dns, d_f2_buf2_, nullptr});
    const double num = std::sqrt(std::max(0.0, static_cast<double>(diff_norm2(d_y_dns, d_y_imp, size))));
    const Float2 ref2 = dot2_vec(d_y_imp, d_y_imp, size);
    const double den = std::sqrt(std::max(1e-30, merge_f2(ref2)));
    return num / den;
  }

  template <class Real>
  void solve_common(int32_t& out_stop, int32_t& out_steps, int32_t& out_pcg, int32_t& out_ops, double& out_obj,
                    double& out_solve_ms, Real* out_cams, Real* out_pts) {
    const auto t_solve0 = std::chrono::steady_clock::now();

    float* d_x = allocate<float>(size);
    float* d_b = allocate<float>(size);
    float* d_r = allocate<float>(size);
    float* d_z = allocate<float>(size);
    float* d_p = allocate<float>(size);
    float* d_img = allocate<float>(size);
    Float2* d_trial_cam = allocate<Float2>(size);
    Float2* d_trial_R = allocate<Float2>(size);
    Float2* d_trial_pt = allocate<Float2>(3 * Size(P));

    const bool use_power = (s.preconditioner == RBA_POWER_SERIES && s.power_order > 0);
    const float target_grad = 1e-6f * slope;

    float damping = std::max(s.initial_damping, kMinDamping);
    float nu = 2.0f;
    float eta = std::max(s.pcg_tolerance, 0.1f);
    int ftol_streak = 0;
    int steps = 0, total_pcg = 0, total_ops = 0;
    int stop = (slope > 0.0f) ? RBA_STOP_LIMIT : RBA_STOP_GRADIENT;

    for (; stop == RBA_STOP_LIMIT && steps < s.max_lm_steps; ++steps) {
      // 1. Factor damped QR, camera Cholesky, and (if C<=512 & BJ) explicit dense Schur S
      factor_damping(damping, true, use_dense_schur);
      ++total_ops;
      const Float2 u0_e = sum_f2_array(d_energy_, P);

      // 2. Form RHS b = -Jc^T (r - Q1 u0), solve z = M^-1 b
      run_camera_gather<MODE_RHS>(d_u0_, nullptr, d_r_obs_, damping, d_r, d_z, d_f2_buf_, nullptr);
      if (use_dense_schur) {
        launch(ceil_div(size, 256), 256, CopyVec{d_r, d_b, size});
      }
      if (use_power) {
        for (int k = 0; k < s.power_order; ++k) {
          ++total_ops;
          run_landmark_reduce(d_z, nullptr);
          run_camera_gather<MODE_POWER>(d_u_, nullptr, d_r, damping, nullptr, d_z, d_f2_buf2_, nullptr);
        }
      }
      launch(1, 32, PcgInitScalars{d_f2_buf_, use_power ? d_f2_buf2_ : nullptr, C, d_scalars_, d_scalars_mapped()});
      launch(ceil_div(size, 256), 256, PcgInitXP{d_z, d_x, d_p, size});
      sync();

      const float tol2 = s.pcg_tolerance * s.pcg_tolerance;
      const float r0_norm2 = h_scalars()->r0_norm2;

      auto run_implicit_pcg = [&]() {
        int queued = 0;
        while (queued < s.max_pcg_iterations && !h_scalars()->done) {
          const int batch = std::min(kPcgBatchImplicit, s.max_pcg_iterations - queued);
          for (int b = 0; b < batch; ++b) {
            run_landmark_reduce(d_p, d_scalars_);
            run_camera_gather<MODE_SCHUR>(d_u_, d_p, nullptr, damping, d_img, nullptr, d_f2_buf2_, d_scalars_);
            launch(1, 32, PcgSetAlpha{d_f2_buf2_, C, d_scalars_});
            launch(ceil_div(C, 128), 128, PcgUpdateXRZ{d_scalars_, d_p, d_img, d_L_, d_x, d_r, d_z, d_f2_buf_, C});
            if (use_power) {
              for (int k = 0; k < s.power_order; ++k) {
                run_landmark_reduce(d_z, d_scalars_);
                run_camera_gather<MODE_POWER>(d_u_, nullptr, d_r, damping, nullptr, d_z, d_f2_buf2_, d_scalars_);
              }
            }
            launch(1, 32,
                   PcgFinishIter{d_f2_buf_, use_power ? d_f2_buf2_ : nullptr, C, tol2, eta, s.pcg_restart_threshold,
                                 s.max_pcg_iterations, d_scalars_, d_scalars_mapped(), (b == batch - 1) ? 1 : 0});
            launch(ceil_div(size, 256), 256, PcgUpdateP{d_scalars_, d_z, d_p, size});
          }
          sync();
          queued += batch;
        }
      };

      if (use_dense_schur) {
        // Fast batched K=8 dense GEMV PCG on explicit S
        int queued = 0;
        while (queued < s.max_pcg_iterations && !h_scalars()->done) {
          const int batch = std::min(kPcgBatchDense, s.max_pcg_iterations - queued);
          for (int b = 0; b < batch; ++b) {
            launch(ceil_div(size, 4), 128, DenseGemvSchur{size, d_S_, d_p, d_img, d_f2_buf2_, d_scalars_});
            launch(1, 32, PcgSetAlpha{d_f2_buf2_, size, d_scalars_});
            launch(ceil_div(C, 128), 128, PcgUpdateXRZ{d_scalars_, d_p, d_img, d_L_, d_x, d_r, d_z, d_f2_buf_, C});
            launch(1, 32,
                   PcgFinishIter{d_f2_buf_, nullptr, C, tol2, eta, s.pcg_restart_threshold, s.max_pcg_iterations,
                                 d_scalars_, d_scalars_mapped(), (b == batch - 1) ? 1 : 0});
            launch(ceil_div(size, 256), 256, PcgUpdateP{d_scalars_, d_z, d_p, size});
          }
          sync();
          queued += batch;
        }
        // Breakdown at iter 0 -> M^-1 b (stored in d_p)
        if (h_scalars()->breakdown && h_scalars()->iterations == 0) {
          launch(ceil_div(size, 256), 256, CopyVec{d_p, d_x, size});
        }
        // Verify residual against implicit operator S_imp(x)
        run_landmark_reduce(d_x, nullptr);
        run_camera_gather<MODE_SCHUR>(d_u_, d_x, nullptr, damping, d_img, nullptr, d_f2_buf2_, nullptr);
        const float imp_res2 = diff_norm2(d_b, d_img, size);
        const float max_allowed = std::max(4.0f * eta * eta, 0.25f) * r0_norm2;
        if (r0_norm2 > 0.0f && (!(imp_res2 <= max_allowed) || h_scalars()->breakdown)) {
          // Fallback to implicit PCG from scratch
          run_camera_gather<MODE_RHS>(d_u0_, nullptr, d_r_obs_, damping, d_r, d_z, d_f2_buf_, nullptr);
          launch(1, 32, PcgInitScalars{d_f2_buf_, nullptr, C, d_scalars_, d_scalars_mapped()});
          launch(ceil_div(size, 256), 256, PcgInitXP{d_z, d_x, d_p, size});
          sync();
          run_implicit_pcg();
        }
      } else {
        run_implicit_pcg();
      }

      const int pcg_done = h_scalars()->iterations;
      total_pcg += pcg_done;
      total_ops += pcg_done * (1 + (use_power ? s.power_order : 0));
      const double pcg_model = static_cast<double>(h_scalars()->model);

      // 4. Back-substitute landmarks & retract cameras in Float2
      ++total_ops;
      run_landmark_reduce(d_x, nullptr);
      launch(ceil_div(P, 256), 256,
             Backsub{P, d_track_off_, d_upper_, d_pt_norm_, d_pt_, d_u0_, d_u_, d_trial_pt, d_energy_});
      launch(ceil_div(C, 128), 128, RetractCameras{d_cam_, d_scale_, d_x, d_trial_cam, d_trial_R, C});

      int trial_bad = 0;
      const Float2 next_cost = eval_objective(d_trial_cam, d_trial_R, d_trial_pt, trial_bad);
      const double cur_f64 = merge_f2(cost);
      const double nxt_f64 = (trial_bad > 0) ? HUGE_VAL : merge_f2(next_cost);
      const double actual_gain = cur_f64 - nxt_f64;

      const Float2 dl_e = sum_f2_array(d_energy_, P);
      const Float2 xx = dot2_vec(d_x, d_x, size);
      const double model_gain =
          0.5 * (merge_f2(u0_e) + pcg_model + static_cast<double>(damping) * (merge_f2(xx) + merge_f2(dl_e)));

      if (trial_bad > 0 || !std::isfinite(nxt_f64) || !std::isfinite(model_gain) || !(model_gain > 0.0)) {
        damping *= 10.0f;
        nu = std::min(nu * 2.0f, 16.0f);
        eta = std::max(s.pcg_tolerance, eta * 0.3f);
        ftol_streak = 0;
        if (model_gain <= 1e-12 * std::max(cur_f64, 1.0) && trial_bad == 0) {
          stop = RBA_STOP_OBJECTIVE;
        } else if (damping > kMaxDamping) {
          stop = RBA_STOP_DAMPING;
        }
        continue;
      }

      const double rho = actual_gain / model_gain;
      if (actual_gain > 0.0 && rho > 1e-3) {
        std::swap(d_cam_, d_trial_cam);
        std::swap(d_R_, d_trial_R);
        std::swap(d_pt_, d_trial_pt);
        const double rel_dec = actual_gain / std::max(cur_f64, 1e-30);
        cost = next_cost;
        last_bad_obs = 0;
        if (rel_dec < 1e-3) eta = std::max(s.pcg_tolerance, eta * 0.3f);
        if (rel_dec <= static_cast<double>(kObjectiveTolerance) && rho >= 0.25) {
          ++ftol_streak;
          if (ftol_streak >= 2) stop = RBA_STOP_OBJECTIVE;
        } else {
          ftol_streak = 0;
        }
        linearize_state();
        if (slope <= target_grad) stop = RBA_STOP_GRADIENT;

        const double q = 2.0 * rho - 1.0;
        const float f = static_cast<float>(1.0 - q * q * q);
        const float lo_clamp = std::max(s.damping_decrease, 1.0f / 3.0f);
        const float hi_clamp = (rho >= 0.25) ? 1.0f : 2.0f;
        damping = std::max(damping * std::min(hi_clamp, std::max(lo_clamp, f)), kMinDamping);
        nu = 2.0f;
      } else {
        if (model_gain <= 1e-12 * std::max(cur_f64, 1.0)) {
          stop = RBA_STOP_OBJECTIVE;
          continue;
        }
        damping *= nu;
        nu = std::min(nu * 2.0f, 16.0f);
        eta = std::max(s.pcg_tolerance, eta * 0.3f);
        ftol_streak = 0;
        if (damping > kMaxDamping) stop = RBA_STOP_DAMPING;
      }
    }

    std::vector<Float2> cams_f2(size), pts_f2(3 * Size(P));
    load(cams_f2.data(), d_cam_, size);
    load(pts_f2.data(), d_pt_, 3 * Size(P));
    for (int i = 0; i < size; ++i) out_cams[i] = static_cast<Real>(merge_f2(cams_f2[i]));
    for (int np = 0; np < P; ++np) {
      const int op = new_to_old_[np];
      for (int d = 0; d < 3; ++d) out_pts[3 * Size(op) + d] = static_cast<Real>(merge_f2(pts_f2[3 * Size(np) + d]));
    }
    const auto t_solve1 = std::chrono::steady_clock::now();
    out_solve_ms = std::chrono::duration<double, std::milli>(t_solve1 - t_solve0).count();
    out_stop = stop;
    out_steps = steps;
    out_pcg = total_pcg;
    out_ops = total_ops;
    out_obj = merge_f2(cost);
  }

 private:
  SceneDev make_scene(const Float2* cam, const Float2* R, const Float2* pt) const {
    return {N, s.loss, s.huber_delta, cam, R, pt, d_px_, d_view_, d_owner_};
  }

  std::vector<int> old_to_new_, new_to_old_;
  Float2 *d_cam_{}, *d_pt_{}, *d_px_{}, *d_R_{};
  float *d_jl_{}, *d_r_obs_{}, *d_grad_{}, *d_scale_{}, *d_pt_norm_{}, *d_H_{}, *d_L_{}, *d_upper_{}, *d_qr_scratch_{};
  float *d_max_buf_{}, *d_Y_{}, *d_S_{};
  float4 *d_rec_{}, *d_u0_{}, *d_u_{};
  int *d_view_{}, *d_owner_{}, *d_track_off_{}, *d_cam_off_{}, *d_cam_slot_{}, *d_cam_chunk_off_{};
  int *d_block_c1_{}, *d_block_c2_{}, *d_pair_off_{}, *d_pair_e_{}, *d_pair_f_{};
  CamChunkDesc* d_cam_chunks_{};
  Float2 *d_energy_{}, *d_f2_buf_{}, *d_f2_buf2_{}, *d_chunk_out_{};
  Scalars* d_scalars_{};
};

template <class Body>
int32_t guarded(Body body) noexcept {
  try {
    body();
    return RBA_OK;
  } catch (rba_status status) {
    return status;
  } catch (const std::bad_alloc&) {
    return RBA_OUT_OF_MEMORY;
  } catch (...) {
    return RBA_INTERNAL_ERROR;
  }
}

}  // namespace rba
