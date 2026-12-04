import MLX

package enum Raon1MLAKernel {
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    private static let singlePassKernel = makeSinglePassKernel()
    private static let splitPass1Kernel = makeSplitPass1Kernel()
    private static let splitPass2Kernel = makeSplitPass2Kernel()

    package static func canUseKernel(
        qAbs: MLXArray,
        qExtra: MLXArray,
        latent: MLXArray,
        extra: MLXArray
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              supportedDTypes.contains(qAbs.dtype),
              qAbs.dtype == qExtra.dtype,
              qAbs.dtype == latent.dtype,
              qAbs.dtype == extra.dtype,
              qAbs.ndim == 4, qExtra.ndim == 4, latent.ndim == 4, extra.ndim == 4,
              qAbs.dim(2) == 1, qExtra.dim(2) == 1,
              latent.dim(1) == 1, extra.dim(1) == 1
        else {
            return false
        }
        let batch = qAbs.dim(0)
        let heads = qAbs.dim(1)
        let dk = qAbs.dim(3)
        let dr = qExtra.dim(3)
        let kvLen = latent.dim(2)
        return batch > 0 && heads > 0 && kvLen > 0
            && dk > 0 && dk <= 512 && dr > 0 && dr <= 128
            && (dk <= 32 || dk.isMultiple(of: 32))
            && (dr <= 32 || dr.isMultiple(of: 32))
            && qExtra.shape == [batch, heads, 1, dr]
            && latent.shape == [batch, 1, kvLen, dk]
            && extra.shape == [batch, 1, kvLen, dr]
    }

    package static func run(
        qAbs: MLXArray,
        qExtra: MLXArray,
        latent: MLXArray,
        extra: MLXArray,
        scale: Float
    ) -> MLXArray {
        let batch = qAbs.dim(0)
        let heads = qAbs.dim(1)
        let dk = qAbs.dim(3)
        let dr = qExtra.dim(3)
        let kvLen = latent.dim(2)
        let dtype = qAbs.dtype
        let scaleArr = MLXArray([scale])

        let qL = contiguous(qAbs)
        let qR = contiguous(qExtra)
        let kL = contiguous(latent)
        let kR = contiguous(extra)

        if kvLen <= 512 {
            let out = singlePassKernel(
                [qL, qR, kL, kR, scaleArr],
                template: [("InT", dtype), ("Dk", dk), ("Dr", dr)],
                grid: (32, 1, batch * heads),
                threadGroup: (32, 1, 1),
                outputShapes: [[batch, heads, 1, dk]],
                outputDTypes: [dtype]
            )[0]
            return out
        }

        let numSplits = min(16, (kvLen + 255) / 256)
        let splitsArr = MLXArray([Int32(numSplits)])
        let pass1 = splitPass1Kernel(
            [qL, qR, kL, kR, scaleArr, splitsArr],
            template: [("InT", dtype), ("Dk", dk), ("Dr", dr)],
            grid: (32, numSplits, batch * heads),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch * heads, numSplits, dk], [batch * heads, numSplits], [batch * heads, numSplits]],
            outputDTypes: [.float32, .float32, .float32]
        )
        return splitPass2Kernel(
            [pass1[0], pass1[1], pass1[2], splitsArr],
            template: [("InT", dtype), ("Dk", dk)],
            grid: (32, 1, batch * heads),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch, heads, 1, dk]],
            outputDTypes: [dtype]
        )[0]
    }
}

extension Raon1MLAKernel {
    private static func makeSinglePassKernel() -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "raon1_mla_decode_single",
            inputNames: ["q_abs", "q_extra", "latent", "extra", "scale"],
            outputNames: ["out"],
            source: Raon1MLAMetal.singleSource
        )
    }

    private static func makeSplitPass1Kernel() -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "raon1_mla_decode_split_p1",
            inputNames: ["q_abs", "q_extra", "latent", "extra", "scale", "num_splits"],
            outputNames: ["part_out", "part_m", "part_l"],
            source: Raon1MLAMetal.splitPass1Source
        )
    }

    private static func makeSplitPass2Kernel() -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "raon1_mla_decode_split_p2",
            inputNames: ["part_out", "part_m", "part_l", "num_splits"],
            outputNames: ["out"],
            source: Raon1MLAMetal.splitPass2Source
        )
    }
}

private enum Raon1MLAMetal {
    static let singleSetup = """
        const size_t H = size_t(q_abs_shape[1]);
        const size_t K = size_t(latent_shape[2]);
        const size_t n = size_t(thread_position_in_grid.z);
        const size_t b = n / H;
        const int lane = int(thread_index_in_simdgroup);
        constexpr int N_L = (Dk + 31) / 32;
        constexpr int N_R = (Dr + 31) / 32;

        auto q_l_ptr = q_abs + n * size_t(Dk);
        auto q_r_ptr = q_extra + n * size_t(Dr);
        auto k_l_ptr = latent + b * K * size_t(Dk);
        auto k_r_ptr = extra + b * K * size_t(Dr);
        """

    static let loadQueriesAndLoop = """
        float q_l[N_L];
        for (int i = 0; i < N_L; ++i) {
          int idx = lane + i * 32;
          q_l[i] = idx < Dk ? float(q_l_ptr[idx]) : 0.0f;
        }
        float q_r[N_R];
        for (int i = 0; i < N_R; ++i) {
          int idx = lane + i * 32;
          q_r[i] = idx < Dr ? float(q_r_ptr[idx]) : 0.0f;
        }

        float acc[N_L];
        for (int i = 0; i < N_L; ++i) { acc[i] = 0.0f; }
        float m_val = 0.0f;
        float l_sum = 0.0f;
        const float sc = scale[0];

        for (size_t t = k_start; t < k_end; ++t) {
          float s = 0.0f;
          float lv[N_L];
          for (int i = 0; i < N_L; ++i) {
            int idx = lane + i * 32;
            lv[i] = idx < Dk ? float(k_l_ptr[idx]) : 0.0f;
            s = fma(q_l[i], lv[i], s);
          }
          for (int i = 0; i < N_R; ++i) {
            int idx = lane + i * 32;
            if (idx < Dr) { s = fma(q_r[i], float(k_r_ptr[idx]), s); }
          }
          float score = simd_sum(s) * sc;
          if (t == k_start) {
            m_val = score;
            l_sum = 1.0f;
            for (int i = 0; i < N_L; ++i) { acc[i] = lv[i]; }
          } else {
            float m_new = max(m_val, score);
            float alpha = exp(m_val - m_new);
            float beta = exp(score - m_new);
            l_sum = fma(l_sum, alpha, beta);
            for (int i = 0; i < N_L; ++i) { acc[i] = fma(acc[i], alpha, beta * lv[i]); }
            m_val = m_new;
          }
          k_l_ptr += size_t(Dk);
          k_r_ptr += size_t(Dr);
        }
        """

    static let singleSource = singleSetup + """
        const size_t k_start = 0;
        const size_t k_end = K;
        """ + loadQueriesAndLoop + """
        auto out_ptr = out + n * size_t(Dk);
        float inv_l = 1.0f / l_sum;
        for (int i = 0; i < N_L; ++i) {
          int idx = lane + i * 32;
          if (idx < Dk) { out_ptr[idx] = static_cast<InT>(acc[i] * inv_l); }
        }
        """

    static let splitPass1Source = """
        const size_t H = size_t(q_abs_shape[1]);
        const size_t K = size_t(latent_shape[2]);
        const size_t splits = size_t(num_splits[0]);
        const size_t split_idx = size_t(thread_position_in_grid.y);
        const size_t n = size_t(thread_position_in_grid.z);
        const size_t b = n / H;
        const int lane = int(thread_index_in_simdgroup);
        constexpr int N_L = (Dk + 31) / 32;
        constexpr int N_R = (Dr + 31) / 32;

        const size_t chunk = (K + splits - 1) / splits;
        const size_t k_start = min(split_idx * chunk, K);
        const size_t k_end = min(k_start + chunk, K);
        const size_t slot = n * splits + split_idx;
        auto p_out = part_out + slot * size_t(Dk);

        if (k_start >= k_end) {
          if (lane == 0) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
          }
          for (int i = 0; i < N_L; ++i) {
            int idx = lane + i * 32;
            if (idx < Dk) { p_out[idx] = 0.0f; }
          }
          return;
        }

        auto q_l_ptr = q_abs + n * size_t(Dk);
        auto q_r_ptr = q_extra + n * size_t(Dr);
        auto k_l_ptr = latent + (b * K + k_start) * size_t(Dk);
        auto k_r_ptr = extra + (b * K + k_start) * size_t(Dr);
        """ + loadQueriesAndLoop + """
        if (lane == 0) {
          part_m[slot] = m_val;
          part_l[slot] = l_sum;
        }
        for (int i = 0; i < N_L; ++i) {
          int idx = lane + i * 32;
          if (idx < Dk) { p_out[idx] = acc[i]; }
        }
        """

    static let splitPass2Source = """
        const size_t splits = size_t(num_splits[0]);
        const size_t n = size_t(thread_position_in_grid.z);
        const int lane = int(thread_index_in_simdgroup);
        constexpr int N_L = (Dk + 31) / 32;
        const size_t base = n * splits;

        float m_global = -INFINITY;
        for (size_t p = 0; p < splits; ++p) {
          if (part_l[base + p] > 0.0f) {
            m_global = max(m_global, part_m[base + p]);
          }
        }

        float acc[N_L];
        for (int i = 0; i < N_L; ++i) { acc[i] = 0.0f; }
        float l_total = 0.0f;

        for (size_t p = 0; p < splits; ++p) {
          float lp = part_l[base + p];
          if (lp > 0.0f) {
            float w = exp(part_m[base + p] - m_global);
            l_total = fma(lp, w, l_total);
            auto p_ptr = part_out + (base + p) * size_t(Dk);
            for (int i = 0; i < N_L; ++i) {
              int idx = lane + i * 32;
              if (idx < Dk) { acc[i] = fma(w, p_ptr[idx], acc[i]); }
            }
          }
        }

        auto out_ptr = out + n * size_t(Dk);
        float inv_l = l_total > 0.0f ? (1.0f / l_total) : 0.0f;
        for (int i = 0; i < N_L; ++i) {
          int idx = lane + i * 32;
          if (idx < Dk) { out_ptr[idx] = static_cast<InT>(acc[i] * inv_l); }
        }
        """
}
