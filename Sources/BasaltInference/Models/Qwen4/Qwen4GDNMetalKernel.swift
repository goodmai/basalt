import Foundation
import MLX

package struct Qwen4GDNGeometry: Sendable, Equatable {
    package let numKHeads: Int
    package let numVHeads: Int
    package let headKDim: Int
    package let headVDim: Int
    package let convKernelSize: Int

    package var keyDim: Int { numKHeads * headKDim }
    package var valueDim: Int { numVHeads * headVDim }
    package var convDim: Int { keyDim * 2 + valueDim }
    package var stateLen: Int { max(0, convKernelSize - 1) }

    package init(
        numKHeads: Int,
        numVHeads: Int,
        headKDim: Int,
        headVDim: Int,
        convKernelSize: Int
    ) {
        self.numKHeads = numKHeads
        self.numVHeads = numVHeads
        self.headKDim = headKDim
        self.headVDim = headVDim
        self.convKernelSize = convKernelSize
    }
}

package struct Qwen4GDNDecodeSpec: Sendable, Equatable {
    package let batch: Int
    package let geometry: Qwen4GDNGeometry
    package let dtype: DType
    package let aLogDType: DType
    package let dtBiasDType: DType
    package let epsBits: Int
    package let useSigmoid: Bool
    package let hasPrior: Bool
    package let hasState: Bool
    package let simdgroupsPerHead: Int

    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    package var grid: (Int, Int, Int) {
        (32, simdgroupsPerHead, batch * geometry.numVHeads)
    }

    package var threadGroup: (Int, Int, Int) {
        (32, simdgroupsPerHead, 1)
    }

    package var outputShapes: [[Int]] {
        [
            [batch, 1, geometry.numVHeads, geometry.headVDim],
            [batch, geometry.stateLen, geometry.convDim],
            [batch, geometry.numVHeads, geometry.headVDim, geometry.headKDim],
        ]
    }

    package var outputDTypes: [DType] {
        [dtype, dtype, .float32]
    }

    package static func resolve(
        batch: Int,
        steps: Int,
        geometry: Qwen4GDNGeometry,
        dtypes: Qwen4GDNDecodeDTypes,
        flags: Qwen4GDNDecodeFlags
    ) -> Qwen4GDNDecodeSpec? {
        guard steps == 1,
              batch > 0,
              geometry.numKHeads > 0,
              geometry.numVHeads > 0,
              geometry.numVHeads.isMultiple(of: geometry.numKHeads),
              geometry.headKDim > 0,
              geometry.headKDim <= 512,
              geometry.headKDim.isMultiple(of: 32),
              geometry.headVDim > 0,
              geometry.headVDim <= 512,
              geometry.convKernelSize >= 2,
              batch * geometry.numVHeads <= Int(Int32.max),
              flags.eps.isFinite,
              flags.eps >= 0,
              supportedDTypes.contains(dtypes.activation),
              supportedDTypes.contains(dtypes.aLog),
              supportedDTypes.contains(dtypes.dtBias),
              dtypes.allMatchActivation
        else {
            return nil
        }
        let nsg = geometry.headVDim >= 64 ? 8 : 4
        return Qwen4GDNDecodeSpec(
            batch: batch,
            geometry: geometry,
            dtype: dtypes.activation,
            aLogDType: dtypes.aLog,
            dtBiasDType: dtypes.dtBias,
            epsBits: Int(flags.eps.bitPattern),
            useSigmoid: flags.useSigmoid,
            hasPrior: flags.hasPrior,
            hasState: flags.hasState,
            simdgroupsPerHead: nsg
        )
    }
}

package struct Qwen4GDNDecodeDTypes: Sendable, Equatable {
    package let activation: DType
    package let z: DType
    package let a: DType
    package let b: DType
    package let convWeight: DType
    package let normWeight: DType
    package let aLog: DType
    package let dtBias: DType

    package var allMatchActivation: Bool {
        z == activation && a == activation && b == activation
            && convWeight == activation && normWeight == activation
    }
}

package struct Qwen4GDNDecodeFlags: Sendable, Equatable {
    package let eps: Float
    package let useSigmoid: Bool
    package let hasPrior: Bool
    package let hasState: Bool
}

package struct Qwen4GDNDecodeInputs {
    package let qkv: MLXArray
    package let z: MLXArray
    package let a: MLXArray
    package let b: MLXArray
    package let convWeight: MLXArray
    package let aLog: MLXArray
    package let dtBias: MLXArray
    package let normWeight: MLXArray
    package let priorConv: MLXArray?
    package let recState: MLXArray?
    package let eps: Float
    package let useSigmoid: Bool
}

package struct Qwen4GDNDecodeResult {
    package let gated: MLXArray
    package let nextConvState: MLXArray
    package let nextRecState: MLXArray
}

package enum Qwen4GDNMetalKernel {
    package static func step(
        _ inputs: Qwen4GDNDecodeInputs,
        geometry: Qwen4GDNGeometry
    ) -> Qwen4GDNDecodeResult? {
        guard Device.defaultDevice() == .gpu,
              inputs.qkv.ndim == 3,
              inputs.qkv.dim(1) == 1,
              inputs.qkv.dim(2) == geometry.convDim
        else { return nil }
        let batch = inputs.qkv.dim(0)
        guard shapesValid(inputs, batch: batch, geometry: geometry) else { return nil }
        let dtypes = Qwen4GDNDecodeDTypes(
            activation: inputs.qkv.dtype,
            z: inputs.z.dtype,
            a: inputs.a.dtype,
            b: inputs.b.dtype,
            convWeight: inputs.convWeight.dtype,
            normWeight: inputs.normWeight.dtype,
            aLog: inputs.aLog.dtype,
            dtBias: inputs.dtBias.dtype
        )
        let flags = Qwen4GDNDecodeFlags(
            eps: inputs.eps,
            useSigmoid: inputs.useSigmoid,
            hasPrior: inputs.priorConv != nil,
            hasState: inputs.recState != nil
        )
        guard let spec = Qwen4GDNDecodeSpec.resolve(
            batch: batch,
            steps: 1,
            geometry: geometry,
            dtypes: dtypes,
            flags: flags
        ) else { return nil }
        return dispatch(inputs, spec: spec)
    }

    private static func shapesValid(
        _ inputs: Qwen4GDNDecodeInputs,
        batch: Int,
        geometry: Qwen4GDNGeometry
    ) -> Bool {
        guard inputs.z.shape == [batch, 1, geometry.numVHeads, geometry.headVDim],
              inputs.a.shape == [batch, 1, geometry.numVHeads],
              inputs.b.shape == [batch, 1, geometry.numVHeads],
              inputs.convWeight.shape == [geometry.convDim, geometry.convKernelSize, 1],
              inputs.aLog.shape == [geometry.numVHeads],
              inputs.dtBias.shape == [geometry.numVHeads],
              inputs.normWeight.shape == [geometry.headVDim]
        else { return false }
        if let prior = inputs.priorConv {
            guard prior.shape == [batch, geometry.stateLen, geometry.convDim],
                  prior.dtype == inputs.qkv.dtype
            else { return false }
        }
        if let state = inputs.recState {
            guard state.shape == [batch, geometry.numVHeads, geometry.headVDim, geometry.headKDim],
                  Qwen4GDNDecodeSpec.supportedDTypes.contains(state.dtype)
            else { return false }
        }
        return true
    }

    private static func dispatch(
        _ inputs: Qwen4GDNDecodeInputs,
        spec: Qwen4GDNDecodeSpec
    ) -> Qwen4GDNDecodeResult {
        let g = spec.geometry
        let priorBuf = inputs.priorConv ?? MLXArray.zeros([8], dtype: spec.dtype)
        let stateBuf: MLXArray
        if let rec = inputs.recState {
            stateBuf = rec.dtype == .float32 ? rec : rec.asType(.float32)
        } else {
            stateBuf = MLXArray.zeros([8], dtype: .float32)
        }
        let outputs = qwen4GDNDecodeStepKernel(
            [
                inputs.qkv,
                inputs.z,
                inputs.a,
                inputs.b,
                inputs.convWeight,
                inputs.aLog,
                inputs.dtBias,
                inputs.normWeight,
                priorBuf,
                stateBuf,
            ],
            template: [
                ("T", spec.dtype),
                ("TAL", spec.aLogDType),
                ("TDT", spec.dtBiasDType),
                ("Dk", g.headKDim),
                ("Dv", g.headVDim),
                ("Hk", g.numKHeads),
                ("Hv", g.numVHeads),
                ("KS", g.convKernelSize),
                ("NSG", spec.simdgroupsPerHead),
                ("EPS_BITS", spec.epsBits),
                ("HAS_PRIOR", spec.hasPrior),
                ("HAS_STATE", spec.hasState),
                ("USE_SIGMOID", spec.useSigmoid),
            ],
            grid: spec.grid,
            threadGroup: spec.threadGroup,
            outputShapes: spec.outputShapes,
            outputDTypes: spec.outputDTypes
        )
        return Qwen4GDNDecodeResult(
            gated: outputs[0],
            nextConvState: outputs[1],
            nextRecState: outputs[2]
        )
    }
}

private let qwen4GDNDecodeStepKernel = MLXFast.metalKernel(
    name: "qwen4_gdn_decode_step",
    inputNames: [
        "qkv", "z", "a", "b", "conv_w", "a_log", "dt_bias", "norm_w", "prior_conv", "state_in",
    ],
    outputNames: ["gated_out", "next_conv", "state_out"],
    source: """
        const size_t n = size_t(threadgroup_position_in_grid.z);
        const size_t b_idx = n / size_t(Hv);
        const size_t hv_idx = n % size_t(Hv);
        const size_t hk_idx = hv_idx / size_t(Hv / Hk);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * 32 + lane;
        constexpr int TG = NSG * 32;
        constexpr int n_per_t = Dk / 32;
        constexpr size_t keyDim = size_t(Hk) * size_t(Dk);
        constexpr size_t convDim = keyDim * 2 + size_t(Hv) * size_t(Dv);
        constexpr size_t stateLen = size_t(KS - 1);
        const bool write_qk_state = (hv_idx % size_t(Hv / Hk)) == 0;

        threadgroup float q_shared[Dk];
        threadgroup float k_shared[Dk];
        threadgroup float vy_shared[Dv];
        threadgroup float sg_ss[NSG];

        if (sg == 0) {
            float q_tmp[n_per_t];
            float ss_q = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                const size_t c = hk_idx * size_t(Dk) + size_t(d);
                const size_t wOff = c * size_t(KS);
                const size_t priorBase = b_idx * stateLen * convDim + c;
                const float xCur = float(qkv[b_idx * convDim + c]);
                float acc = 0.0f;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(k) * convDim]) : 0.0f;
                    acc = fma(pv, float(conv_w[wOff + size_t(k)]), acc);
                }
                acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                const float silu_v = (acc >= 0.0f) ? (acc / (1.0f + exp(-acc))) : ((acc < -88.0f) ? 0.0f : (acc / (1.0f + exp(-acc))));
                const float qv = float(static_cast<T>(silu_v));
                q_tmp[i] = qv;
                ss_q = fma(qv, qv, ss_q);
                if (write_qk_state) {
                    for (int t = 0; t < KS - 2; ++t) {
                        const float nv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(t + 1) * convDim]) : 0.0f;
                        next_conv[priorBase + size_t(t) * convDim] = static_cast<T>(nv);
                    }
                    next_conv[priorBase + size_t(KS - 2) * convDim] = static_cast<T>(xCur);
                }
            }
            const float q_factor = rsqrt(simd_sum(ss_q) + 1e-6f) * rsqrt(float(Dk));
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                q_shared[d] = float(static_cast<T>(q_tmp[i] * q_factor));
            }
        } else if (sg == 1) {
            float k_tmp[n_per_t];
            float ss_k = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                const size_t c = keyDim + hk_idx * size_t(Dk) + size_t(d);
                const size_t wOff = c * size_t(KS);
                const size_t priorBase = b_idx * stateLen * convDim + c;
                const float xCur = float(qkv[b_idx * convDim + c]);
                float acc = 0.0f;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(k) * convDim]) : 0.0f;
                    acc = fma(pv, float(conv_w[wOff + size_t(k)]), acc);
                }
                acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                const float silu_v = (acc >= 0.0f) ? (acc / (1.0f + exp(-acc))) : ((acc < -88.0f) ? 0.0f : (acc / (1.0f + exp(-acc))));
                const float kv = float(static_cast<T>(silu_v));
                k_tmp[i] = kv;
                ss_k = fma(kv, kv, ss_k);
                if (write_qk_state) {
                    for (int t = 0; t < KS - 2; ++t) {
                        const float nv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(t + 1) * convDim]) : 0.0f;
                        next_conv[priorBase + size_t(t) * convDim] = static_cast<T>(nv);
                    }
                    next_conv[priorBase + size_t(KS - 2) * convDim] = static_cast<T>(xCur);
                }
            }
            const float k_factor = rsqrt(simd_sum(ss_k) + 1e-6f);
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                k_shared[d] = float(static_cast<T>(k_tmp[i] * k_factor));
            }
        } else {
            const int v_tid = (sg - 2) * 32 + lane;
            const int v_stride = (NSG - 2) * 32;
            for (int dv = v_tid; dv < Dv; dv += v_stride) {
                const size_t c = keyDim * 2 + hv_idx * size_t(Dv) + size_t(dv);
                const size_t wOff = c * size_t(KS);
                const size_t priorBase = b_idx * stateLen * convDim + c;
                const float xCur = float(qkv[b_idx * convDim + c]);
                float acc = 0.0f;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(k) * convDim]) : 0.0f;
                    acc = fma(pv, float(conv_w[wOff + size_t(k)]), acc);
                }
                acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                const float silu_v = (acc >= 0.0f) ? (acc / (1.0f + exp(-acc))) : ((acc < -88.0f) ? 0.0f : (acc / (1.0f + exp(-acc))));
                vy_shared[dv] = float(static_cast<T>(silu_v));
                for (int t = 0; t < KS - 2; ++t) {
                    const float nv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(t + 1) * convDim]) : 0.0f;
                    next_conv[priorBase + size_t(t) * convDim] = static_cast<T>(nv);
                }
                next_conv[priorBase + size_t(KS - 2) * convDim] = static_cast<T>(xCur);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_reg[n_per_t];
        float k_reg[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
            const int s_idx = n_per_t * lane + i;
            q_reg[i] = q_shared[s_idx];
            k_reg[i] = k_shared[s_idx];
        }

        const float b_f = float(b[n]);
        const float beta_val = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-b_f));
        const float a_plus_dt = float(a[n]) + float(dt_bias[hv_idx]);
        const float sp = (a_plus_dt > 0.0f) ? (a_plus_dt + log1p(exp(-a_plus_dt))) : log1p(exp(a_plus_dt));
        const float neg_decay = (sp == 0.0f) ? 0.0f : (-exp(float(a_log[hv_idx])) * sp);
        const float g_val = exp(neg_decay);

        float sg_ss_acc = 0.0f;
        for (int dv = sg; dv < Dv; dv += NSG) {
            const size_t stateBase = (n * size_t(Dv) + size_t(dv)) * size_t(Dk);
            float state[n_per_t];
            if (n_per_t == 4) {
                const float4 sv = HAS_STATE
                    ? reinterpret_cast<const device float4*>(state_in + stateBase)[lane]
                    : float4(0.0f);
                state[0] = sv.x;
                state[1 % n_per_t] = sv.y;
                state[2 % n_per_t] = sv.z;
                state[3 % n_per_t] = sv.w;
            } else {
                for (int i = 0; i < n_per_t; ++i) {
                    const int s_idx = n_per_t * lane + i;
                    state[i] = HAS_STATE ? float(state_in[stateBase + size_t(s_idx)]) : 0.0f;
                }
            }

            float kv_mem = 0.0f;
            {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float kv_comp = 0.0f;
                for (int i = 0; i < n_per_t; ++i) {
                    state[i] = state[i] * g_val;
                    const float product = state[i] * k_reg[i];
                    const float corrected = product - kv_comp;
                    const float next_sum = kv_mem + corrected;
                    kv_comp = isfinite(next_sum) ? ((next_sum - kv_mem) - corrected) : 0.0f;
                    kv_mem = next_sum;
                }
            }
            kv_mem = simd_sum(kv_mem);

            const float delta = (vy_shared[dv] - kv_mem) * beta_val;

            float out_val = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                state[i] = state[i] + k_reg[i] * delta;
                out_val += state[i] * q_reg[i];
            }
            out_val = simd_sum(out_val);

            if (n_per_t == 4) {
                reinterpret_cast<device float4*>(state_out + stateBase)[lane] = float4(
                    state[0], state[1 % n_per_t], state[2 % n_per_t], state[3 % n_per_t]
                );
            } else {
                for (int i = 0; i < n_per_t; ++i) {
                    const int s_idx = n_per_t * lane + i;
                    state_out[stateBase + size_t(s_idx)] = state[i];
                }
            }

            if (lane == 0) {
                const float y_val = float(static_cast<T>(out_val));
                vy_shared[dv] = y_val;
                sg_ss_acc = fma(y_val, y_val, sg_ss_acc);
            }
        }

        if (lane == 0) {
            sg_ss[sg] = sg_ss_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_ss = 0.0f;
        for (int s = 0; s < NSG; ++s) {
            total_ss += sg_ss[s];
        }
        const float eps = as_type<float>(uint(EPS_BITS));
        const float inv_rms = rsqrt(total_ss / float(Dv) + eps);
        const size_t headBase = n * size_t(Dv);

        for (int dv = tid; dv < Dv; dv += TG) {
            const float normed = float(static_cast<T>(vy_shared[dv] * inv_rms)) * float(norm_w[dv]);
            const float gv = float(z[headBase + size_t(dv)]);
            const float sig = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-gv));
            const float act = USE_SIGMOID ? sig : ((gv < -88.0f) ? 0.0f : (gv * sig));
            gated_out[headBase + size_t(dv)] = static_cast<T>(normed * act);
        }
        """,
    header: "#include <metal_math>\n"
)
