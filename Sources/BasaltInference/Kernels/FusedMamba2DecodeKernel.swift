import Foundation
import MLX
import MLXNN

public struct FusedMamba2DecodeConfig: Sendable, Equatable {
    public let numHeads: Int
    public let headDim: Int
    public let numGroups: Int
    public let ssmStateSize: Int
    public let convKernelSize: Int
    public var timeStepMin: Float
    public var timeStepMax: Float
    public var normGroupSize: Int
    public var normEps: Float

    public var intermediateSize: Int { numHeads * headDim }
    public var headsPerGroup: Int { numHeads / max(numGroups, 1) }
    public var convDim: Int { intermediateSize + 2 * numGroups * ssmStateSize }

    public init(numHeads: Int, headDim: Int, numGroups: Int, ssmStateSize: Int, convKernelSize: Int) {
        self.numHeads = numHeads
        self.headDim = headDim
        self.numGroups = numGroups
        self.ssmStateSize = ssmStateSize
        self.convKernelSize = convKernelSize
        self.timeStepMin = 0.0
        self.timeStepMax = .infinity
        self.normGroupSize = numGroups > 0 ? (numHeads * headDim) / numGroups : 0
        self.normEps = 1e-5
    }

    public func withTimingAndNorm(
        timeStepMin: Float = 0.0,
        timeStepMax: Float = .infinity,
        normGroupSize: Int? = nil,
        normEps: Float = 1e-5
    ) -> FusedMamba2DecodeConfig {
        var copy = self
        copy.timeStepMin = timeStepMin
        copy.timeStepMax = timeStepMax
        if let normGroupSize { copy.normGroupSize = normGroupSize }
        copy.normEps = normEps
        return copy
    }
}

public struct FusedMamba2ConvInputs {
    public let input: MLXArray
    public let state: MLXArray?
    public let weight: MLXArray
    public let bias: MLXArray?

    public init(input: MLXArray, state: MLXArray?, weight: MLXArray, bias: MLXArray? = nil) {
        self.input = input
        self.state = state
        self.weight = weight
        self.bias = bias
    }
}

public struct FusedMamba2SSMInputs {
    public let dt: MLXArray
    public let dtBias: MLXArray
    public let aLog: MLXArray
    public let dSkip: MLXArray
    public let state: MLXArray?

    public init(dt: MLXArray, dtBias: MLXArray, aLog: MLXArray, dSkip: MLXArray, state: MLXArray? = nil) {
        self.dt = dt
        self.dtBias = dtBias
        self.aLog = aLog
        self.dSkip = dSkip
        self.state = state
    }
}

public struct FusedMamba2NormInputs {
    public let gate: MLXArray?
    public let weight: MLXArray?

    public init(gate: MLXArray? = nil, weight: MLXArray? = nil) {
        self.gate = gate
        self.weight = weight
    }
}

public struct FusedMamba2DecodeOutput {
    public let output: MLXArray
    public let nextConvState: MLXArray
    public let nextSSMState: MLXArray
    public let usedMetal: Bool

    public init(output: MLXArray, nextConvState: MLXArray, nextSSMState: MLXArray, usedMetal: Bool) {
        self.output = output
        self.nextConvState = nextConvState
        self.nextSSMState = nextSSMState
        self.usedMetal = usedMetal
    }
}

public enum FusedMamba2DecodeKernel {
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let maxStateCap = 1024
    public static let maxGroupCap = 4096

    private static let fusedStepKernel = MLXFast.metalKernel(
        name: "basalt_fused_mamba2_decode_step",
        inputNames: [
            "conv_in", "conv_state_in", "conv_weight", "conv_bias",
            "gate", "dt", "dt_bias", "a_log", "d_skip",
            "ssm_state_in", "norm_weight", "params", "dims",
        ],
        outputNames: ["y_out", "conv_state_out", "ssm_state_out"],
        source: FusedMamba2DecodeMSL.source,
        header: FusedMamba2DecodeMSL.header,
        ensureRowContiguous: true
    )

    public static func step(
        config: FusedMamba2DecodeConfig,
        conv: FusedMamba2ConvInputs,
        ssm: FusedMamba2SSMInputs,
        norm: FusedMamba2NormInputs? = nil,
        useMetal: Bool = true
    ) -> FusedMamba2DecodeOutput {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              let launch = makeLaunchSpec(config: config, conv: conv, ssm: ssm, norm: norm)
        else {
            return referenceStep(config: config, conv: conv, ssm: ssm, norm: norm)
        }
        return dispatchMetal(config: config, conv: conv, ssm: ssm, norm: norm, launch: launch)
    }

    public static func referenceStep(
        config: FusedMamba2DecodeConfig,
        conv: FusedMamba2ConvInputs,
        ssm: FusedMamba2SSMInputs,
        norm: FusedMamba2NormInputs? = nil
    ) -> FusedMamba2DecodeOutput {
        let batch = conv.input.dim(0)
        let seqLen = conv.input.dim(1)
        let dtype = conv.input.dtype
        let stateDType = ssm.state?.dtype ?? .float32
        let (convOut, nextConvState) = referenceConv(config: config, conv: conv)
        if seqLen == 0 {
            let emptyY = MLXArray.zeros([batch, 0, config.intermediateSize], dtype: dtype)
            let initSSM = ssm.state ?? MLXArray.zeros(
                [batch, config.numHeads, config.headDim, config.ssmStateSize], dtype: stateDType
            )
            return FusedMamba2DecodeOutput(
                output: emptyY, nextConvState: nextConvState, nextSSMState: initSSM, usedMetal: false
            )
        }
        let (yRaw, nextSSM) = referenceSSM(config: config, convOut: convOut, ssm: ssm)
        let yFinal = referenceGatedNorm(
            yRaw.asType(.float32), config: config, norm: norm, outputDType: dtype
        )
        return FusedMamba2DecodeOutput(
            output: yFinal,
            nextConvState: nextConvState,
            nextSSMState: nextSSM.asType(stateDType),
            usedMetal: false
        )
    }
}

extension FusedMamba2DecodeKernel {
    struct LaunchSpec {
        let batch: Int
        let dsCap: Int
        let groupCap: Int
        let numSimdGroups: Int
        let fusedNorm: Bool
        let splitNorm: Bool
        let stateDType: DType
    }

    static func makeLaunchSpec(
        config: FusedMamba2DecodeConfig,
        conv: FusedMamba2ConvInputs,
        ssm: FusedMamba2SSMInputs,
        norm: FusedMamba2NormInputs?
    ) -> LaunchSpec? {
        guard configValid(config),
              conv.input.ndim == 3, conv.input.dim(1) == 1, conv.input.dim(0) > 0,
              conv.input.dim(2) == config.convDim,
              convInputsValid(config: config, conv: conv),
              ssmInputsValid(config: config, batch: conv.input.dim(0), ssm: ssm),
              normInputsValid(config: config, batch: conv.input.dim(0), norm: norm)
        else { return nil }
        let groupRows = config.headsPerGroup * config.headDim
        let hasNormWeight = norm?.weight != nil
        let fusedNorm = hasNormWeight && config.normGroupSize == groupRows
        let splitNorm = hasNormWeight && !fusedNorm
        guard config.ssmStateSize <= maxStateCap, groupRows <= maxGroupCap else { return nil }
        if splitNorm && (config.normGroupSize <= 0 || !config.intermediateSize.isMultiple(of: config.normGroupSize)) {
            return nil
        }
        return LaunchSpec(
            batch: conv.input.dim(0),
            dsCap: bucketSize(config.ssmStateSize, floors: [32, 64, 128, 256, 512, 1024]),
            groupCap: bucketSize(groupRows, floors: [64, 128, 256, 512, 1024, 2048, 4096]),
            numSimdGroups: groupRows <= 128 ? 4 : 8,
            fusedNorm: fusedNorm,
            splitNorm: splitNorm,
            stateDType: ssm.state?.dtype ?? .float32
        )
    }

    private static func configValid(_ config: FusedMamba2DecodeConfig) -> Bool {
        let dimsOK = config.numHeads > 0 && config.headDim > 0 && config.numGroups > 0
            && config.numHeads.isMultiple(of: config.numGroups) && config.ssmStateSize > 0
            && config.convKernelSize >= 1
        let timingOK = config.timeStepMin.isFinite && !config.timeStepMax.isNaN
            && config.timeStepMin <= config.timeStepMax && config.normEps.isFinite && config.normEps >= 0
        return dimsOK && timingOK
    }

    private static func convInputsValid(config: FusedMamba2DecodeConfig, conv: FusedMamba2ConvInputs) -> Bool {
        let dtype = conv.input.dtype
        guard supportedDTypes.contains(dtype), supportedDTypes.contains(conv.weight.dtype),
              conv.weight.shape == [config.convDim, config.convKernelSize, 1]
        else { return false }
        if let bias = conv.bias, !(supportedDTypes.contains(bias.dtype) && bias.shape == [config.convDim]) {
            return false
        }
        if let state = conv.state {
            let expected = [conv.input.dim(0), max(config.convKernelSize - 1, 0), config.convDim]
            guard state.dtype == dtype, state.shape == expected else { return false }
        }
        return true
    }

    private static func ssmInputsValid(
        config: FusedMamba2DecodeConfig, batch: Int, ssm: FusedMamba2SSMInputs
    ) -> Bool {
        guard supportedDTypes.contains(ssm.dt.dtype), supportedDTypes.contains(ssm.dtBias.dtype),
              supportedDTypes.contains(ssm.aLog.dtype), supportedDTypes.contains(ssm.dSkip.dtype),
              ssm.dt.shape == [batch, 1, config.numHeads], ssm.dtBias.shape == [config.numHeads],
              ssm.aLog.shape == [config.numHeads], ssm.dSkip.shape == [config.numHeads]
        else { return false }
        if let state = ssm.state {
            let expected = [batch, config.numHeads, config.headDim, config.ssmStateSize]
            guard supportedDTypes.contains(state.dtype), state.shape == expected else { return false }
        }
        return true
    }

    private static func normInputsValid(
        config: FusedMamba2DecodeConfig, batch: Int, norm: FusedMamba2NormInputs?
    ) -> Bool {
        guard let norm else { return true }
        if let gate = norm.gate,
           !(supportedDTypes.contains(gate.dtype) && gate.shape == [batch, 1, config.intermediateSize]) {
            return false
        }
        if let weight = norm.weight,
           !(supportedDTypes.contains(weight.dtype) && weight.shape == [config.intermediateSize]) {
            return false
        }
        return true
    }

    private static func bucketSize(_ value: Int, floors: [Int]) -> Int {
        for floor in floors where value <= floor { return floor }
        return floors.last ?? value
    }
}

extension FusedMamba2DecodeKernel {
    private static func dispatchMetal(
        config: FusedMamba2DecodeConfig,
        conv: FusedMamba2ConvInputs,
        ssm: FusedMamba2SSMInputs,
        norm: FusedMamba2NormInputs?,
        launch: LaunchSpec
    ) -> FusedMamba2DecodeOutput {
        let dtype = conv.input.dtype
        let dummy = MLXArray.zeros([8], dtype: dtype)
        let stateLen = config.convKernelSize - 1
        let convStateIn = stateLen > 0
            ? (conv.state ?? MLXArray.zeros([launch.batch, stateLen, config.convDim], dtype: dtype))
            : dummy
        let ssmStateIn = ssm.state ?? MLXArray.zeros(
            [launch.batch, config.numHeads, config.headDim, config.ssmStateSize], dtype: launch.stateDType
        )
        let maxDtFinite = config.timeStepMax.isFinite
        let params = MLXArray([
            config.timeStepMin, maxDtFinite ? config.timeStepMax : Float(0),
            config.normEps, 0, 0, 0, 0, 0,
        ])
        let dims = MLXArray([
            Int32(launch.batch), Int32(config.numHeads), Int32(config.headDim), Int32(config.numGroups),
            Int32(config.headsPerGroup), Int32(config.ssmStateSize), Int32(config.convKernelSize),
            Int32(conv.bias != nil ? 1 : 0), Int32(norm?.gate != nil ? 1 : 0),
            Int32(launch.fusedNorm ? 1 : 0), Int32(maxDtFinite ? 1 : 0), 0, 0, 0, 0, 0,
        ])
        let threads = launch.numSimdGroups * 32
        let convOutShape = stateLen > 0 ? [launch.batch, stateLen, config.convDim] : [1, 1, 8]
        let outputs = fusedStepKernel(
            [
                conv.input, convStateIn, conv.weight, conv.bias ?? dummy,
                norm?.gate ?? dummy, ssm.dt, ssm.dtBias, ssm.aLog, ssm.dSkip,
                ssmStateIn, norm?.weight ?? dummy, params, dims,
            ],
            template: [
                ("T", dtype), ("S", launch.stateDType),
                ("DS_CAP", launch.dsCap), ("GRP_CAP", launch.groupCap),
                ("NSG", launch.numSimdGroups),
            ],
            grid: (threads, config.numGroups, launch.batch),
            threadGroup: (threads, 1, 1),
            outputShapes: [
                [launch.batch, 1, config.intermediateSize],
                convOutShape,
                [launch.batch, config.numHeads, config.headDim, config.ssmStateSize],
            ],
            outputDTypes: [dtype, dtype, launch.stateDType]
        )
        let nextConv = stateLen > 0
            ? outputs[1]
            : MLXArray.zeros([launch.batch, 0, config.convDim], dtype: dtype)
        let yOut = launch.splitNorm
            ? applyGroupRMSNorm(outputs[0].asType(.float32), config: config, weight: norm?.weight, outputDType: dtype)
            : outputs[0]
        return FusedMamba2DecodeOutput(
            output: yOut, nextConvState: nextConv, nextSSMState: outputs[2], usedMetal: true
        )
    }
}

extension FusedMamba2DecodeKernel {
    private static func referenceConv(
        config: FusedMamba2DecodeConfig, conv: FusedMamba2ConvInputs
    ) -> (MLXArray, MLXArray) {
        let batch = conv.input.dim(0)
        let keep = max(config.convKernelSize - 1, 0)
        let convState = conv.state ?? MLXArray.zeros([batch, keep, config.convDim], dtype: conv.input.dtype)
        let padded = keep > 0 ? concatenated([convState, conv.input], axis: 1) : conv.input
        let end = padded.dim(1)
        let nextConv = keep > 0
            ? contiguous(padded[0..., max(0, end - keep) ..< end, 0...])
            : MLXArray.zeros([batch, 0, config.convDim], dtype: conv.input.dtype)
        let raw = conv1d(
            padded.asType(.float32), conv.weight.asType(.float32),
            stride: 1, padding: 0, dilation: 1, groups: config.convDim
        )
        let biased = conv.bias.map { raw + $0.asType(.float32) } ?? raw
        return (silu(biased), nextConv)
    }

    private static func referenceSSM(
        config: FusedMamba2DecodeConfig, convOut: MLXArray, ssm: FusedMamba2SSMInputs
    ) -> (MLXArray, MLXArray) {
        let batch = convOut.dim(0)
        let seqLen = convOut.dim(1)
        let splits = split(
            convOut,
            indices: [config.intermediateSize, config.intermediateSize + config.numGroups * config.ssmStateSize],
            axis: -1
        )
        let xAll = splits[0].reshaped([batch, seqLen, config.numHeads, config.headDim])
        let bAll = splits[1].reshaped([batch, seqLen, config.numGroups, config.ssmStateSize])
        let cAll = splits[2].reshaped([batch, seqLen, config.numGroups, config.ssmStateSize])
        let dtClipped = clip(
            softplus(ssm.dt.asType(.float32) + ssm.dtBias.asType(.float32)),
            min: config.timeStepMin, max: config.timeStepMax
        )
        let aNeg = -exp(ssm.aLog.asType(.float32))
        let dSkip = ssm.dSkip.asType(.float32).reshaped([1, config.numHeads, 1])
        var state = ssm.state?.asType(.float32) ?? MLXArray.zeros(
            [batch, config.numHeads, config.headDim, config.ssmStateSize], dtype: .float32
        )
        var stepOutputs: [MLXArray] = []
        stepOutputs.reserveCapacity(seqLen)
        for stepIndex in 0 ..< seqLen {
            let xStep = xAll[0..., stepIndex]
            let bStep = repeated(bAll[0..., stepIndex], count: config.headsPerGroup, axis: 1)
            let cStep = repeated(cAll[0..., stepIndex], count: config.headsPerGroup, axis: 1)
            let dtStep = dtClipped[0..., stepIndex]
            let dA = exp(aNeg.reshaped([1, config.numHeads]) * dtStep).reshaped([batch, config.numHeads, 1, 1])
            let dB = expandedDimensions(dtStep, axis: -1) * bStep
            state = dA * state + expandedDimensions(xStep, axis: -1) * expandedDimensions(dB, axis: -2)
            let yStep = (state * expandedDimensions(cStep, axis: -2)).sum(axis: -1) + xStep * dSkip
            stepOutputs.append(yStep.reshaped([batch, 1, config.intermediateSize]))
        }
        return (concatenated(stepOutputs, axis: 1), state)
    }

    private static func referenceGatedNorm(
        _ y: MLXArray, config: FusedMamba2DecodeConfig, norm: FusedMamba2NormInputs?, outputDType: DType
    ) -> MLXArray {
        let states = norm?.gate.map { y * silu($0.asType(.float32)) } ?? y
        guard let weight = norm?.weight else { return states.asType(outputDType) }
        return applyGroupRMSNorm(states, config: config, weight: weight, outputDType: outputDType)
    }

    private static func applyGroupRMSNorm(
        _ states: MLXArray, config: FusedMamba2DecodeConfig, weight: MLXArray?, outputDType: DType
    ) -> MLXArray {
        let origShape = states.shape
        let groupSize = config.normGroupSize
        let groupedShape = Array(origShape.dropLast()) + [-1, groupSize]
        let identity = MLXArray.ones([groupSize], dtype: .float32)
        let normed = MLXFast.rmsNorm(states.reshaped(groupedShape), weight: identity, eps: config.normEps)
            .reshaped(origShape)
        return (weight.map { normed * $0.asType(.float32) } ?? normed).asType(outputDType)
    }
}

enum FusedMamba2DecodeMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline float m2_load_f(P ptr, ulong idx) { return float(ptr[idx]); }

        template <typename P>
        inline int m2_load_i(P ptr, ulong idx) { return int(ptr[idx]); }

        inline float m2_safe_exp(float v) {
            if (v < -88.0f) { return 0.0f; }
            if (v > 88.0f) { return metal::precise::exp(88.0f); }
            return metal::precise::exp(v);
        }

        inline float m2_softplus(float v) {
            if (v > 20.0f) { return v; }
            if (v < -88.0f) { return 0.0f; }
            const float e = metal::precise::exp(v);
            if (e < 1e-4f) { return fma(-0.5f * e, e, e); }
            return metal::precise::log(1.0f + e);
        }

        inline float m2_silu(float v) {
            if (v >= 0.0f) {
                const float e = (v > 88.0f) ? 0.0f : metal::precise::exp(-v);
                return v / (1.0f + e);
            }
            if (v < -88.0f) { return 0.0f; }
            const float e = metal::precise::exp(v);
            return (v * e) / (1.0f + e);
        }

        template <typename OutT, typename CIn, typename CSIn, typename CW, typename CB, typename CSOut>
        inline float m2_conv_step_silu(
            ulong b_idx, ulong ch, CIn c_in, CSIn cs_in, CW c_weight, CB c_bias,
            CSOut cs_out, ulong conv_dim, int k_size, int has_bias
        ) {
            float acc = (has_bias != 0) ? float(c_bias[ch]) : 0.0f;
            const ulong w_base = ch * ulong(k_size);
            const int state_len = k_size - 1;
            const ulong s_base = b_idx * ulong(max(state_len, 1)) * conv_dim + ch;
            for (int k_idx = 0; k_idx < state_len; ++k_idx) {
                const float s_val = float(cs_in[s_base + ulong(k_idx) * conv_dim]);
                acc = fma(s_val, float(c_weight[w_base + ulong(k_idx)]), acc);
                if (k_idx + 1 < state_len) {
                    const float next_val = float(cs_in[s_base + ulong(k_idx + 1) * conv_dim]);
                    cs_out[s_base + ulong(k_idx) * conv_dim] = static_cast<OutT>(next_val);
                }
            }
            const float in_val = float(c_in[b_idx * conv_dim + ch]);
            acc = fma(in_val, float(c_weight[w_base + ulong(state_len)]), acc);
            if (state_len > 0) {
                cs_out[s_base + ulong(state_len - 1) * conv_dim] = static_cast<OutT>(in_val);
            }
            return m2_silu(acc);
        }
        """

    static let source = """
        constexpr uint TG = uint(NSG) * 32u;
        const ulong b_idx = ulong(threadgroup_position_in_grid.z);
        const ulong g_idx = ulong(threadgroup_position_in_grid.y);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint tid = uint(thread_position_in_threadgroup.x);

        const uint H = uint(m2_load_i(dims, 1ul));
        const uint Dh = uint(m2_load_i(dims, 2ul));
        const uint G = uint(m2_load_i(dims, 3ul));
        const uint HPG = uint(m2_load_i(dims, 4ul));
        const uint Ds = uint(m2_load_i(dims, 5ul));
        const int k_size = m2_load_i(dims, 6ul);
        const int has_bias = m2_load_i(dims, 7ul);
        const int has_gate = m2_load_i(dims, 8ul);
        const int has_norm = m2_load_i(dims, 9ul);
        const int has_max_dt = m2_load_i(dims, 10ul);
        const float dt_min = m2_load_f(params, 0ul);
        const float dt_max = m2_load_f(params, 1ul);
        const float eps = m2_load_f(params, 2ul);

        const uint total_rows = HPG * Dh;
        const ulong inter_size = ulong(H) * ulong(Dh);
        const ulong conv_dim = inter_size + 2ul * ulong(G) * ulong(Ds);
        const ulong group_x_base = g_idx * ulong(total_rows);
        const ulong group_b_base = inter_size + g_idx * ulong(Ds);
        const ulong group_c_base = group_b_base + ulong(G) * ulong(Ds);

        threadgroup float shared_b[DS_CAP];
        threadgroup float shared_c[DS_CAP];
        threadgroup float shared_y[GRP_CAP];
        threadgroup float shared_sg[NSG];

        for (uint r = tid; r < total_rows; r += TG) {
            shared_y[r] = m2_conv_step_silu<T>(
                b_idx, group_x_base + ulong(r), conv_in, conv_state_in, conv_weight, conv_bias,
                conv_state_out, conv_dim, k_size, has_bias
            );
        }
        for (uint s_idx = tid; s_idx < Ds; s_idx += TG) {
            shared_b[s_idx] = m2_conv_step_silu<T>(
                b_idx, group_b_base + ulong(s_idx), conv_in, conv_state_in, conv_weight, conv_bias,
                conv_state_out, conv_dim, k_size, has_bias
            );
            shared_c[s_idx] = m2_conv_step_silu<T>(
                b_idx, group_c_base + ulong(s_idx), conv_in, conv_state_in, conv_weight, conv_bias,
                conv_state_out, conv_dim, k_size, has_bias
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < total_rows; r += uint(NSG)) {
            const uint lh = r / Dh;
            const uint d_idx = r - lh * Dh;
            const ulong h_idx = g_idx * ulong(HPG) + ulong(lh);
            const float x_local = (lane == 0u) ? shared_y[r] : 0.0f;
            const float x_val = simd_broadcast_first(x_local);
            const float dt_raw = m2_load_f(dt, b_idx * ulong(H) + h_idx);
            const float dt_b = m2_load_f(dt_bias, h_idx);
            float dt_val = metal::max(m2_softplus(dt_raw + dt_b), dt_min);
            if (has_max_dt != 0) { dt_val = metal::min(dt_val, dt_max); }
            const float a_val = -m2_safe_exp(m2_load_f(a_log, h_idx));
            const float dA = m2_safe_exp(a_val * dt_val);
            const float x_dt = x_val * dt_val;
            const ulong row_base = ((b_idx * ulong(H) + h_idx) * ulong(Dh) + ulong(d_idx)) * ulong(Ds);
            float acc = 0.0f;
            for (uint s_idx = lane; s_idx < Ds; s_idx += 32u) {
                const ulong state_idx = row_base + ulong(s_idx);
                const float next_h = fma(dA, m2_load_f(ssm_state_in, state_idx), x_dt * shared_b[s_idx]);
                ssm_state_out[state_idx] = static_cast<S>(next_h);
                acc = fma(next_h, shared_c[s_idx], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                float y_val = fma(x_val, m2_load_f(d_skip, h_idx), acc);
                if (has_gate != 0) {
                    const ulong y_idx = b_idx * inter_size + group_x_base + ulong(r);
                    y_val *= m2_silu(m2_load_f(gate, y_idx));
                }
                shared_y[r] = y_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_norm != 0) {
            float local_sq = 0.0f;
            for (uint r = tid; r < total_rows; r += TG) {
                const float v = shared_y[r];
                local_sq = fma(v, v, local_sq);
            }
            const float sg_sq = simd_sum(local_sq);
            if (lane == 0u) { shared_sg[sg] = sg_sq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total_sq = 0.0f;
                for (uint i = 0u; i < uint(NSG); ++i) { total_sq += shared_sg[i]; }
                const float denom = total_sq / float(max(total_rows, 1u)) + eps;
                shared_sg[0] = (denom > 0.0f) ? metal::precise::rsqrt(denom) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = shared_sg[0];
            for (uint r = tid; r < total_rows; r += TG) {
                const ulong ch = group_x_base + ulong(r);
                y_out[b_idx * inter_size + ch] = static_cast<T>(shared_y[r] * inv_rms * m2_load_f(norm_weight, ch));
            }
        } else {
            for (uint r = tid; r < total_rows; r += TG) {
                const ulong ch = group_x_base + ulong(r);
                y_out[b_idx * inter_size + ch] = static_cast<T>(shared_y[r]);
            }
        }
        """
}
