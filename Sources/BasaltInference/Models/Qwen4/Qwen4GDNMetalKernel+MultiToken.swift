import Foundation
import MLX
import MLXLMCommon

package enum Qwen4GDNCommitMode: Sendable, Equatable {
    case verifyOnly
    case commitAll
    case commitPrefix(Int)

    package var rawCommitCode: UInt32 {
        switch self {
        case .verifyOnly: 0
        case .commitAll: 1
        case .commitPrefix(let k): UInt32(0x100 | (k & 0xFF))
        }
    }

    package func resolvedCommitAt(steps: Int) -> Int? {
        switch self {
        case .verifyOnly: 0
        case .commitAll: steps
        case .commitPrefix(let k):
            (k >= 1 && k <= steps) ? k : nil
        }
    }
}

package struct Qwen4GDNMultiStepSpec: Sendable, Equatable {
    package static let maxSteps = 16

    package let batch: Int
    package let steps: Int
    package let commitAt: Int
    package let geometry: Qwen4GDNGeometry
    package let dtype: DType
    package let aLogDType: DType
    package let dtBiasDType: DType
    package let epsBits: Int
    package let useSigmoid: Bool
    package let hasPrior: Bool
    package let hasState: Bool
    package let simdgroupsPerHead: Int

    package var grid: (Int, Int, Int) {
        (32, simdgroupsPerHead, batch * geometry.numVHeads)
    }

    package var threadGroup: (Int, Int, Int) {
        (32, simdgroupsPerHead, 1)
    }

    package var outputShapes: [[Int]] {
        [
            [batch, steps, geometry.numVHeads, geometry.headVDim],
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
        commitMode: Qwen4GDNCommitMode,
        geometry: Qwen4GDNGeometry,
        dtypes: Qwen4GDNDecodeDTypes,
        flags: Qwen4GDNDecodeFlags
    ) -> Qwen4GDNMultiStepSpec? {
        guard steps >= 1, steps <= maxSteps,
              let commitAt = commitMode.resolvedCommitAt(steps: steps),
              batch > 0,
              geometry.numKHeads > 0, geometry.numVHeads > 0,
              geometry.numVHeads.isMultiple(of: geometry.numKHeads),
              geometry.headKDim >= 32, geometry.headKDim <= 128, geometry.headKDim.isMultiple(of: 32),
              geometry.headVDim > 0, geometry.headVDim <= 128,
              geometry.convKernelSize >= 2, geometry.convKernelSize <= 8,
              batch * geometry.numVHeads <= Int(Int32.max),
              flags.eps.isFinite, flags.eps >= 0,
              Qwen4GDNDecodeSpec.supportedDTypes.contains(dtypes.activation),
              Qwen4GDNDecodeSpec.supportedDTypes.contains(dtypes.aLog),
              Qwen4GDNDecodeSpec.supportedDTypes.contains(dtypes.dtBias),
              dtypes.allMatchActivation
        else { return nil }
        let nsg = geometry.headVDim >= 64 ? 8 : 4
        return Qwen4GDNMultiStepSpec(
            batch: batch,
            steps: steps,
            commitAt: commitAt,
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

extension Qwen4GDNMetalKernel {
    package static func multiStep(
        _ inputs: Qwen4GDNDecodeInputs,
        geometry: Qwen4GDNGeometry,
        commitMode: Qwen4GDNCommitMode = .commitAll
    ) -> Qwen4GDNDecodeResult? {
        guard Device.defaultDevice() == .gpu, inputs.qkv.ndim == 3 else { return nil }
        let batch = inputs.qkv.dim(0)
        let steps = inputs.qkv.dim(1)
        guard multiStepShapesValid(inputs, batch: batch, steps: steps, geometry: geometry) else { return nil }
        let dtypes = Qwen4GDNDecodeDTypes(
            activation: inputs.qkv.dtype, z: inputs.z.dtype, a: inputs.a.dtype, b: inputs.b.dtype,
            convWeight: inputs.convWeight.dtype, normWeight: inputs.normWeight.dtype,
            aLog: inputs.aLog.dtype, dtBias: inputs.dtBias.dtype
        )
        let flags = Qwen4GDNDecodeFlags(
            eps: inputs.eps, useSigmoid: inputs.useSigmoid,
            hasPrior: inputs.priorConv != nil, hasState: inputs.recState != nil
        )
        guard let spec = Qwen4GDNMultiStepSpec.resolve(
            batch: batch, steps: steps, commitMode: commitMode,
            geometry: geometry, dtypes: dtypes, flags: flags
        ) else { return nil }
        return dispatchMultiStep(inputs, spec: spec)
    }

    package static func batchedStep(
        _ inputs: Qwen4GDNDecodeInputs,
        geometry: Qwen4GDNGeometry,
        convPool: MLXArray,
        recPool: MLXArray,
        slotTable: MLXArray
    ) -> Qwen4GDNDecodeResult? {
        guard Device.defaultDevice() == .gpu,
              inputs.qkv.ndim == 3,
              inputs.qkv.dim(1) == 1,
              inputs.qkv.dim(2) == geometry.convDim
        else { return nil }
        let batch = inputs.qkv.dim(0)
        guard batchedShapesValid(
            inputs, batch: batch, geometry: geometry,
            convPool: convPool, recPool: recPool, slotTable: slotTable
        ) else { return nil }
        let dtypes = Qwen4GDNDecodeDTypes(
            activation: inputs.qkv.dtype, z: inputs.z.dtype, a: inputs.a.dtype, b: inputs.b.dtype,
            convWeight: inputs.convWeight.dtype, normWeight: inputs.normWeight.dtype,
            aLog: inputs.aLog.dtype, dtBias: inputs.dtBias.dtype
        )
        let flags = Qwen4GDNDecodeFlags(
            eps: inputs.eps, useSigmoid: inputs.useSigmoid, hasPrior: true, hasState: true
        )
        guard let spec = Qwen4GDNDecodeSpec.resolve(
            batch: batch, steps: 1, geometry: geometry, dtypes: dtypes, flags: flags
        ) else { return nil }
        return dispatchBatchedStep(
            inputs, spec: spec, convPool: convPool, recPool: recPool, slotTable: slotTable
        )
    }

    private static func multiStepShapesValid(
        _ inputs: Qwen4GDNDecodeInputs,
        batch: Int,
        steps: Int,
        geometry: Qwen4GDNGeometry
    ) -> Bool {
        guard inputs.qkv.dim(2) == geometry.convDim,
              inputs.z.shape == [batch, steps, geometry.numVHeads, geometry.headVDim],
              inputs.a.shape == [batch, steps, geometry.numVHeads],
              inputs.b.shape == [batch, steps, geometry.numVHeads],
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

    private static func batchedShapesValid(
        _ inputs: Qwen4GDNDecodeInputs,
        batch: Int,
        geometry: Qwen4GDNGeometry,
        convPool: MLXArray,
        recPool: MLXArray,
        slotTable: MLXArray
    ) -> Bool {
        guard inputs.z.shape == [batch, 1, geometry.numVHeads, geometry.headVDim],
              inputs.a.shape == [batch, 1, geometry.numVHeads],
              inputs.b.shape == [batch, 1, geometry.numVHeads],
              inputs.convWeight.shape == [geometry.convDim, geometry.convKernelSize, 1],
              inputs.aLog.shape == [geometry.numVHeads],
              inputs.dtBias.shape == [geometry.numVHeads],
              inputs.normWeight.shape == [geometry.headVDim],
              convPool.ndim == 3, convPool.dim(1) == geometry.stateLen,
              convPool.dim(2) == geometry.convDim, convPool.dtype == inputs.qkv.dtype,
              recPool.ndim == 4, recPool.dim(1) == geometry.numVHeads,
              recPool.dim(2) == geometry.headVDim, recPool.dim(3) == geometry.headKDim,
              convPool.dim(0) == recPool.dim(0) * 2,
              slotTable.size >= batch * 2
        else { return false }
        return true
    }
}

extension Qwen4GDNMetalKernel {
    private static func dispatchMultiStep(
        _ inputs: Qwen4GDNDecodeInputs,
        spec: Qwen4GDNMultiStepSpec
    ) -> Qwen4GDNDecodeResult {
        let g = spec.geometry
        let priorBuf = inputs.priorConv ?? MLXArray.zeros([8], dtype: spec.dtype)
        let stateBuf = inputs.recState.map { $0.dtype == .float32 ? contiguous($0) : contiguous($0.asType(.float32)) }
            ?? MLXArray.zeros([8], dtype: .float32)
        let outputs = qwen4GDNMultiStepKernel(
            [
                contiguous(inputs.qkv), contiguous(inputs.z), contiguous(inputs.a), contiguous(inputs.b),
                contiguous(inputs.convWeight), contiguous(inputs.aLog), contiguous(inputs.dtBias),
                contiguous(inputs.normWeight), priorBuf, stateBuf,
            ],
            template: [
                ("T", spec.dtype), ("TAL", spec.aLogDType), ("TDT", spec.dtBiasDType),
                ("Dk", g.headKDim), ("Dv", g.headVDim), ("Hk", g.numKHeads), ("Hv", g.numVHeads),
                ("KS", g.convKernelSize), ("NSG", spec.simdgroupsPerHead),
                ("NTOK", spec.steps), ("COMMIT_AT", spec.commitAt),
                ("EPS_BITS", spec.epsBits), ("HAS_PRIOR", spec.hasPrior),
                ("HAS_STATE", spec.hasState), ("USE_SIGMOID", spec.useSigmoid),
            ],
            grid: spec.grid,
            threadGroup: spec.threadGroup,
            outputShapes: spec.outputShapes,
            outputDTypes: spec.outputDTypes
        )
        return Qwen4GDNDecodeResult(
            gated: outputs[0], nextConvState: outputs[1], nextRecState: outputs[2]
        )
    }

    private static func dispatchBatchedStep(
        _ inputs: Qwen4GDNDecodeInputs,
        spec: Qwen4GDNDecodeSpec,
        convPool: MLXArray,
        recPool: MLXArray,
        slotTable: MLXArray
    ) -> Qwen4GDNDecodeResult {
        let g = spec.geometry
        let flatSlots = contiguous(slotTable.asType(.uint32)).reshaped(-1)
        let paddedSlots = flatSlots.size < 8
            ? concatenated([flatSlots, MLXArray.zeros([8 - flatSlots.size], type: UInt32.self)], axis: 0)
            : flatSlots
        let recFloat = recPool.dtype == .float32 ? contiguous(recPool) : contiguous(recPool.asType(.float32))
        let outputs = qwen4GDNBatchedStepKernel(
            [
                contiguous(inputs.qkv), contiguous(inputs.z), contiguous(inputs.a), contiguous(inputs.b),
                contiguous(inputs.convWeight), contiguous(inputs.aLog), contiguous(inputs.dtBias),
                contiguous(inputs.normWeight), contiguous(convPool), recFloat, paddedSlots,
            ],
            template: [
                ("T", spec.dtype), ("TAL", spec.aLogDType), ("TDT", spec.dtBiasDType),
                ("Dk", g.headKDim), ("Dv", g.headVDim), ("Hk", g.numKHeads), ("Hv", g.numVHeads),
                ("KS", g.convKernelSize), ("NSG", spec.simdgroupsPerHead),
                ("EPS_BITS", spec.epsBits), ("USE_SIGMOID", spec.useSigmoid),
            ],
            grid: spec.grid,
            threadGroup: spec.threadGroup,
            outputShapes: spec.outputShapes,
            outputDTypes: spec.outputDTypes
        )
        return Qwen4GDNDecodeResult(
            gated: outputs[0], nextConvState: outputs[1], nextRecState: outputs[2]
        )
    }
}

private let qwen4GDNMultiStepKernel = MLXFast.metalKernel(
    name: "qwen4_gdn_multi_step",
    inputNames: [
        "qkv", "z", "a", "b", "conv_w", "a_log", "dt_bias", "norm_w", "prior_conv", "state_in",
    ],
    outputNames: ["gated_out", "next_conv", "state_out"],
    source: Qwen4GDNMultiTokenMSL.multiStepSource,
    header: Qwen4GDNMultiTokenMSL.header
)

private let qwen4GDNBatchedStepKernel = MLXFast.metalKernel(
    name: "qwen4_gdn_batched_decode_step",
    inputNames: [
        "qkv", "z", "a", "b", "conv_w", "a_log", "dt_bias", "norm_w", "conv_pool", "rec_pool", "slot_table",
    ],
    outputNames: ["gated_out", "next_conv", "state_out"],
    source: Qwen4GDNMultiTokenMSL.batchedStepSource,
    header: Qwen4GDNMultiTokenMSL.header
)

package struct BatchQwen4GDNPoolCore: Sendable, Equatable {
    package let maxSlots: Int
    package var freeSlots: [Int]
    package var parities: [Int]
    package var offsets: [Int]
    package var activeSlots: [Int]

    package init(maxSlots: Int) {
        self.maxSlots = max(1, maxSlots)
        self.freeSlots = Array((0 ..< self.maxSlots).reversed())
        self.parities = Array(repeating: 0, count: self.maxSlots)
        self.offsets = Array(repeating: 0, count: self.maxSlots)
        self.activeSlots = []
    }

    package mutating func allocateSlot() -> Int? {
        guard let slot = freeSlots.popLast() else { return nil }
        parities[slot] = 0
        offsets[slot] = 0
        return slot
    }

    package mutating func freeSlot(_ slot: Int) {
        guard slot >= 0, slot < maxSlots, !freeSlots.contains(slot) else { return }
        activeSlots.removeAll { $0 == slot }
        parities[slot] = 0
        offsets[slot] = 0
        freeSlots.append(slot)
    }

    package mutating func recordStep(slots: [Int], steps: Int) {
        for slot in slots {
            guard slot >= 0, slot < maxSlots else { continue }
            parities[slot] = 1 - parities[slot]
            offsets[slot] += steps
        }
    }

    package func slotTableValues(for slots: [Int]) -> [UInt32] {
        var table: [UInt32] = []
        table.reserveCapacity(max(8, slots.count * 2))
        for slot in slots {
            table.append(UInt32(slot))
            table.append(UInt32(parities[slot]))
        }
        while table.count < 8 {
            table.append(0)
        }
        return table
    }
}

package final class BatchQwen4GDNCache: KVCache {
    package let geometry: Qwen4GDNGeometry
    package let dtype: DType
    package var core: BatchQwen4GDNPoolCore
    package var convPool: MLXArray
    package var recPool: MLXArray

    package init(maxSlots: Int, geometry: Qwen4GDNGeometry, dtype: DType = .bfloat16) {
        self.geometry = geometry
        self.dtype = dtype
        self.core = BatchQwen4GDNPoolCore(maxSlots: maxSlots)
        self.convPool = MLXArray.zeros([core.maxSlots * 2, geometry.stateLen, geometry.convDim], dtype: dtype)
        self.recPool = MLXArray.zeros([core.maxSlots, geometry.numVHeads, geometry.headVDim, geometry.headKDim], dtype: .float32)
    }

    package var offset: Int {
        get { core.activeSlots.first.map { core.offsets[$0] } ?? 0 }
        set {
            for slot in core.activeSlots {
                core.offsets[slot] = newValue
            }
        }
    }

    package var maxSize: Int? { nil }
    package var isTrimmable: Bool { false }
    package func trim(_ n: Int) -> Int { 0 }
    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) { (keys, values) }
    package func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode { .none }
    package func innerState() -> [MLXArray] { [convPool, recPool] }

    package var state: [MLXArray] {
        get { [convPool, recPool] }
        set {
            guard newValue.count >= 2 else { return }
            convPool = newValue[0]
            recPool = newValue[1]
        }
    }

    package var metaState: [String] {
        get { [String(core.maxSlots)] }
        set {}
    }

    package func copy() -> any KVCache {
        let copied = BatchQwen4GDNCache(maxSlots: core.maxSlots, geometry: geometry, dtype: dtype)
        copied.core = core
        copied.convPool = contiguous(convPool)
        copied.recPool = contiguous(recPool)
        return copied
    }
}

extension BatchQwen4GDNCache {
    package func allocateSlot() -> Int? {
        core.allocateSlot()
    }

    package func freeSlot(_ slot: Int) {
        core.freeSlot(slot)
    }

    package func setActiveSlots(_ slots: [Int]) {
        core.activeSlots = slots
    }

    package func slotTableArray(for slots: [Int]) -> MLXArray {
        MLXArray(core.slotTableValues(for: slots))
    }

    package func insertSequence(slot: Int, from single: Qwen4GDNCache) {
        guard slot >= 0, slot < core.maxSlots else { return }
        let par = core.parities[slot]
        let conv = single[0] ?? MLXArray.zeros([1, geometry.stateLen, geometry.convDim], dtype: dtype)
        let rec = single[1] ?? MLXArray.zeros([1, geometry.numVHeads, geometry.headVDim, geometry.headKDim], dtype: .float32)
        convPool[slot * 2 + par] = conv.asType(dtype)[0]
        recPool[slot] = rec.asType(.float32)[0]
        core.offsets[slot] = single.offset
    }

    package func extractSequence(slot: Int) -> Qwen4GDNCache {
        let single = Qwen4GDNCache()
        guard slot >= 0, slot < core.maxSlots else { return single }
        let par = core.parities[slot]
        single[0] = contiguous(convPool[slot * 2 + par].expandedDimensions(axis: 0))
        single[1] = contiguous(recPool[slot].expandedDimensions(axis: 0))
        single.offset = core.offsets[slot]
        return single
    }

    package func commitStep(slots: [Int], nextConvRows: MLXArray, nextRecRows: MLXArray) {
        let batch = slots.count
        guard batch > 0 else { return }
        if batch == core.maxSlots && slots == Array(0 ..< batch) && core.parities.allSatisfy({ $0 == core.parities[0] }) {
            let dstParity = 1 - core.parities[0]
            let dstIndices = MLXArray(slots.map { Int32($0 * 2 + dstParity) })
            convPool[dstIndices] = nextConvRows
            recPool = nextRecRows
        } else {
            var convIndices: [Int32] = []
            convIndices.reserveCapacity(batch)
            for slot in slots {
                convIndices.append(Int32(slot * 2 + (1 - core.parities[slot])))
            }
            convPool[MLXArray(convIndices)] = nextConvRows
            recPool[MLXArray(slots.map(Int32.init))] = nextRecRows
        }
        core.recordStep(slots: slots, steps: 1)
    }
}
