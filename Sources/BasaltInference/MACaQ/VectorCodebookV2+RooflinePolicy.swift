import BasaltCore
import MLX

public struct MACaQVQV2ShaderOffsetAudit: Sendable, Equatable {
    public let kernelsAudited: [String]
    public let uses64BitOffsets: Bool
    public let unsafe32BitPatternsFound: [String]

    public var passed: Bool {
        uses64BitOffsets && unsafe32BitPatternsFound.isEmpty && kernelsAudited.count == 4
    }

    public init(
        kernelsAudited: [String],
        uses64BitOffsets: Bool,
        unsafe32BitPatternsFound: [String]
    ) {
        self.kernelsAudited = kernelsAudited
        self.uses64BitOffsets = uses64BitOffsets
        self.unsafe32BitPatternsFound = unsafe32BitPatternsFound
    }
}

extension VectorCodebookMetal {
    public static func dispatchDecision(
        for layout: MACaQVQLayout,
        rows: Int,
        outDim: Int,
        inDim: Int,
        groupSize: Int = 64
    ) -> MACaQVQV2DispatchDecision {
        let context = MACaQVQV2ExecutionContext(
            workload: .dense,
            isGPU: Device.defaultDevice() == .gpu,
            envDisabled: envDisabled,
            training: false,
            lutF32: false
        )
        return MACaQVQV2DispatchPolicy.decide(
            layout: layout,
            rowsM: rows,
            outDimN: outDim,
            inDimK: inDim,
            groupSize: groupSize,
            context: context
        )
    }

    public static func dispatchDecision(
        for layout: MACaQVQLayout,
        rows: Int,
        outDim: Int,
        inDim: Int,
        groupSize: Int = 64,
        context: MACaQVQV2ExecutionContext
    ) -> MACaQVQV2DispatchDecision {
        MACaQVQV2DispatchPolicy.decide(
            layout: layout,
            rowsM: rows,
            outDimN: outDim,
            inDimK: inDim,
            groupSize: groupSize,
            context: context
        )
    }

    public static func dispatchDecision(
        for weights: VectorCodebookV2Weights,
        rows: Int,
        batch: Int = 1,
        training: Bool = false
    ) -> MACaQVQV2DispatchDecision {
        guard weights.codes.ndim == 2 || weights.codes.ndim == 3 else {
            let name = rows <= MACaQVQV2DispatchPolicy.qmvMaxRows
                ? MACaQVQV2DispatchPolicy.qmvKernelName
                : MACaQVQV2DispatchPolicy.qmmKernelName
            return MACaQVQV2DispatchDecision(
                path: .dequantFallback,
                regime: .fallback,
                fallbackReason: .shapeMismatch,
                kernelName: name,
                tiles: .zero,
                offsets: .zero
            )
        }
        let isGather = weights.codes.ndim == 3
        let outputs = isGather ? weights.codes.dim(1) : weights.codes.dim(0)
        let workload: MACaQVQV2WorkloadKind = isGather
            ? .gather(experts: weights.codes.dim(0), batch: batch)
            : .dense
        let context = MACaQVQV2ExecutionContext(
            workload: workload,
            isGPU: Device.defaultDevice() == .gpu,
            envDisabled: envDisabled,
            training: training,
            lutF32: weights.codebook.dtype == .float32
        )
        return MACaQVQV2DispatchPolicy.decide(
            layout: weights.layout,
            rowsM: rows,
            outDimN: outputs,
            inDimK: weights.columns,
            groupSize: weights.groupSize,
            context: context
        )
    }
}

extension VectorCodebookMetal {
    public static func recordDispatchTelemetry(
        _ decision: MACaQVQV2DispatchDecision,
        registry: NativeKernelStatusRegistry = .shared
    ) {
        if decision.isNativeMetal {
            registry.recordKernelHit(
                decision.kernelName,
                category: MACaQVQV2DispatchPolicy.telemetryCategory,
                uses64BitOffsets: decision.uses64BitOffsets
            )
        } else {
            registry.recordKernelFallback(
                decision.kernelName,
                category: MACaQVQV2DispatchPolicy.telemetryCategory,
                reason: decision.fallbackReason?.rawValue
            )
        }
    }

    public static func v2NativeKernelStatus(
        registry: NativeKernelStatusRegistry = .shared
    ) -> String {
        let snapshot = registry.snapshot()
        let v2Entries = snapshot.kernels.filter {
            $0.category == MACaQVQV2DispatchPolicy.telemetryCategory
        }
        let hits = v2Entries.reduce(UInt64(0)) { $0 &+ $1.hitCount }
        let fallbacks = v2Entries.reduce(UInt64(0)) { $0 &+ $1.fallbackCount }
        let all64Bit = v2Entries.allSatisfy { $0.uses64BitOffsets }
        let silentFallback = !snapshot.metalBackendActive || fallbacks > 0
        let lastReason = v2Entries.compactMap(\.lastError).first ?? "none"
        return "macaq_vq_v2: backend=\(snapshot.activeBackend) hits=\(hits) "
            + "fallbacks=\(fallbacks) offsets64=\(all64Bit) "
            + "silent_fallback=\(silentFallback) last_reason=\(lastReason)"
    }

    public static func auditV2Kernel64BitOffsets() -> MACaQVQV2ShaderOffsetAudit {
        let kernels: [(String, String)] = [
            (MACaQVQV2DispatchPolicy.qmvKernelName, VectorCodebookV2MetalSource.qmv),
            (MACaQVQV2DispatchPolicy.qmmKernelName, VectorCodebookV2MetalSource.qmm),
            (MACaQVQV2DispatchPolicy.gatherQmvKernelName, VectorCodebookV2MetalSource.gatherQmv),
            (MACaQVQV2DispatchPolicy.gatherQmmKernelName, VectorCodebookV2MetalSource.gatherQmm),
        ]
        let requiredKernelMarkers = ["const ulong N =", "const ulong K =", "const ulong KW =", "const ulong KG ="]
        let requiredHeaderMarkers = ["ulong cbBase", "ulong rowBase", "ulong bitPos", "ulong wi"]
        let forbidden32BitPatterns = [
            "const uint wBase", "const uint sBase", "const uint xBase", "const uint outBase",
            "const uint N =", "const uint K =", "const uint KW =", "const uint KG =",
            "uint(expert) *", "uint(n) * uint(KW)",
        ]
        var findings: [String] = []
        let headerHas64 = requiredHeaderMarkers.allSatisfy { VectorCodebookV2MetalSource.header.contains($0) }
        var allKernels64 = headerHas64
        for (name, source) in kernels {
            if !requiredKernelMarkers.allSatisfy({ source.contains($0) }) {
                allKernels64 = false
                findings.append("\(name):missing_ulong_dims")
            }
            for banned in forbidden32BitPatterns where source.contains(banned) {
                findings.append("\(name):\(banned)")
            }
        }
        return MACaQVQV2ShaderOffsetAudit(
            kernelsAudited: kernels.map(\.0),
            uses64BitOffsets: allKernels64,
            unsafe32BitPatternsFound: findings
        )
    }
}
