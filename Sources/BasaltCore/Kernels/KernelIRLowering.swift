import CryptoKit
import Foundation

extension KernelIRDType {
    public var metalTypeName: String {
        switch self {
        case .bool: "bool"
        case .int32: "int"
        case .int64: "long"
        case .uint32: "uint"
        case .float16: "half"
        case .bfloat16: "bfloat"
        case .float32, .float64: "float"
        case .fp8E4M3, .fp4E2M1, .e8m0: "uchar"
        }
    }

    public var mlirTypeName: String {
        switch self {
        case .bool: "i1"
        case .int32: "i32"
        case .int64: "i64"
        case .uint32: "ui32"
        case .float16: "f16"
        case .bfloat16: "bf16"
        case .float32: "f32"
        case .float64: "f64"
        case .fp8E4M3: "f8E4M3FN"
        case .fp4E2M1: "f4E2M1FN"
        case .e8m0: "f8E8M0FNU"
        }
    }

    public var aneTypeName: String {
        switch self {
        case .bool: "bool"
        case .int32: "int32"
        case .int64: "int64"
        case .uint32: "uint32"
        case .float16, .bfloat16: "fp16"
        case .float32, .float64: "fp32"
        case .fp8E4M3, .fp4E2M1, .e8m0: "uint8"
        }
    }
}

public struct KernelInterpreterResult: Sendable, Equatable, Codable {
    public let outputs: [String: [Double]]
    public let executedSteps: Int
    public let barrierCount: Int
    public let fp64TraceHash: String

    enum CodingKeys: String, CodingKey {
        case outputs, executedSteps = "executed_steps"
        case barrierCount = "barrier_count", fp64TraceHash = "fp64_trace_hash"
    }
}

public enum KernelIRInterpreter {
    public static func evaluate(
        _ validated: ValidatedKernelIRModule,
        inputs: [String: [Double]]
    ) throws(BasaltError) -> KernelInterpreterResult {
        var env = try seedEnvironment(validated.module.inputs, inputs: inputs, path: validated.module.name)
        var steps = 0
        var barriers = 0
        for inst in validated.module.instructions {
            steps += 1
            guard steps <= KernelIRLimits.maxInterpreterSteps else {
                throw .modelConfigurationInvalid(path: validated.module.name, reason: "X2M-E008: interpreter step cap exceeded")
            }
            if inst.op == .barrier {
                barriers += 1
                continue
            }
            if let outName = inst.output {
                env[outName] = try executeOp(inst, env: env, bindings: validated.bindingByName, path: validated.module.name)
            }
        }
        var outMap: [String: [Double]] = [:]
        for outBinding in validated.module.outputs {
            guard let vals = env[outBinding.name] else {
                throw .modelConfigurationInvalid(path: validated.module.name, reason: "X2M-E008: missing output '\(outBinding.name)'")
            }
            outMap[outBinding.name] = vals
        }
        let traceHash = hashFP64Outputs(outMap)
        return KernelInterpreterResult(outputs: outMap, executedSteps: steps, barrierCount: barriers, fp64TraceHash: traceHash)
    }
}

extension KernelIRInterpreter {
    private static func hashFP64Outputs(_ outMap: [String: [Double]]) -> String {
        var hasher = SHA256()
        for key in outMap.keys.sorted() {
            hasher.update(data: Data(key.utf8))
            let values = outMap[key] ?? []
            hasher.update(data: Data([0]))
            updateLittleEndian(UInt64(values.count), into: &hasher)
            for value in values { updateLittleEndian(value.bitPattern, into: &hasher) }
            hasher.update(data: Data([0xff]))
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func updateLittleEndian(_ value: UInt64, into hasher: inout SHA256) {
        let bytes = (0..<8).map { UInt8(truncatingIfNeeded: value >> ($0 * 8)) }
        hasher.update(data: bytes)
    }
    private static func seedEnvironment(
        _ bindings: [KernelBufferBinding], inputs: [String: [Double]], path: String
    ) throws(BasaltError) -> [String: [Double]] {
        var env: [String: [Double]] = [:]
        for binding in bindings {
            guard let provided = inputs[binding.name] else {
                throw .modelConfigurationInvalid(path: path, reason: "X2M-E008: missing input buffer '\(binding.name)'")
            }
            guard Int64(provided.count) == binding.elementCount else {
                throw .modelConfigurationInvalid(
                    path: path, reason: "X2M-E008: input '\(binding.name)' expected \(binding.elementCount), got \(provided.count)"
                )
            }
            env[binding.name] = provided
        }
        return env
    }

    private static func executeOp(
        _ inst: KernelIRInstruction, env: [String: [Double]], bindings: [String: KernelBufferBinding], path: String
    ) throws(BasaltError) -> [Double] {
        switch inst.op {
        case .load, .store, .dmaCopy: return env[inst.inputs[0]] ?? []
        case .barrier: return []
        case .constant: return inst.attributes.values ?? [inst.attributes.scalarValue ?? 0.0]
        case .cast: return applyCast(env[inst.inputs[0]] ?? [], to: inst.attributes.targetDType ?? inst.dtype)
        case .add, .sub, .mul, .div: return try applyBinaryOp(inst, env: env, path: path)
        case .fma: return try applyFMA(inst, env: env, path: path)
        case .exp, .tanh, .sigmoid, .silu, .gelu, .rsqrt, .reciprocal:
            return applyUnaryOp(inst.op, values: env[inst.inputs[0]] ?? [], eps: inst.attributes.eps ?? 0.0)
        case .reduceSum, .reduceMax: return try applyReduce(inst, values: env[inst.inputs[0]] ?? [], path: path)
        case .matmulTile: return try applyMatmul(inst, env: env, bindings: bindings, path: path)
        case .ropePair: return try applyRoPE(inst, env: env, path: path)
        }
    }

    private static func applyUnaryOp(_ op: KernelIROpKind, values: [Double], eps: Double) -> [Double] {
        switch op {
        case .exp: return values.map { Foundation.exp($0) }
        case .tanh: return values.map { Foundation.tanh($0) }
        case .sigmoid: return values.map { 1.0 / (1.0 + Foundation.exp(-$0)) }
        case .silu: return values.map { $0 / (1.0 + Foundation.exp(-$0)) }
        case .gelu: return applyGELU(values)
        case .rsqrt: return values.map { 1.0 / Foundation.sqrt($0 + eps) }
        case .reciprocal: return values.map { 1.0 / $0 }
        case .load, .store, .dmaCopy, .barrier, .constant, .cast, .add, .sub, .mul, .div, .fma, .reduceSum, .reduceMax, .matmulTile, .ropePair:
            return values
        }
    }

    private static func applyCast(_ values: [Double], to dtype: KernelIRDType) -> [Double] {
        switch dtype {
        case .bool: values.map { $0 == 0.0 ? 0.0 : 1.0 }
        case .int32, .int64, .uint32: values.map { $0.isFinite ? Double(Int64($0)) : 0.0 }
        case .float16, .bfloat16, .float32, .float64, .fp8E4M3, .fp4E2M1, .e8m0: values
        }
    }

    private static func applyGELU(_ values: [Double]) -> [Double] {
        let coeff = Foundation.sqrt(2.0 / Double.pi)
        return values.map { x in 0.5 * x * (1.0 + Foundation.tanh(coeff * (x + 0.044715 * x * x * x))) }
    }

    private static func applyBinaryOp(
        _ inst: KernelIRInstruction, env: [String: [Double]], path: String
    ) throws(BasaltError) -> [Double] {
        let (lhs, rhs) = try broadcastPair(env[inst.inputs[0]] ?? [], env[inst.inputs[1]] ?? [], path: path, id: inst.id)
        switch inst.op {
        case .add: return lhs.indices.map { lhs[$0] + rhs[$0] }
        case .sub: return lhs.indices.map { lhs[$0] - rhs[$0] }
        case .mul: return lhs.indices.map { lhs[$0] * rhs[$0] }
        case .div: return lhs.indices.map { lhs[$0] / rhs[$0] }
        case .load, .store, .dmaCopy, .barrier, .constant, .cast, .fma, .exp, .tanh, .sigmoid, .silu, .gelu, .rsqrt, .reciprocal, .reduceSum, .reduceMax, .matmulTile, .ropePair:
            return lhs
        }
    }

    private static func applyFMA(
        _ inst: KernelIRInstruction, env: [String: [Double]], path: String
    ) throws(BasaltError) -> [Double] {
        let (a, b) = try broadcastPair(env[inst.inputs[0]] ?? [], env[inst.inputs[1]] ?? [], path: path, id: inst.id)
        let (ab, c) = try broadcastPair(a.indices.map { a[$0] * b[$0] }, env[inst.inputs[2]] ?? [], path: path, id: inst.id)
        return ab.indices.map { ab[$0] + c[$0] }
    }
}

extension KernelIRInterpreter {
    private static func applyReduce(_ inst: KernelIRInstruction, values: [Double], path: String) throws(BasaltError) -> [Double] {
        guard !values.isEmpty else { return inst.op == .reduceMax ? [-Double.infinity] : [0.0] }
        let stride = inst.attributes.tileN ?? values.count
        guard stride > 0, values.count % stride == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "X2M-E008: reduction stride \(stride) does not divide \(values.count)")
        }
        let rows = values.count / stride
        var out = [Double](repeating: 0.0, count: rows)
        for r in 0..<rows {
            let slice = values[(r * stride)..<((r + 1) * stride)]
            out[r] = inst.op == .reduceSum ? slice.reduce(0.0, +) : slice.reduce(-Double.infinity, max)
        }
        return out
    }

    private static func applyMatmul(
        _ inst: KernelIRInstruction, env: [String: [Double]], bindings: [String: KernelBufferBinding], path: String
    ) throws(BasaltError) -> [Double] {
        let a = env[inst.inputs[0]] ?? [], b = env[inst.inputs[1]] ?? []
        let shapeA = bindings[inst.inputs[0]]?.shape, shapeB = bindings[inst.inputs[1]]?.shape
        let m = inst.attributes.tileM ?? (shapeA?.count == 2 ? shapeA![0] : 0)
        let k = inst.attributes.tileK ?? (shapeA?.count == 2 ? shapeA![1] : 0)
        let n = inst.attributes.tileN ?? (shapeB?.count == 2 ? shapeB![1] : 0)
        guard m > 0, k > 0, n > 0, a.count == m * k, b.count == k * n else {
            throw .modelConfigurationInvalid(path: path, reason: "X2M-E008: matmul_tile shape mismatch at '\(inst.id)'")
        }
        var out = seedMatmulOut(count: m * n, bias: inst.inputs.count == 3 ? env[inst.inputs[2]] : nil, cols: n)
        for row in 0..<m {
            for col in 0..<n {
                var acc = out[row * n + col]
                for p in 0..<k { acc += a[row * k + p] * b[p * n + col] }
                out[row * n + col] = acc
            }
        }
        return out
    }

    private static func seedMatmulOut(count: Int, bias: [Double]?, cols: Int) -> [Double] {
        var out = [Double](repeating: 0.0, count: count)
        guard let bias, bias.count == count || bias.count == cols || bias.count == 1 else { return out }
        for idx in out.indices { out[idx] = bias.count == 1 ? bias[0] : bias[idx % bias.count] }
        return out
    }

    private static func applyRoPE(_ inst: KernelIRInstruction, env: [String: [Double]], path: String) throws(BasaltError) -> [Double] {
        let x = env[inst.inputs[0]] ?? [], cosV = env[inst.inputs[1]] ?? [], sinV = env[inst.inputs[2]] ?? []
        let half = x.count / 2
        guard x.count % 2 == 0, !cosV.isEmpty, cosV.count == sinV.count, half % cosV.count == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "X2M-E008: rope_pair shape mismatch at '\(inst.id)'")
        }
        var out = [Double](repeating: 0.0, count: x.count)
        for i in 0..<half {
            let c = cosV[i % cosV.count], s = sinV[i % sinV.count]
            out[2 * i] = x[2 * i] * c - x[2 * i + 1] * s
            out[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c
        }
        return out
    }

    private static func broadcastPair(
        _ lhs: [Double], _ rhs: [Double], path: String, id: String
    ) throws(BasaltError) -> ([Double], [Double]) {
        if lhs.count == rhs.count { return (lhs, rhs) }
        if lhs.count == 1 { return ([Double](repeating: lhs[0], count: rhs.count), rhs) }
        if rhs.count == 1 { return (lhs, [Double](repeating: rhs[0], count: lhs.count)) }
        throw .modelConfigurationInvalid(path: path, reason: "X2M-E008: broadcast mismatch at '\(id)': \(lhs.count) vs \(rhs.count)")
    }
}

public enum KernelSIMDMapping: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case warp32ToSimdgroup32 = "warp32_to_simdgroup32"
    case wavefront64ToDualSimdgroup32 = "wavefront64_to_dual_simdgroup32"
    case cube16x16ToTiled2x2Simdgroup8x8 = "cube16x16_to_tiled_2x2_simdgroup8x8"
    case aneTile64ByteAligned = "ane_tile_64b_aligned"
}

public struct KernelIRAuditReport: Sendable, Codable, Equatable, Hashable {
    public let dj12TemplatedConstantPointers: [String]
    public let dj18ReciprocalRewrites: [String]
    public let promotedAccumulators: [String]
    public let requires64BitByteOffsets: Bool
    public let sharedMemoryBytes: Int
    public let exceedsAppleSRAM: Bool
    public let fallbackToStockMLX: Bool
    public let simdMapping: KernelSIMDMapping

    enum CodingKeys: String, CodingKey {
        case dj12TemplatedConstantPointers = "dj12_templated_constant_pointers"
        case dj18ReciprocalRewrites = "dj18_reciprocal_rewrites"
        case promotedAccumulators = "promoted_accumulators"
        case requires64BitByteOffsets = "requires_64bit_byte_offsets"
        case sharedMemoryBytes = "shared_memory_bytes"
        case exceedsAppleSRAM = "exceeds_apple_sram"
        case fallbackToStockMLX = "fallback_to_stock_mlx"
        case simdMapping = "simd_mapping"
    }
}

public enum KernelBottleneckClass: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case memoryBound = "memory_bound", computeBound = "compute_bound", launchBound = "launch_bound"
}

public enum AppleSiliconChipProfile: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case m3G15 = "m3_g15", m4G16 = "m4_g16", m5G17 = "m5_g17"

    public var peakBandwidthGBps: Double {
        switch self {
        case .m3G15: 150.0
        case .m4G16: 273.0
        case .m5G17: 340.0
        }
    }

    public var peakFP16TFLOPS: Double {
        switch self {
        case .m3G15: 14.0
        case .m4G16: 22.0
        case .m5G17: 32.0
        }
    }

    public var launchOverheadUs: Double {
        switch self {
        case .m3G15: 14.0
        case .m4G16: 11.0
        case .m5G17: 9.0
        }
    }
}

public struct KernelRooflineEstimate: Sendable, Codable, Equatable, Hashable {
    public let chip: AppleSiliconChipProfile
    public let estimatedBytesMoved: Int64
    public let estimatedFLOPs: Int64
    public let arithmeticIntensity: Double
    public let bottleneckClass: KernelBottleneckClass
    public let tMemUs, tComputeUs, tLaunchUs, tRooflineUs: Double
    public let predictedBandwidthGBps: Double
    public let recommendedFallbackToStockMLX: Bool

    enum CodingKeys: String, CodingKey {
        case chip, estimatedBytesMoved = "estimated_bytes_moved", estimatedFLOPs = "estimated_flops"
        case arithmeticIntensity = "arithmetic_intensity", bottleneckClass = "bottleneck_class"
        case tMemUs = "t_mem_us", tComputeUs = "t_compute_us", tLaunchUs = "t_launch_us", tRooflineUs = "t_roofline_us"
        case predictedBandwidthGBps = "predicted_bandwidth_gbps"
        case recommendedFallbackToStockMLX = "recommended_fallback_to_stock_mlx"
    }
}

public struct KernelSourceMapEntry: Sendable, Codable, Equatable, Hashable {
    public let emittedLine: Int
    public let instructionID: String
    public let op: KernelIROpKind
    public let span: KernelSourceSpan?

    enum CodingKeys: String, CodingKey {
        case emittedLine = "emitted_line", instructionID = "instruction_id", op, span
    }
}

public struct KernelLoweringResult: Sendable, Codable, Equatable, Hashable {
    public let target: KernelLoweredTarget
    public let sourceISA: KernelSourceISA
    public let entryPoint: String
    public let emittedSource: String
    public let sourceMap: [KernelSourceMapEntry]
    public let audit: KernelIRAuditReport
    public let roofline: KernelRooflineEstimate
    public let manifest: ExternalMetalKernelManifest

    enum CodingKeys: String, CodingKey {
        case target, sourceISA = "source_isa", entryPoint = "entry_point"
        case emittedSource = "emitted_source", sourceMap = "source_map", audit, roofline, manifest
    }
}

public enum KernelIRSafetyAuditor {
    public static func audit(_ validated: ValidatedKernelIRModule, target: KernelLoweredTarget) -> KernelIRAuditReport {
        let module = validated.module
        let dj12 = (module.inputs + module.outputs)
            .filter { $0.requiresDJ12ConstantPtrTemplate }
            .map(\.name)
        var dj18: [String] = []
        var promoted: [String] = []
        var needs64 = validated.maxBufferElements > Int64(Int32.max)
        for inst in module.instructions {
            if inst.op == .reciprocal || (inst.op == .div && inst.attributes.usesFastMathReciprocal) {
                dj18.append(inst.id)
            }
            if inst.dtype.isHalfOrBFloat16, inst.op == .matmulTile || inst.op == .reduceSum {
                promoted.append(inst.id)
            }
            if inst.attributes.requires64BitIndex { needs64 = true }
        }
        let mapping = simdMapping(for: module.sourceISA, target: target)
        let exceedsSRAM = module.geometry.sharedMemoryBytes > KernelIRLimits.maxSharedMemoryBytes
        return KernelIRAuditReport(
            dj12TemplatedConstantPointers: dj12, dj18ReciprocalRewrites: dj18,
            promotedAccumulators: promoted, requires64BitByteOffsets: needs64,
            sharedMemoryBytes: module.geometry.sharedMemoryBytes, exceedsAppleSRAM: exceedsSRAM,
            fallbackToStockMLX: exceedsSRAM, simdMapping: mapping
        )
    }

    private static func simdMapping(for isa: KernelSourceISA, target: KernelLoweredTarget) -> KernelSIMDMapping {
        if target == .ane { return .aneTile64ByteAligned }
        switch isa {
        case .tritonTTIR, .cudaPTX, .musa, .maca: return .warp32ToSimdgroup32
        case .rocmHIP, .hygonDTK: return .wavefront64ToDualSimdgroup32
        case .ascendC, .cambriconBANG, .tileIR: return .cube16x16ToTiled2x2Simdgroup8x8
        }
    }
}

public enum KernelRooflineEstimator {
    public static func estimate(_ validated: ValidatedKernelIRModule, chip: AppleSiliconChipProfile) -> KernelRooflineEstimate {
        let module = validated.module
        var bytesMoved: Int64 = 0
        for binding in module.inputs + module.outputs { bytesMoved += binding.byteSize }
        bytesMoved = max(1, bytesMoved)
        var flops: Int64 = 0
        for inst in module.instructions {
            flops += estimatedInstructionFLOPs(inst, defaultElements: max(1, validated.maxBufferElements))
        }
        let ai = Double(flops) / Double(bytesMoved)
        let tMemUs = (Double(bytesMoved) / (chip.peakBandwidthGBps * 1e9)) * 1e6
        let tComputeUs = (Double(flops) / (chip.peakFP16TFLOPS * 1e12)) * 1e6
        let tLaunchUs = chip.launchOverheadUs
        let tRooflineUs = max(tMemUs, tComputeUs) + tLaunchUs
        let bottleneck: KernelBottleneckClass = tLaunchUs > max(tMemUs, tComputeUs)
            ? .launchBound : (tMemUs >= tComputeUs ? .memoryBound : .computeBound)
        let predBW = tRooflineUs > 0 ? (Double(bytesMoved) / (tRooflineUs * 1e-6)) / 1e9 : 0.0
        let fallback = module.geometry.sharedMemoryBytes > KernelIRLimits.maxSharedMemoryBytes
        return KernelRooflineEstimate(
            chip: chip, estimatedBytesMoved: bytesMoved, estimatedFLOPs: flops,
            arithmeticIntensity: ai, bottleneckClass: bottleneck,
            tMemUs: tMemUs, tComputeUs: tComputeUs, tLaunchUs: tLaunchUs, tRooflineUs: tRooflineUs,
            predictedBandwidthGBps: predBW, recommendedFallbackToStockMLX: fallback
        )
    }

    private static func estimatedInstructionFLOPs(_ inst: KernelIRInstruction, defaultElements: Int64) -> Int64 {
        switch inst.op {
        case .load, .store, .dmaCopy, .barrier, .constant, .cast: return 0
        case .matmulTile:
            let m = Int64(inst.attributes.tileM ?? 16)
            let k = Int64(inst.attributes.tileK ?? 16)
            let n = Int64(inst.attributes.tileN ?? 16)
            return 2 * m * k * n
        case .fma, .ropePair: return 2 * defaultElements
        case .exp, .tanh, .sigmoid, .silu, .gelu, .rsqrt: return 4 * defaultElements
        case .add, .sub, .mul, .div, .reciprocal, .reduceSum, .reduceMax: return defaultElements
        }
    }
}

public enum KernelIRLoweringEngine {
    public static func lower(
        _ validated: ValidatedKernelIRModule,
        to target: KernelLoweredTarget,
        chip: AppleSiliconChipProfile = .m4G16,
        oracleMaxAbsError: Double = 0.0
    ) throws(BasaltError) -> KernelLoweringResult {
        let audit = KernelIRSafetyAuditor.audit(validated, target: target)
        let roofline = KernelRooflineEstimator.estimate(validated, chip: chip)
        let (source, sourceMap) = try emitTargetSource(validated, target: target, audit: audit)
        let digest = CanonicalManifestDigest.sha256Hex(of: Data(source.utf8))
        let module = validated.module
        var manifest = ExternalMetalKernelManifest(
            kernelName: module.name, sourceISA: module.sourceISA, sourceCommit: module.sourceCommit,
            entryPoint: module.entryPoint, metalStandard: target.rawValue, metalSourceSHA256: digest
        )
        manifest.dispatchGrid = module.geometry.grid.map(String.init)
        manifest.dispatchThreadgroup = module.geometry.threadgroup.map(String.init)
        manifest.sharedMemoryBytes = audit.sharedMemoryBytes
        manifest.dj12ConstantPtrTemplate = !audit.dj12TemplatedConstantPointers.isEmpty
        manifest.dj18FastMathSanitized = !audit.dj18ReciprocalRewrites.isEmpty
        manifest.uses64BitOffsets = audit.requires64BitByteOffsets
        manifest.oracleMaxAbsError = oracleMaxAbsError
        manifest.fallbackToStockMLX = audit.fallbackToStockMLX || roofline.recommendedFallbackToStockMLX
        manifest.verified = oracleMaxAbsError.isFinite && oracleMaxAbsError <= 1e-3 && !audit.exceedsAppleSRAM
        return KernelLoweringResult(
            target: target, sourceISA: module.sourceISA, entryPoint: module.entryPoint,
            emittedSource: source, sourceMap: sourceMap, audit: audit, roofline: roofline, manifest: manifest
        )
    }
}

extension KernelIRLoweringEngine {
    private static func emitTargetSource(
        _ validated: ValidatedKernelIRModule, target: KernelLoweredTarget, audit: KernelIRAuditReport
    ) throws(BasaltError) -> (String, [KernelSourceMapEntry]) {
        switch target {
        case .metal32, .metal4: return emitMetal(validated, target: target, audit: audit)
        case .ane: return try emitANE(validated)
        case .mlir: return emitMLIR(validated, audit: audit)
        }
    }

    private static func emitMetal(
        _ validated: ValidatedKernelIRModule, target: KernelLoweredTarget, audit: KernelIRAuditReport
    ) -> (String, [KernelSourceMapEntry]) {
        let module = validated.module
        var lines = ["#include <metal_stdlib>"]
        if target == .metal4 { lines.append("#include <metal_tensor>") }
        lines.append("using namespace metal;")
        if !audit.dj18ReciprocalRewrites.isEmpty {
            lines.append("inline float x2m_safe_rcp(float x) { return precise::divide(1.0f, copysign(max(abs(x), 1.5e-38f), x)); }")
            lines.append("inline float x2m_sigmoid(float x) { return precise::divide(1.0f, 1.0f + metal::exp(-x)); }")
        }
        if !audit.dj12TemplatedConstantPointers.isEmpty { lines.append("template <typename ConstPtr>") }
        let params = (module.inputs + module.outputs).enumerated().map { idx, b in
            let space = b.requiresDJ12ConstantPtrTemplate ? "device" : b.memorySpace.appleSiliconSpace
            let ty = b.requiresDJ12ConstantPtrTemplate ? "ConstPtr" : b.dtype.metalTypeName
            return "\(space) \(ty)* \(b.name) [[buffer(\(idx))]]"
        }.joined(separator: ", ")
        lines.append("kernel void \(module.entryPoint)(\(params), uint3 tid [[thread_position_in_grid]]) {")
        if audit.requires64BitByteOffsets { lines.append("    const ulong linear_tid = ulong(tid.x);") }
        if audit.sharedMemoryBytes > 0 { lines.append("    threadgroup float x2m_smem[\(max(1, audit.sharedMemoryBytes / 4))];") }
        var sourceMap: [KernelSourceMapEntry] = []
        for inst in module.instructions {
            let line = metalLine(inst, target: target, audit: audit)
            sourceMap.append(KernelSourceMapEntry(emittedLine: lines.count + 1, instructionID: inst.id, op: inst.op, span: inst.span))
            lines.append("    \(line)")
        }
        lines.append("}")
        return (lines.joined(separator: "\n"), sourceMap)
    }

    private static func metalLine(_ inst: KernelIRInstruction, target: KernelLoweredTarget, audit: KernelIRAuditReport) -> String {
        let dst = inst.output ?? "_"
        let ty = audit.promotedAccumulators.contains(inst.id) ? "float" : inst.dtype.metalTypeName
        let args = inst.inputs.joined(separator: ", ")
        switch inst.op {
        case .barrier: return "threadgroup_barrier(mem_flags::mem_threadgroup);"
        case .constant: return "\(ty) \(dst) = \(inst.attributes.scalarValue ?? 0.0);"
        case .reciprocal: return "\(ty) \(dst) = x2m_safe_rcp(\(args));"
        case .div:
            return inst.attributes.usesFastMathReciprocal
                ? "\(ty) \(dst) = \(inst.inputs[0]) * x2m_safe_rcp(\(inst.inputs[1]));"
                : "\(ty) \(dst) = precise::divide(\(inst.inputs[0]), \(inst.inputs[1]));"
        case .sigmoid: return "\(ty) \(dst) = x2m_sigmoid(float(\(args)));"
        case .silu: return "\(ty) \(dst) = float(\(args)) * x2m_sigmoid(float(\(args)));"
        case .matmulTile:
            return target == .metal4
                ? "\(ty) \(dst) = metal::tensor_ops::matmul2d(\(args));"
                : "\(ty) \(dst) = simdgroup_multiply_accumulate(\(args));"
        case .load, .store, .dmaCopy, .cast, .add, .sub, .mul, .fma, .exp, .tanh, .gelu, .rsqrt, .reduceSum, .reduceMax, .ropePair:
            return "\(ty) \(dst) = x2m_\(inst.op.rawValue)(\(args));"
        }
    }

    private static func emitANE(_ validated: ValidatedKernelIRModule) throws(BasaltError) -> (String, [KernelSourceMapEntry]) {
        let module = validated.module
        for binding in module.inputs + module.outputs where binding.dtype.isSubByte || binding.dtype == .e8m0 || binding.dtype == .uint32 {
            throw .modelConfigurationInvalid(
                path: module.name, reason: "X2M-E009: ANE lowering does not support dtype '\(binding.dtype.rawValue)' on '\(binding.name)'"
            )
        }
        let sig = module.inputs.map { "%\($0.name): tensor<\($0.shape.map(String.init).joined(separator: "x")), \($0.dtype.aneTypeName)>" }.joined(separator: ", ")
        var lines = ["program(1.3) {", "  func \(module.entryPoint)<ios18>(\(sig)) -> () {"]
        var sourceMap: [KernelSourceMapEntry] = []
        for inst in module.instructions {
            if inst.op == .barrier {
                throw .modelConfigurationInvalid(path: module.name, reason: "X2M-E009: ANE lowering rejects SIMT barrier '\(inst.id)'")
            }
            let dst = inst.output ?? "_"
            let args = inst.inputs.map { "%\($0)" }.joined(separator: ", ")
            sourceMap.append(KernelSourceMapEntry(emittedLine: lines.count + 1, instructionID: inst.id, op: inst.op, span: inst.span))
            lines.append("    %\(dst) = mb.\(inst.op.rawValue)(\(args)) [ane_align=64];")
        }
        lines.append("  }")
        lines.append("}")
        return (lines.joined(separator: "\n"), sourceMap)
    }

    private static func emitMLIR(_ validated: ValidatedKernelIRModule, audit: KernelIRAuditReport) -> (String, [KernelSourceMapEntry]) {
        let module = validated.module
        let sig = module.inputs.map { "%\($0.name): memref<\($0.shape.map(String.init).joined(separator: "x"))x\($0.dtype.mlirTypeName)>" }.joined(separator: ", ")
        var lines = [
            "module attributes {x2m.source_isa = \"\(module.sourceISA.rawValue)\", x2m.simd = \"\(audit.simdMapping.rawValue)\"} {",
            "  func.func @\(module.entryPoint)(\(sig)) {",
        ]
        var sourceMap: [KernelSourceMapEntry] = []
        for inst in module.instructions {
            let dst = inst.output.map { "%\($0) = " } ?? ""
            let args = inst.inputs.map { "%\($0)" }.joined(separator: ", ")
            let opName = inst.op == .barrier ? "gpu.barrier" : (inst.op == .matmulTile ? "linalg.matmul" : "x2m.\(inst.op.rawValue)")
            let loc = inst.span.map { " loc(\"\($0.file)\":\($0.line):\($0.column))" } ?? ""
            sourceMap.append(KernelSourceMapEntry(emittedLine: lines.count + 1, instructionID: inst.id, op: inst.op, span: inst.span))
            lines.append("    \(dst)\(opName) \(args) : \(inst.dtype.mlirTypeName)\(loc)")
        }
        lines.append("  }")
        lines.append("}")
        return (lines.joined(separator: "\n"), sourceMap)
    }
}
