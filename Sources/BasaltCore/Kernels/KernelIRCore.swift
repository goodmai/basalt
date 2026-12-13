import CryptoKit
import Foundation

public enum KernelSourceISA: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case tritonTTIR = "triton_ttir", cudaPTX = "cuda_ptx", rocmHIP = "rocm_hip"
    case hygonDTK = "hygon_dtk", musa = "musa", maca = "maca"
    case ascendC = "ascend_c", cambriconBANG = "cambricon_bang", tileIR = "tile_ir"

    public var warpWidth: Int {
        switch self {
        case .tritonTTIR, .cudaPTX, .musa, .maca: 32
        case .rocmHIP, .hygonDTK: 64
        case .ascendC, .cambriconBANG, .tileIR: 16
        }
    }

    public var isExplicitTileNPU: Bool {
        switch self {
        case .ascendC, .cambriconBANG: true
        case .tritonTTIR, .cudaPTX, .rocmHIP, .hygonDTK, .musa, .maca, .tileIR: false
        }
    }
}

public enum KernelMemorySpace: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case global = "global", shared = "shared", register = "register", constant = "constant"
    case cubeL0A = "cube_l0a", cubeL0B = "cube_l0b", cubeL0C = "cube_l0c", unifiedBuffer = "unified_buffer"

    public var appleSiliconSpace: String {
        switch self {
        case .global: "device"
        case .shared, .unifiedBuffer: "threadgroup"
        case .register, .cubeL0A, .cubeL0B, .cubeL0C: "thread"
        case .constant: "constant"
        }
    }
}

public enum KernelIRDType: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case bool = "bool", int32 = "int32", int64 = "int64", uint32 = "uint32"
    case float16 = "float16", bfloat16 = "bfloat16", float32 = "float32", float64 = "float64"
    case fp8E4M3 = "fp8_e4m3", fp4E2M1 = "fp4_e2m1", e8m0 = "e8m0"

    public var bitWidth: Int {
        switch self {
        case .bool, .fp8E4M3, .e8m0: 8
        case .fp4E2M1: 4
        case .float16, .bfloat16: 16
        case .int32, .uint32, .float32: 32
        case .int64, .float64: 64
        }
    }

    public var isFloatingPoint: Bool {
        switch self {
        case .float16, .bfloat16, .float32, .float64, .fp8E4M3, .fp4E2M1, .e8m0: true
        case .bool, .int32, .int64, .uint32: false
        }
    }

    public var isHalfOrBFloat16: Bool { self == .float16 || self == .bfloat16 }
    public var isSubByte: Bool { self == .fp4E2M1 }
}

public enum KernelLoweredTarget: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case metal32 = "metal_3_2", metal4 = "metal_4", ane = "ane", mlir = "mlir"
}

public enum KernelIROpKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case load = "load", store = "store", dmaCopy = "dma_copy", barrier = "barrier"
    case constant = "constant", cast = "cast"
    case add = "add", sub = "sub", mul = "mul", div = "div", fma = "fma"
    case exp = "exp", tanh = "tanh", sigmoid = "sigmoid", silu = "silu"
    case gelu = "gelu", rsqrt = "rsqrt", reciprocal = "reciprocal"
    case reduceSum = "reduce_sum", reduceMax = "reduce_max"
    case matmulTile = "matmul_tile", ropePair = "rope_pair"
}

public struct KernelSourceSpan: Sendable, Codable, Equatable, Hashable {
    public let file: String
    public let line: Int
    public let column: Int
    public let sourceISA: KernelSourceISA

    public init(file: String, line: Int, column: Int, sourceISA: KernelSourceISA) {
        self.file = file
        self.line = line
        self.column = column
        self.sourceISA = sourceISA
    }

    enum CodingKeys: String, CodingKey {
        case file, line, column, sourceISA = "source_isa"
    }
}

public struct KernelBufferBinding: Sendable, Codable, Equatable, Hashable {
    public let name: String
    public let dtype: KernelIRDType
    public let shape: [Int]
    public let memorySpace: KernelMemorySpace
    public let isConstant: Bool

    public init(
        name: String, dtype: KernelIRDType, shape: [Int],
        memorySpace: KernelMemorySpace = .global, isConstant: Bool = false
    ) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.memorySpace = memorySpace
        self.isConstant = isConstant
    }

    public var elementCount: Int64 {
        guard !shape.isEmpty else { return 0 }
        var total: Int64 = 1
        for dim in shape {
            let (next, overflow) = total.multipliedReportingOverflow(by: Int64(max(0, dim)))
            if overflow { return Int64.max }
            total = next
        }
        return total
    }

    public var byteSize: Int64 {
        let bits = elementCount.multipliedReportingOverflow(by: Int64(dtype.bitWidth))
        return bits.overflow ? Int64.max : (bits.partialValue + 7) / 8
    }

    public var requiresDJ12ConstantPtrTemplate: Bool {
        (isConstant || memorySpace == .constant) && elementCount > 0 && elementCount < 8
    }

    enum CodingKeys: String, CodingKey {
        case name, dtype, shape, memorySpace = "memory_space", isConstant = "is_constant"
    }
}

public struct KernelIRAttributes: Sendable, Codable, Equatable, Hashable {
    public var eps, scale, scalarValue: Double?
    public var axis, tileM, tileN, tileK: Int?
    public var values: [Double]?
    public var targetDType: KernelIRDType?
    public var usesFastMathReciprocal: Bool = false
    public var requires64BitIndex: Bool = false
    public var divergentControlFlow: Bool = false

    public init() {}

    public init(_ configure: (inout KernelIRAttributes) -> Void) {
        self.init()
        configure(&self)
    }

    enum CodingKeys: String, CodingKey {
        case eps, scale, axis, values
        case tileM = "tile_m", tileN = "tile_n", tileK = "tile_k"
        case scalarValue = "scalar_value", targetDType = "target_dtype"
        case usesFastMathReciprocal = "uses_fast_math_reciprocal"
        case requires64BitIndex = "requires_64bit_index"
        case divergentControlFlow = "divergent_control_flow"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        eps = try c.decodeIfPresent(Double.self, forKey: .eps)
        scale = try c.decodeIfPresent(Double.self, forKey: .scale)
        axis = try c.decodeIfPresent(Int.self, forKey: .axis)
        tileM = try c.decodeIfPresent(Int.self, forKey: .tileM)
        tileN = try c.decodeIfPresent(Int.self, forKey: .tileN)
        tileK = try c.decodeIfPresent(Int.self, forKey: .tileK)
        scalarValue = try c.decodeIfPresent(Double.self, forKey: .scalarValue)
        values = try c.decodeIfPresent([Double].self, forKey: .values)
        targetDType = try c.decodeIfPresent(KernelIRDType.self, forKey: .targetDType)
        usesFastMathReciprocal = try c.decodeIfPresent(Bool.self, forKey: .usesFastMathReciprocal) ?? false
        requires64BitIndex = try c.decodeIfPresent(Bool.self, forKey: .requires64BitIndex) ?? false
        divergentControlFlow = try c.decodeIfPresent(Bool.self, forKey: .divergentControlFlow) ?? false
    }
}

public struct KernelIRInstruction: Sendable, Codable, Equatable, Hashable {
    public let id: String
    public let op: KernelIROpKind
    public let inputs: [String]
    public let output: String?
    public let dtype: KernelIRDType
    public var memorySpace: KernelMemorySpace = .register
    public let attributes: KernelIRAttributes
    public var span: KernelSourceSpan?

    public init(
        id: String, op: KernelIROpKind, inputs: [String], output: String? = nil,
        dtype: KernelIRDType = .float32, attributes: KernelIRAttributes = KernelIRAttributes()
    ) {
        self.id = id
        self.op = op
        self.inputs = inputs
        self.output = output
        self.dtype = dtype
        self.attributes = attributes
    }

    public func with(memorySpace: KernelMemorySpace? = nil, span: KernelSourceSpan? = nil) -> KernelIRInstruction {
        var copy = self
        if let memorySpace { copy.memorySpace = memorySpace }
        if let span { copy.span = span }
        return copy
    }

    enum CodingKeys: String, CodingKey {
        case id, op, inputs, output, dtype, attributes, span, memorySpace = "memory_space"
    }
}

public struct KernelTileGeometry: Sendable, Codable, Equatable, Hashable {
    public let grid: [Int]
    public let threadgroup: [Int]
    public let sharedMemoryBytes: Int
    public let registerPressureEstimate: Int
    public let simdWidth: Int

    public init(
        grid: [Int], threadgroup: [Int], sharedMemoryBytes: Int = 0,
        registerPressureEstimate: Int = 16, simdWidth: Int = 32
    ) {
        self.grid = grid
        self.threadgroup = threadgroup
        self.sharedMemoryBytes = sharedMemoryBytes
        self.registerPressureEstimate = registerPressureEstimate
        self.simdWidth = simdWidth
    }

    enum CodingKeys: String, CodingKey {
        case grid, threadgroup, sharedMemoryBytes = "shared_memory_bytes"
        case registerPressureEstimate = "register_pressure_estimate", simdWidth = "simd_width"
    }
}

public struct ExternalMetalKernelManifest: Sendable, Codable, Equatable, Hashable {
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    public let kernelName: String
    public let sourceISA: KernelSourceISA
    public let sourceCommit: String
    public let entryPoint: String
    public let metalStandard: String
    public let metalSourceSHA256: String
    public var dispatchGrid: [String] = ["1", "1", "1"]
    public var dispatchThreadgroup: [String] = ["32", "1", "1"]
    public var sharedMemoryBytes: Int = 0
    public var dj12ConstantPtrTemplate: Bool = false
    public var dj18FastMathSanitized: Bool = false
    public var uses64BitOffsets: Bool = false
    public var oracleMaxAbsError: Double = 0.0
    public var fallbackToStockMLX: Bool = false
    public var verified: Bool = false

    public init(
        kernelName: String, sourceISA: KernelSourceISA, sourceCommit: String = "HEAD",
        entryPoint: String, metalStandard: String, metalSourceSHA256: String
    ) {
        self.schemaVersion = Self.currentSchemaVersion
        self.kernelName = kernelName
        self.sourceISA = sourceISA
        self.sourceCommit = sourceCommit
        self.entryPoint = entryPoint
        self.metalStandard = metalStandard
        self.metalSourceSHA256 = metalSourceSHA256
    }

    public func canonicalJSONData() throws(BasaltError) -> Data {
        try CanonicalManifestDigest.canonicalJSONData(self)
    }

    public func sha256Digest() throws(BasaltError) -> String {
        CanonicalManifestDigest.sha256Hex(of: try canonicalJSONData())
    }

    public static func decode(fromCanonicalJSON data: Data) throws(BasaltError) -> ExternalMetalKernelManifest {
        do {
            return try JSONDecoder().decode(ExternalMetalKernelManifest.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(
                path: "kernel.x2m.json",
                reason: "invalid ExternalMetalKernelManifest JSON: \(error.localizedDescription)"
            )
        }
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", kernelName = "kernel_name"
        case sourceISA = "source_isa", sourceCommit = "source_commit"
        case entryPoint = "entry_point", metalStandard = "metal_standard"
        case metalSourceSHA256 = "metal_source_sha256", dispatchGrid = "dispatch_grid"
        case dispatchThreadgroup = "dispatch_threadgroup", sharedMemoryBytes = "shared_memory_bytes"
        case dj12ConstantPtrTemplate = "dj12_constant_ptr_template"
        case dj18FastMathSanitized = "dj18_fast_math_sanitized"
        case uses64BitOffsets = "uses_64bit_offsets", oracleMaxAbsError = "oracle_max_abs_error"
        case fallbackToStockMLX = "fallback_to_stock_mlx", verified
    }
}

public struct KernelIRModule: Sendable, Codable, Equatable, Hashable {
    public static let currentIRVersion = "1.0.0"

    public var irVersion: String = KernelIRModule.currentIRVersion
    public let name: String
    public let sourceISA: KernelSourceISA
    public var sourceCommit: String = "HEAD"
    public var entryPoint: String
    public let inputs: [KernelBufferBinding]
    public let outputs: [KernelBufferBinding]
    public let instructions: [KernelIRInstruction]
    public let geometry: KernelTileGeometry

    public init(
        name: String, sourceISA: KernelSourceISA, inputs: [KernelBufferBinding],
        outputs: [KernelBufferBinding], instructions: [KernelIRInstruction], geometry: KernelTileGeometry
    ) {
        self.name = name
        self.sourceISA = sourceISA
        self.entryPoint = name
        self.inputs = inputs
        self.outputs = outputs
        self.instructions = instructions
        self.geometry = geometry
    }

    public func withMetadata(
        entryPoint: String? = nil, sourceCommit: String? = nil, irVersion: String? = nil
    ) -> KernelIRModule {
        var copy = self
        if let entryPoint { copy.entryPoint = entryPoint }
        if let sourceCommit { copy.sourceCommit = sourceCommit }
        if let irVersion { copy.irVersion = irVersion }
        return copy
    }

    public func canonicalJSONData() throws(BasaltError) -> Data {
        try KernelIRValidator.validate(self)
        return try CanonicalManifestDigest.canonicalJSONData(self)
    }

    public func sha256Digest() throws(BasaltError) -> String {
        CanonicalManifestDigest.sha256Hex(of: try canonicalJSONData())
    }

    enum CodingKeys: String, CodingKey {
        case irVersion = "ir_version", name, sourceISA = "source_isa"
        case sourceCommit = "source_commit", entryPoint = "entry_point"
        case inputs, outputs, instructions, geometry
    }
}

public enum KernelIRLimits {
    public static let maxBindings = 256
    public static let maxInstructions = 16_384
    public static let maxRank = 8
    public static let maxTensorElements: Int64 = 17_179_869_184
    public static let maxSharedMemoryBytes = 32_768
    public static let maxConstantValues = 65_536
    public static let maxInterpreterSteps = 100_000
}

public struct ValidatedKernelIRModule: Sendable, Equatable {
    public let module: KernelIRModule
    public let bindingByName: [String: KernelBufferBinding]
    public let valueDTypes: [String: KernelIRDType]
    public let maxBufferElements: Int64

    fileprivate init(
        module: KernelIRModule, bindingByName: [String: KernelBufferBinding],
        valueDTypes: [String: KernelIRDType], maxBufferElements: Int64
    ) {
        self.module = module
        self.bindingByName = bindingByName
        self.valueDTypes = valueDTypes
        self.maxBufferElements = maxBufferElements
    }
}

public enum KernelIRValidator {
    private struct ValidationState {
        var bindingByName: [String: KernelBufferBinding] = [:]
        var valueDTypes: [String: KernelIRDType] = [:]
        var definedValues: Set<String> = []
        var maxElements: Int64 = 0
    }

    @discardableResult
    public static func validate(_ module: KernelIRModule) throws(BasaltError) -> ValidatedKernelIRModule {
        try validateEnvelope(module)
        var state = ValidationState()
        try registerBindings(module.inputs, path: module.name, registerDefined: true, state: &state)
        try registerBindings(module.outputs, path: module.name, registerDefined: false, state: &state)
        try validateInstructions(module.instructions, path: module.name, state: &state)
        for outBinding in module.outputs where !state.definedValues.contains(outBinding.name) {
            throw fail(module.name, "X2M-E006: module output '\(outBinding.name)' has no producer instruction")
        }
        return ValidatedKernelIRModule(
            module: module, bindingByName: state.bindingByName,
            valueDTypes: state.valueDTypes, maxBufferElements: state.maxElements
        )
    }
}

extension KernelIRValidator {
    private struct OpArity {
        let minInputs: Int
        let maxInputs: Int
        let requiresOutput: Bool
    }

    private static func fail(_ path: String, _ reason: String) -> BasaltError {
        .modelConfigurationInvalid(path: path, reason: reason)
    }

    private static func arityRule(for op: KernelIROpKind) -> OpArity {
        switch op {
        case .load, .store, .dmaCopy, .cast, .exp, .tanh, .sigmoid, .silu, .gelu, .rsqrt, .reciprocal, .reduceSum, .reduceMax:
            OpArity(minInputs: 1, maxInputs: 1, requiresOutput: true)
        case .barrier: OpArity(minInputs: 0, maxInputs: 0, requiresOutput: false)
        case .constant: OpArity(minInputs: 0, maxInputs: 0, requiresOutput: true)
        case .add, .sub, .mul, .div: OpArity(minInputs: 2, maxInputs: 2, requiresOutput: true)
        case .fma, .ropePair: OpArity(minInputs: 3, maxInputs: 3, requiresOutput: true)
        case .matmulTile: OpArity(minInputs: 2, maxInputs: 3, requiresOutput: true)
        }
    }

    private static func validateEnvelope(_ module: KernelIRModule) throws(BasaltError) {
        let trimmed = module.name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !module.name.contains("\0") else {
            throw fail("kernel_ir", "X2M-E001: module name must be non-empty")
        }
        guard !module.irVersion.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw fail(module.name, "X2M-E001: ir_version must be non-empty")
        }
        guard !module.entryPoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !module.entryPoint.contains("\0") else {
            throw fail(module.name, "X2M-E001: entry_point must be non-empty")
        }
        guard !module.inputs.isEmpty, module.inputs.count <= KernelIRLimits.maxBindings else {
            throw fail(module.name, "X2M-E002: input binding count \(module.inputs.count) out of bounds")
        }
        guard !module.outputs.isEmpty, module.outputs.count <= KernelIRLimits.maxBindings else {
            throw fail(module.name, "X2M-E002: output binding count \(module.outputs.count) out of bounds")
        }
        guard !module.instructions.isEmpty, module.instructions.count <= KernelIRLimits.maxInstructions else {
            throw fail(module.name, "X2M-E002: instruction count \(module.instructions.count) out of bounds")
        }
        try validateGeometry(module.geometry, path: module.name)
    }

    private static func validateGeometry(_ geometry: KernelTileGeometry, path: String) throws(BasaltError) {
        guard geometry.grid.count == 3, geometry.grid.allSatisfy({ $0 > 0 }) else {
            throw fail(path, "X2M-E003: grid must have 3 positive dimensions")
        }
        guard geometry.threadgroup.count == 3, geometry.threadgroup.allSatisfy({ $0 > 0 }) else {
            throw fail(path, "X2M-E003: threadgroup must have 3 positive dimensions")
        }
        guard geometry.simdWidth > 0, geometry.registerPressureEstimate >= 0 else {
            throw fail(path, "X2M-E003: invalid simd_width or register_pressure_estimate")
        }
        guard geometry.sharedMemoryBytes >= 0, geometry.sharedMemoryBytes <= KernelIRLimits.maxSharedMemoryBytes else {
            throw fail(path, "X2M-E003: shared_memory_bytes \(geometry.sharedMemoryBytes) exceeds 32768 Apple SRAM limit")
        }
    }
}

extension KernelIRValidator {
    private static func registerBindings(
        _ bindings: [KernelBufferBinding], path: String, registerDefined: Bool, state: inout ValidationState
    ) throws(BasaltError) {
        for binding in bindings {
            guard !binding.name.isEmpty, !binding.name.contains("\0") else {
                throw fail(path, "X2M-E004: binding name must be non-empty")
            }
            guard state.bindingByName[binding.name] == nil else {
                throw fail(path, "X2M-E004: duplicate buffer binding '\(binding.name)'")
            }
            let count = try validateShape(binding.shape, name: binding.name, path: path)
            state.maxElements = max(state.maxElements, count)
            state.bindingByName[binding.name] = binding
            state.valueDTypes[binding.name] = binding.dtype
            if registerDefined { state.definedValues.insert(binding.name) }
        }
    }

    private static func validateShape(_ shape: [Int], name: String, path: String) throws(BasaltError) -> Int64 {
        guard !shape.isEmpty, shape.count <= KernelIRLimits.maxRank else {
            throw fail(path, "X2M-E004: buffer '\(name)' rank \(shape.count) must be in 1...\(KernelIRLimits.maxRank)")
        }
        var product: Int64 = 1
        for dim in shape {
            guard dim > 0 else {
                throw fail(path, "X2M-E004: buffer '\(name)' has non-positive dimension \(dim)")
            }
            let (next, overflow) = product.multipliedReportingOverflow(by: Int64(dim))
            guard !overflow, next <= KernelIRLimits.maxTensorElements else {
                throw fail(path, "X2M-E004: buffer '\(name)' element count exceeds bounds")
            }
            product = next
        }
        return product
    }

    private static func validateInstructions(
        _ instructions: [KernelIRInstruction], path: String, state: inout ValidationState
    ) throws(BasaltError) {
        var ids: Set<String> = []
        ids.reserveCapacity(instructions.count)
        for (index, inst) in instructions.enumerated() {
            guard !inst.id.isEmpty, !inst.id.contains("\0"), ids.insert(inst.id).inserted else {
                throw fail(path, "X2M-E005: instruction at index \(index) has empty or duplicate id '\(inst.id)'")
            }
            try validateInstructionDetails(inst, path: path, defined: state.definedValues)
            if let outName = inst.output {
                guard !outName.isEmpty, !outName.contains("\0"), state.definedValues.insert(outName).inserted else {
                    throw fail(path, "X2M-E005: instruction '\(inst.id)' has invalid or duplicate SSA output '\(outName)'")
                }
                state.valueDTypes[outName] = inst.attributes.targetDType ?? inst.dtype
            }
        }
    }

    private static func validateInstructionDetails(
        _ inst: KernelIRInstruction, path: String, defined: Set<String>
    ) throws(BasaltError) {
        let rule = arityRule(for: inst.op)
        guard inst.inputs.count >= rule.minInputs, inst.inputs.count <= rule.maxInputs else {
            throw fail(path, "X2M-E005: '\(inst.id)' (\(inst.op.rawValue)) expects \(rule.minInputs)...\(rule.maxInputs) inputs")
        }
        if rule.requiresOutput, inst.output == nil {
            throw fail(path, "X2M-E005: '\(inst.id)' (\(inst.op.rawValue)) requires an SSA output")
        }
        if !rule.requiresOutput, inst.output != nil {
            throw fail(path, "X2M-E005: '\(inst.id)' (\(inst.op.rawValue)) must not define an SSA output")
        }
        if inst.op == .barrier, inst.attributes.divergentControlFlow {
            throw fail(path, "X2M-E007: divergent barrier inside control flow at '\(inst.id)'")
        }
        for inputName in inst.inputs where !defined.contains(inputName) {
            throw fail(path, "X2M-E006: '\(inst.id)' references undefined SSA value '\(inputName)'")
        }
        try validateAttributes(inst, path: path)
    }

    private static func validateAttributes(_ inst: KernelIRInstruction, path: String) throws(BasaltError) {
        let a = inst.attributes
        if let eps = a.eps, (!eps.isFinite || eps < 0) {
            throw fail(path, "X2M-E005: '\(inst.id)' eps must be finite and >= 0")
        }
        if let scale = a.scale, !scale.isFinite {
            throw fail(path, "X2M-E005: '\(inst.id)' scale must be finite")
        }
        if let scalar = a.scalarValue, !scalar.isFinite {
            throw fail(path, "X2M-E005: '\(inst.id)' scalar_value must be finite")
        }
        for dim in [a.tileM, a.tileN, a.tileK].compactMap({ $0 }) where dim <= 0 {
            throw fail(path, "X2M-E005: '\(inst.id)' tile dimensions must be > 0")
        }
        if let vals = a.values {
            guard vals.count <= KernelIRLimits.maxConstantValues, vals.allSatisfy(\.isFinite) else {
                throw fail(path, "X2M-E005: '\(inst.id)' constant values out of bounds or non-finite")
            }
        }
        if inst.op == .constant, a.scalarValue == nil, a.values == nil {
            throw fail(path, "X2M-E005: constant '\(inst.id)' requires scalar_value or values")
        }
    }
}
