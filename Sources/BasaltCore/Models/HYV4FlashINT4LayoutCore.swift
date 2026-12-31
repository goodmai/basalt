import Foundation

public struct HYV4FlashTensorDescriptor: Sendable, Equatable {
    public let name: String
    public let shape: [Int]
    public let dtype: String

    public init(name: String, shape: [Int], dtype: String) {
        self.name = name
        self.shape = shape
        self.dtype = dtype
    }

    public init(header: HYV4FlashTensorHeaderSpec) {
        self.name = header.name
        self.shape = header.shape
        self.dtype = header.dtype
    }
}

public struct HYV4FlashINT4PackingSpec: Sendable, Equatable {
    public let groupSize: Int
    public let symmetric: Bool
    public let zeroPointSigned: Bool
    public let signedNibbles: Bool

    public init(
        groupSize: Int = 128,
        symmetric: Bool = true,
        zeroPointSigned: Bool = false,
        signedNibbles: Bool = false
    ) {
        self.groupSize = groupSize
        self.symmetric = symmetric
        self.zeroPointSigned = zeroPointSigned
        self.signedNibbles = signedNibbles
    }

    public func asMultiBitConfig(effectiveGroupSize: Int? = nil) -> HFMultiBitConfig {
        HFMultiBitConfig(
            method: .compressedTensors,
            bits: 4,
            groupSize: effectiveGroupSize ?? groupSize,
            symmetric: symmetric
        ).withZeroPointSigned(zeroPointSigned)
    }
}

public enum HYV4FlashStackedExpertRole: String, Sendable, Equatable, CaseIterable {
    case gateUp
    case down

    public var packedKeySuffix: String { self == .gateUp ? "experts.gate_up_proj_packed" : "experts.down_proj_packed" }
    public var scaleKeySuffix: String { self == .gateUp ? "experts.gate_up_proj_scale" : "experts.down_proj_scale" }
    public var zeroPointKeySuffix: String {
        self == .gateUp ? "experts.gate_up_proj_zero_point" : "experts.down_proj_zero_point"
    }
    public var splitsGateAndUp: Bool { self == .gateUp }
}

public struct HYV4FlashStackedINT4Geometry: Sendable, Equatable {
    public let role: HYV4FlashStackedExpertRole
    public let numExperts: Int
    public let outDim: Int
    public let splitOutDim: Int
    public let inDim: Int
    public let packedInWords: Int
    public let groupSize: Int
    public let numGroups: Int

    public var packedShape: [Int] { [numExperts, outDim, packedInWords] }
    public var scaleShape: [Int] { [numExperts, outDim, numGroups] }
    public var splitPackedShape: [Int] { [numExperts, splitOutDim, packedInWords] }
    public var splitScaleShape: [Int] { [numExperts, splitOutDim, numGroups] }
    public var supportsNativeMLXAffine: Bool {
        HYV4FlashINT4LayoutCore.nativeMLXGroupSizes.contains(groupSize) && inDim.isMultiple(of: groupSize)
    }
}

public enum HYV4FlashDFlyLogitCorrectionRole: String, Sendable, Equatable, CaseIterable {
    case gateProj = "gate_proj"
    case upProj = "up_proj"
    case downProj = "down_proj"
    case outProj = "out_proj"
}

public struct HYV4FlashDFlyINT4Geometry: Sendable, Equatable {
    public let role: HYV4FlashDFlyLogitCorrectionRole
    public let outDim: Int
    public let inDim: Int
    public let packedInWords: Int
    public let groupSize: Int
    public let numGroups: Int

    public var packedShape: [Int] { [outDim, packedInWords] }
    public var scaleShape: [Int] { [outDim, numGroups] }
    public var expectedWeightShapeValues: [Int] { [outDim, inDim] }
    public var supportsNativeMLXAffine: Bool {
        HYV4FlashINT4LayoutCore.nativeMLXGroupSizes.contains(groupSize) && inDim.isMultiple(of: groupSize)
    }
}

public struct HYV4FlashDFlyINT4Descriptors: Sendable, Equatable {
    public let packed: HYV4FlashTensorDescriptor
    public let scale: HYV4FlashTensorDescriptor
    public let shapeTensor: HYV4FlashTensorDescriptor?
    public let shapeValues: [Int]?
    public let zeroPoint: HYV4FlashTensorDescriptor?

    public init(
        packed: HYV4FlashTensorDescriptor,
        scale: HYV4FlashTensorDescriptor,
        shapeTensor: HYV4FlashTensorDescriptor? = nil,
        shapeValues: [Int]? = nil,
        zeroPoint: HYV4FlashTensorDescriptor? = nil
    ) {
        self.packed = packed
        self.scale = scale
        self.shapeTensor = shapeTensor
        self.shapeValues = shapeValues
        self.zeroPoint = zeroPoint
    }
}

public struct HYV4FlashDFlyPrivateHeadGeometry: Sendable, Equatable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let blockSize: HFWeightBlockSize

    public var weightShape: [Int] { [vocabSize, hiddenSize] }
    public var fp8ScaleShape: [Int] {
        [
            HYV4FlashConverterPolicyCore.ceilDiv(vocabSize, blockSize.rows),
            HYV4FlashConverterPolicyCore.ceilDiv(hiddenSize, blockSize.cols),
        ]
    }
}

public enum HYV4FlashINT4LayoutCore: Sendable {
    public static let nativeMLXGroupSizes: Set<Int> = [32, 64, 128]
    public static let packedWordDTypes: Set<String> = ["I32", "U32"]
    public static let realFloatDTypes: Set<String> = ["BF16", "F16", "F32"]
    public static let zeroPointDTypes: Set<String> = ["I8", "U8", "I16", "U16", "I32", "U32", "BF16", "F16", "F32"]
    public static let shapeTensorDTypes: Set<String> = ["I32", "U32", "I64", "U64"]
    public static let fp8WeightDTypes: Set<String> = ["F8_E4M3", "U8"]

    public static func stackedExpertGeometry(
        config: HYV4FlashConfiguration,
        role: HYV4FlashStackedExpertRole,
        groupSize: Int = 128,
        path: String = "hy_v4_flash"
    ) throws(BasaltError) -> HYV4FlashStackedINT4Geometry {
        guard config.nRoutedExperts > 0, config.moeIntermediateSize > 0, config.moeLatentSize > 0, groupSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "MoE expert dims and groupSize must be positive")
        }
        let outDim: Int
        let splitOutDim: Int
        let inDim: Int
        switch role {
        case .gateUp:
            outDim = try HFMultiBitUnpackCore.checkedProduct(2, config.moeIntermediateSize, path: path)
            splitOutDim = config.moeIntermediateSize
            inDim = config.moeLatentSize
        case .down:
            outDim = config.moeLatentSize
            splitOutDim = config.moeLatentSize
            inDim = config.moeIntermediateSize
        }
        let packedIn = try HFMultiBitUnpackCore.packedLength(logicalLength: inDim, bits: 4, path: path)
        guard inDim.isMultiple(of: groupSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "stacked expert inDim \(inDim) not divisible by groupSize \(groupSize)")
        }
        let numGroups = inDim / groupSize
        let totalRows = try HFMultiBitUnpackCore.checkedProduct(config.nRoutedExperts, outDim, path: path)
        _ = try HFMultiBitUnpackCore.checkedProduct(totalRows, inDim, path: path)
        _ = try HFMultiBitUnpackCore.checkedProduct(totalRows, packedIn, path: path)
        _ = try HFMultiBitUnpackCore.checkedProduct(totalRows, numGroups, path: path)
        return HYV4FlashStackedINT4Geometry(
            role: role, numExperts: config.nRoutedExperts, outDim: outDim, splitOutDim: splitOutDim,
            inDim: inDim, packedInWords: packedIn, groupSize: groupSize, numGroups: numGroups
        )
    }

    public static func dflyLogitCorrectionGeometry(
        config: HYV4FlashConfiguration,
        role: HYV4FlashDFlyLogitCorrectionRole,
        groupSize: Int = 128,
        path: String = "dfly.logit_correction"
    ) throws(BasaltError) -> HYV4FlashDFlyINT4Geometry {
        guard let dfly = config.dflyConfig, dfly.enableLogitCorrection,
              dfly.logitCorrectionRank > 0, dfly.logitCorrectionNumSlots > 0, groupSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "dfly logit_correction is disabled or invalid groupSize")
        }
        let width = dfly.logitCorrectionIntermediateSize ?? config.hiddenSize
        let twoHidden = try HFMultiBitUnpackCore.checkedProduct(2, config.hiddenSize, path: path)
        let (outDim, inDim): (Int, Int) = switch role {
        case .gateProj, .upProj: (width, twoHidden)
        case .downProj: (dfly.logitCorrectionRank, width)
        case .outProj: (config.vocabSize, dfly.logitCorrectionRank)
        }
        guard outDim > 0, inDim > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DFly projection dimensions must be positive")
        }
        let packedIn = try HFMultiBitUnpackCore.packedLength(logicalLength: inDim, bits: 4, path: path)
        let effectiveGroup = inDim < groupSize ? inDim : groupSize
        guard effectiveGroup > 0, inDim.isMultiple(of: effectiveGroup) else {
            throw .modelConfigurationInvalid(path: path, reason: "DFly \(role.rawValue) inDim \(inDim) not divisible by groupSize \(groupSize)")
        }
        let numGroups = inDim / effectiveGroup
        _ = try HFMultiBitUnpackCore.checkedProduct(outDim, inDim, path: path)
        _ = try HFMultiBitUnpackCore.checkedProduct(outDim, packedIn, path: path)
        _ = try HFMultiBitUnpackCore.checkedProduct(outDim, numGroups, path: path)
        return HYV4FlashDFlyINT4Geometry(
            role: role, outDim: outDim, inDim: inDim, packedInWords: packedIn,
            groupSize: effectiveGroup, numGroups: numGroups
        )
    }

    public static func dflyPrivateHeadGeometry(
        config: HYV4FlashConfiguration,
        blockSize: HFWeightBlockSize = HFWeightBlockSize(rows: 128, cols: 128),
        path: String = "dfly.lm_head"
    ) throws(BasaltError) -> HYV4FlashDFlyPrivateHeadGeometry {
        guard let dfly = config.dflyConfig, dfly.hasOwnLMHead, config.vocabSize > 0, config.hiddenSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "dfly hasOwnLMHead is false or dimensions invalid")
        }
        _ = try HFMultiBitUnpackCore.checkedProduct(config.vocabSize, config.hiddenSize, path: path)
        return HYV4FlashDFlyPrivateHeadGeometry(vocabSize: config.vocabSize, hiddenSize: config.hiddenSize, blockSize: blockSize)
    }
}

extension HYV4FlashINT4LayoutCore {
    public static func validateStackedExpertContract(
        packed: HYV4FlashTensorDescriptor,
        scale: HYV4FlashTensorDescriptor,
        zeroPoint: HYV4FlashTensorDescriptor? = nil,
        expected: HYV4FlashStackedINT4Geometry,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec()
    ) throws(BasaltError) {
        try validateTensor(packed, expectedShape: expected.packedShape, allowedDTypes: packedWordDTypes, kind: "packed INT4")
        try validateTensor(scale, expectedShape: expected.scaleShape, allowedDTypes: realFloatDTypes, kind: "scale")
        try validateZeroPointDescriptor(
            zeroPoint, leading: [expected.numExperts], outDim: expected.outDim, numGroups: expected.numGroups, spec: spec
        )
    }

    public static func validateDFlyLogitCorrectionContract(
        _ descriptors: HYV4FlashDFlyINT4Descriptors,
        expected: HYV4FlashDFlyINT4Geometry,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec()
    ) throws(BasaltError) {
        try validateTensor(descriptors.packed, expectedShape: expected.packedShape, allowedDTypes: packedWordDTypes, kind: "packed INT4")
        try validateTensor(descriptors.scale, expectedShape: expected.scaleShape, allowedDTypes: realFloatDTypes, kind: "scale")
        if let shapeTensor = descriptors.shapeTensor {
            try validateTensor(shapeTensor, expectedShape: [2], allowedDTypes: shapeTensorDTypes, kind: "DFly weight_shape")
        }
        if let values = descriptors.shapeValues, values != expected.expectedWeightShapeValues {
            let target = descriptors.shapeTensor?.name ?? descriptors.packed.name
            throw .modelConfigurationInvalid(path: target, reason: "DFly weight_shape \(values) != \(expected.expectedWeightShapeValues)")
        }
        try validateZeroPointDescriptor(
            descriptors.zeroPoint, leading: [], outDim: expected.outDim, numGroups: expected.numGroups, spec: spec
        )
    }

    public static func validateDFlyPrivateHeadContract(
        weight: HYV4FlashTensorDescriptor,
        scale: HYV4FlashTensorDescriptor? = nil,
        expected: HYV4FlashDFlyPrivateHeadGeometry
    ) throws(BasaltError) {
        let allowed = scale == nil ? realFloatDTypes : fp8WeightDTypes
        try validateTensor(weight, expectedShape: expected.weightShape, allowedDTypes: allowed, kind: "DFly lm_head")
        if let scale {
            try validateTensor(scale, expectedShape: expected.fp8ScaleShape, allowedDTypes: realFloatDTypes, kind: "DFly lm_head scale")
        }
    }

    private static func validateTensor(
        _ descriptor: HYV4FlashTensorDescriptor,
        expectedShape: [Int],
        allowedDTypes: Set<String>,
        kind: String
    ) throws(BasaltError) {
        guard descriptor.shape.count == expectedShape.count else {
            throw .modelConfigurationInvalid(path: descriptor.name, reason: "\(kind) rank \(descriptor.shape.count) != \(expectedShape.count)")
        }
        guard allowedDTypes.contains(descriptor.dtype.uppercased()) else {
            throw .modelConfigurationInvalid(path: descriptor.name, reason: "\(kind) invalid dtype '\(descriptor.dtype)'")
        }
        guard descriptor.shape == expectedShape else {
            throw .modelConfigurationInvalid(path: descriptor.name, reason: "\(kind) shape \(descriptor.shape) != \(expectedShape)")
        }
    }

    private static func validateZeroPointDescriptor(
        _ descriptor: HYV4FlashTensorDescriptor?,
        leading: [Int],
        outDim: Int,
        numGroups: Int,
        spec: HYV4FlashINT4PackingSpec
    ) throws(BasaltError) {
        guard let descriptor else {
            guard spec.symmetric else {
                throw .modelConfigurationInvalid(path: "zero_point", reason: "asymmetric INT4 requires a zero-point tensor")
            }
            return
        }
        let dtype = descriptor.dtype.uppercased()
        guard zeroPointDTypes.contains(dtype) else {
            throw .modelConfigurationInvalid(path: descriptor.name, reason: "unsupported zero-point dtype '\(descriptor.dtype)'")
        }
        let shape = descriptor.shape
        if shape.isEmpty || shape == [1] { return }
        guard shape.count == leading.count + 2, Array(shape.prefix(leading.count)) == leading else {
            throw .modelConfigurationInvalid(path: descriptor.name, reason: "zero-point shape \(shape) incompatible with leading \(leading)")
        }
        let (rows, cols) = (shape[leading.count], shape[leading.count + 1])
        if rows == outDim && (cols == numGroups || cols == 1) { return }
        if outDim.isMultiple(of: 8), rows == outDim / 8, cols == numGroups, packedWordDTypes.contains(dtype) { return }
        if numGroups.isMultiple(of: 8), rows == outDim, cols == numGroups / 8, packedWordDTypes.contains(dtype) { return }
        throw .modelConfigurationInvalid(path: descriptor.name, reason: "zero-point shape \(shape) incompatible with [\(outDim), \(numGroups)]")
    }
}

extension HYV4FlashINT4LayoutCore {
    private struct RowsDims {
        let rows: Int
        let inDim: Int
        let groupSize: Int
    }

    private struct RowsReferencePlan {
        let rows: Int
        let inDim: Int
        let packedIn: Int
        let groupSize: Int
        let numGroups: Int
        let totalOut: Int
        let spec: HYV4FlashINT4PackingSpec
    }

    public static func dequantizeStackedReference(
        packedWords: [UInt32],
        scales: [Float],
        zeroPoints: [Int32]? = nil,
        geometry: HYV4FlashStackedINT4Geometry,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec()
    ) throws(BasaltError) -> [Float] {
        let rows = try HFMultiBitUnpackCore.checkedProduct(geometry.numExperts, geometry.outDim, path: "stacked_ref")
        let dims = RowsDims(rows: rows, inDim: geometry.inDim, groupSize: geometry.groupSize)
        let plan = try validateRowsReference(
            packedCount: packedWords.count, scales: scales, zeroPointCount: zeroPoints?.count, dims: dims, spec: spec
        )
        return try runRowsReference(packedWords: packedWords, scales: scales, zeroPoints: zeroPoints, plan: plan)
    }

    public static func dequantizeMatrixReference(
        packedWords: [UInt32],
        scales: [Float],
        zeroPoints: [Int32]? = nil,
        geometry: HYV4FlashDFlyINT4Geometry,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec()
    ) throws(BasaltError) -> [Float] {
        let dims = RowsDims(rows: geometry.outDim, inDim: geometry.inDim, groupSize: geometry.groupSize)
        let plan = try validateRowsReference(
            packedCount: packedWords.count, scales: scales, zeroPointCount: zeroPoints?.count, dims: dims, spec: spec
        )
        return try runRowsReference(packedWords: packedWords, scales: scales, zeroPoints: zeroPoints, plan: plan)
    }

    private static func validateRowsReference(
        packedCount: Int,
        scales: [Float],
        zeroPointCount: Int?,
        dims: RowsDims,
        spec: HYV4FlashINT4PackingSpec
    ) throws(BasaltError) -> RowsReferencePlan {
        let packedIn = try HFMultiBitUnpackCore.packedLength(logicalLength: dims.inDim, bits: 4, path: "int4_ref")
        guard dims.rows > 0, dims.groupSize > 0, dims.inDim.isMultiple(of: dims.groupSize) else {
            throw .modelConfigurationInvalid(path: "int4_ref", reason: "invalid reference dimensions")
        }
        let numGroups = dims.inDim / dims.groupSize
        let expectedWords = try HFMultiBitUnpackCore.checkedProduct(dims.rows, packedIn, path: "int4_ref")
        let expectedScales = try HFMultiBitUnpackCore.checkedProduct(dims.rows, numGroups, path: "int4_ref")
        let totalOut = try HFMultiBitUnpackCore.checkedProduct(dims.rows, dims.inDim, path: "int4_ref")
        guard packedCount == expectedWords, scales.count == expectedScales else {
            throw .modelConfigurationInvalid(path: "int4_ref", reason: "reference counts mismatch [\(dims.rows), \(dims.inDim)]")
        }
        for s in scales where !s.isFinite {
            throw .modelConfigurationInvalid(path: "int4_ref", reason: "non-finite INT4 scale in reference input")
        }
        if let zeroPointCount,
           zeroPointCount != 1 && zeroPointCount != dims.rows && zeroPointCount != expectedScales {
            throw .modelConfigurationInvalid(path: "int4_ref", reason: "zeroPoint count \(zeroPointCount) incompatible")
        }
        return RowsReferencePlan(
            rows: dims.rows, inDim: dims.inDim, packedIn: packedIn, groupSize: dims.groupSize,
            numGroups: numGroups, totalOut: totalOut, spec: spec
        )
    }

    private static func runRowsReference(
        packedWords: [UInt32],
        scales: [Float],
        zeroPoints: [Int32]?,
        plan: RowsReferencePlan
    ) throws(BasaltError) -> [Float] {
        var out = [Float](repeating: 0, count: plan.totalOut)
        for row in 0 ..< plan.rows {
            for wordIdx in 0 ..< plan.packedIn {
                let nibbles = try HFMultiBitUnpackCore.unpackBlock(
                    [packedWords[row * plan.packedIn + wordIdx]], bits: 4, order: .sequential
                )
                for lane in 0 ..< 8 {
                    let col = wordIdx * 8 + lane
                    let group = col / plan.groupSize
                    let qVal = plan.spec.signedNibbles
                        ? Float(HFMultiBitUnpackCore.signExtend(nibbles[lane], bits: 4))
                        : Float(nibbles[lane])
                    let zp = resolveReferenceZeroPoint(zeroPoints, row: row, group: group, plan: plan)
                    out[row * plan.inDim + col] = (qVal - zp) * scales[row * plan.numGroups + group]
                }
            }
        }
        return out
    }

    private static func resolveReferenceZeroPoint(
        _ zeroPoints: [Int32]?,
        row: Int,
        group: Int,
        plan: RowsReferencePlan
    ) -> Float {
        guard let zeroPoints else {
            if plan.spec.signedNibbles || plan.spec.zeroPointSigned { return 0 }
            return Float(HFMultiBitUnpackCore.defaultUnsignedZeroPoint(for: 4))
        }
        let raw: Int32 = zeroPoints.count == 1 ? zeroPoints[0]
            : (zeroPoints.count == plan.rows ? zeroPoints[row] : zeroPoints[row * plan.numGroups + group])
        if plan.spec.zeroPointSigned && (0 ... 15).contains(raw) {
            return Float(HFMultiBitUnpackCore.signExtend(UInt8(raw), bits: 4))
        }
        return Float(raw)
    }
}
