import Foundation

package struct GGUFMoEKernelSpec: Sendable, Equatable {
    package let type: GGMLType
    package let blockElements: Int
    package let blockBytes: Int
    package let subBlocksPerBlock: Int

    package static let supportedTypes: [GGMLType] = [.q4K, .q5K, .q6K, .iq4XS]

    package static func spec(for type: GGMLType) -> GGUFMoEKernelSpec? {
        switch type {
        case .q4K: GGUFMoEKernelSpec(type: .q4K, blockElements: 256, blockBytes: 144, subBlocksPerBlock: 8)
        case .q5K: GGUFMoEKernelSpec(type: .q5K, blockElements: 256, blockBytes: 176, subBlocksPerBlock: 8)
        case .q6K: GGUFMoEKernelSpec(type: .q6K, blockElements: 256, blockBytes: 210, subBlocksPerBlock: 8)
        case .iq4XS: GGUFMoEKernelSpec(type: .iq4XS, blockElements: 256, blockBytes: 136, subBlocksPerBlock: 8)
        default: nil
        }
    }
}

package struct GGUFMoELaunchPlan: Sendable, Equatable {
    package let spec: GGUFMoEKernelSpec
    package let experts: Int
    package let outFeatures: Int
    package let inFeatures: Int
    package let rowBytes: UInt64
    package let expertBytes: UInt64
    package let totalWeightBytes: UInt64
    package let blocksPerRow: Int
    package let subBlocksPerRow: Int
}

package struct GGUFMoERouting: Sendable, Equatable {
    package let expertInds: [Int]
    package let rows: Int
    package let topK: Int
    package let xPerSlot: Bool

    package init(expertInds: [Int], rows: Int, topK: Int, xPerSlot: Bool = false) {
        self.expertInds = expertInds
        self.rows = rows
        self.topK = topK
        self.xPerSlot = xPerSlot
    }
}

package enum GGUFMoEValidationError: Error, Sendable, Equatable {
    case unsupportedType(GGMLType)
    case invalidDimensions
    case unalignedColumns(columns: Int, blockElements: Int)
    case weightByteOverflow
    case weightByteMismatch(expected: UInt64, actual: UInt64)
    case offsetOutOfBounds(offset: UInt64, total: UInt64)
    case invalidRoutingShape(expected: Int, actual: Int)
    case expertIndexOutOfRange(index: Int, experts: Int)
}

package enum GGUFMoEKernelSpecCore {
    package static func validateWeights(
        type: GGMLType,
        experts: Int,
        outFeatures: Int,
        inFeatures: Int,
        actualWeightBytes: UInt64
    ) throws(GGUFMoEValidationError) -> GGUFMoELaunchPlan {
        guard let spec = GGUFMoEKernelSpec.spec(for: type) else {
            throw .unsupportedType(type)
        }
        guard experts > 0, outFeatures > 0, inFeatures > 0 else {
            throw .invalidDimensions
        }
        guard inFeatures.isMultiple(of: spec.blockElements) else {
            throw .unalignedColumns(columns: inFeatures, blockElements: spec.blockElements)
        }
        let blocksPerRow = inFeatures / spec.blockElements
        let subBlocksPerRow = blocksPerRow * spec.subBlocksPerBlock
        let rowMul = UInt64(blocksPerRow).multipliedReportingOverflow(by: UInt64(spec.blockBytes))
        guard !rowMul.overflow else { throw .weightByteOverflow }
        let expMul = UInt64(outFeatures).multipliedReportingOverflow(by: rowMul.partialValue)
        guard !expMul.overflow else { throw .weightByteOverflow }
        let totMul = UInt64(experts).multipliedReportingOverflow(by: expMul.partialValue)
        guard !totMul.overflow else { throw .weightByteOverflow }
        guard totMul.partialValue == actualWeightBytes else {
            throw .weightByteMismatch(expected: totMul.partialValue, actual: actualWeightBytes)
        }
        return GGUFMoELaunchPlan(
            spec: spec,
            experts: experts,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            rowBytes: rowMul.partialValue,
            expertBytes: expMul.partialValue,
            totalWeightBytes: totMul.partialValue,
            blocksPerRow: blocksPerRow,
            subBlocksPerRow: subBlocksPerRow
        )
    }

    package static func validateOffset(
        plan: GGUFMoELaunchPlan,
        expert: Int,
        row: Int,
        block: Int
    ) throws(GGUFMoEValidationError) -> UInt64 {
        guard expert >= 0, expert < plan.experts else {
            throw .expertIndexOutOfRange(index: expert, experts: plan.experts)
        }
        guard row >= 0, row < plan.outFeatures, block >= 0, block < plan.blocksPerRow else {
            throw .invalidDimensions
        }
        let ePart = UInt64(expert).multipliedReportingOverflow(by: plan.expertBytes)
        let rPart = UInt64(row).multipliedReportingOverflow(by: plan.rowBytes)
        let bPart = UInt64(block).multipliedReportingOverflow(by: UInt64(plan.spec.blockBytes))
        guard !ePart.overflow, !rPart.overflow, !bPart.overflow else {
            throw .weightByteOverflow
        }
        let er = ePart.partialValue.addingReportingOverflow(rPart.partialValue)
        guard !er.overflow else { throw .weightByteOverflow }
        let total = er.partialValue.addingReportingOverflow(bPart.partialValue)
        guard !total.overflow else { throw .weightByteOverflow }
        let end = total.partialValue.addingReportingOverflow(UInt64(plan.spec.blockBytes))
        guard !end.overflow, end.partialValue <= plan.totalWeightBytes else {
            throw .offsetOutOfBounds(offset: total.partialValue, total: plan.totalWeightBytes)
        }
        return total.partialValue
    }

    package static func moeSwitchGEMM(
        x: [Float],
        weights: [UInt8],
        routing: GGUFMoERouting,
        plan: GGUFMoELaunchPlan
    ) throws(GGUFMoEValidationError) -> [Float] {
        guard routing.rows > 0, routing.topK > 0 else { throw .invalidDimensions }
        let totalSlots = routing.rows * routing.topK
        guard routing.expertInds.count == totalSlots else {
            throw .invalidRoutingShape(expected: totalSlots, actual: routing.expertInds.count)
        }
        let expectedXCount = (routing.xPerSlot ? totalSlots : routing.rows) * plan.inFeatures
        guard x.count == expectedXCount else {
            throw .invalidRoutingShape(expected: expectedXCount, actual: x.count)
        }
        guard UInt64(weights.count) == plan.totalWeightBytes else {
            throw .weightByteMismatch(expected: plan.totalWeightBytes, actual: UInt64(weights.count))
        }
        var decoded: [Int: [Float]] = [:]
        var out = [Float](repeating: 0, count: totalSlots * plan.outFeatures)
        let countPerExpert = plan.outFeatures * plan.inFeatures
        for slot in 0 ..< totalSlots {
            let expert = routing.expertInds[slot]
            guard expert >= 0, expert < plan.experts else {
                throw .expertIndexOutOfRange(index: expert, experts: plan.experts)
            }
            let matrix = dequantizedExpert(expert, weights: weights, plan: plan, cache: &decoded, count: countPerExpert)
            let xBase = (routing.xPerSlot ? slot : slot / routing.topK) * plan.inFeatures
            let outBase = slot * plan.outFeatures
            for row in 0 ..< plan.outFeatures {
                let wBase = row * plan.inFeatures
                var acc: Float = 0
                for col in 0 ..< plan.inFeatures {
                    acc += matrix[wBase + col] * x[xBase + col]
                }
                out[outBase + row] = acc
            }
        }
        return out
    }

    private static func dequantizedExpert(
        _ expert: Int,
        weights: [UInt8],
        plan: GGUFMoELaunchPlan,
        cache: inout [Int: [Float]],
        count: Int
    ) -> [Float] {
        if let existing = cache[expert] { return existing }
        let start = Int(UInt64(expert) * plan.expertBytes)
        let end = start + Int(plan.expertBytes)
        let raw = weights.span.bytes.extracting(start ..< end)
        let floats = GGUFDequant.floats(raw, type: plan.spec.type, count: count)
        cache[expert] = floats
        return floats
    }
}
