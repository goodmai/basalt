import BasaltCore
import Foundation
import Testing

@Suite("CaleCartridgeAlgebraCore enforces canonical SHA-256 masks, algebraic composition, fail-closed validation, and bucket width re-bucketing (#1817)")
struct W44CaleCartridgeAlgebraTests {
    static let donorModel = "Qwen/Qwen3-30B-A3B"

    static func makeMask(
        parentModelId: String = W44CaleCartridgeAlgebraTests.donorModel,
        layerCount: Int = 2,
        expertCount: Int = 3,
        donorIntermediateSize: Int = 512,
        activeNeurons: [[[Int]]],
        priorityScores: [[[Double]]]? = nil
    ) throws -> CaleNeuronMask {
        try CaleNeuronMask(
            parentModelId: parentModelId,
            layerCount: layerCount,
            expertCount: expertCount,
            donorIntermediateSize: donorIntermediateSize,
            activeNeurons: activeNeurons,
            priorityScores: priorityScores
        )
    }

    @Test("CaleNeuronMask deduplicates, sorts, and computes identical canonical maskSHA256 regardless of input ordering")
    func maskSHA256CanonicalDeterminism() throws {
        let unsorted = try Self.makeMask(
            layerCount: 2,
            expertCount: 2,
            donorIntermediateSize: 64,
            activeNeurons: [[[9, 2, 9, 5, 2], []], [[63, 0, 12, 0], [7, 3, 7]]],
            priorityScores: [[[0.4, 0.9, 0.8, 0.5, 0.2], []], [[0.7, 0.1, 0.6, 0.3], [0.2, 0.9, 0.5]]]
        )
        let sorted = try Self.makeMask(
            layerCount: 2,
            expertCount: 2,
            donorIntermediateSize: 64,
            activeNeurons: [[[2, 5, 9], []], [[0, 12, 63], [3, 7]]],
            priorityScores: [[[0.9, 0.5, 0.8], []], [[0.3, 0.6, 0.7], [0.9, 0.5]]]
        )
        #expect(unsorted.activeNeurons == sorted.activeNeurons)
        #expect(unsorted.priorityScores == sorted.priorityScores)
        #expect(unsorted.maskSHA256 == sorted.maskSHA256)
        #expect(unsorted.maskSHA256.count == 64)
        #expect(unsorted.maskSHA256.unicodeScalars.allSatisfy { ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f") })
        let shifted = try Self.makeMask(
            layerCount: 2,
            expertCount: 2,
            donorIntermediateSize: 64,
            activeNeurons: [[[2, 5], [9]], [[0, 12, 63], [3, 7]]]
        )
        #expect(shifted.maskSHA256 != sorted.maskSHA256)
        let otherParent = try Self.makeMask(
            parentModelId: "Qwen/Qwen3-235B-A22B",
            layerCount: 2,
            expertCount: 2,
            donorIntermediateSize: 64,
            activeNeurons: sorted.activeNeurons
        )
        #expect(otherParent.maskSHA256 != sorted.maskSHA256)
    }

    @Test("Union and intersect are strictly commutative and associative with exact overlap and Jaccard statistics")
    func unionAndIntersectCommutativityAndAssociativity() throws {
        let math = try Self.makeMask(
            layerCount: 2,
            expertCount: 3,
            donorIntermediateSize: 512,
            activeNeurons: [[[1, 4, 8, 12], [2, 6], []], [[10, 20, 30], [5], [100, 200]]],
            priorityScores: [[[0.8, 0.5, 0.9, 0.4], [0.7, 0.3], []], [[0.6, 0.2, 0.9], [0.5], [0.4, 0.8]]]
        )
        let python = try Self.makeMask(
            layerCount: 2,
            expertCount: 3,
            donorIntermediateSize: 512,
            activeNeurons: [[[4, 8, 16], [6, 18, 24], [3, 9]], [[20, 40], [], [200, 300]]],
            priorityScores: [[[0.7, 0.6, 0.9], [0.8, 0.4, 0.5], [0.9, 0.3]], [[0.8, 0.5], [], [0.7, 0.6]]]
        )
        let sci = try Self.makeMask(
            layerCount: 2,
            expertCount: 3,
            donorIntermediateSize: 512,
            activeNeurons: [[[8, 32], [6], [9]], [[20, 50], [5], [200]]]
        )
        let unionMP = try CaleCartridgeAlgebraCore.compose(lhs: math, rhs: python, operation: .union)
        let unionPM = try CaleCartridgeAlgebraCore.compose(lhs: python, rhs: math, operation: .union)
        #expect(CaleAlgebraOperation.union.isCommutative)
        #expect(unionMP.mask == unionPM.mask)
        #expect(unionMP.maskSHA256 == unionPM.maskSHA256)
        #expect(unionMP.overlapNeurons == 5)
        #expect(unionMP.mask.totalActiveNeurons == math.totalActiveNeurons + python.totalActiveNeurons - 5)
        #expect(abs(unionMP.jaccardSimilarity - (5.0 / 19.0)) < 1e-12)

        let interMP = try CaleCartridgeAlgebraCore.compose(lhs: math, rhs: python, operation: .intersect)
        let interPM = try CaleCartridgeAlgebraCore.compose(lhs: python, rhs: math, operation: .intersect)
        #expect(CaleAlgebraOperation.intersect.isCommutative)
        #expect(interMP.mask == interPM.mask)
        #expect(interMP.maskSHA256 == interPM.maskSHA256)
        #expect(interMP.mask.activeNeurons == [[[4, 8], [6], []], [[20], [], [200]]])

        let assocLeft = try CaleCartridgeAlgebraCore.compose(lhs: unionMP.mask, rhs: sci, operation: .union)
        let unionPS = try CaleCartridgeAlgebraCore.compose(lhs: python, rhs: sci, operation: .union)
        let assocRight = try CaleCartridgeAlgebraCore.compose(lhs: math, rhs: unionPS.mask, operation: .union)
        #expect(assocLeft.maskSHA256 == assocRight.maskSHA256)
    }

    @Test("Difference subtracts rhs circuit from lhs and satisfies partition identity with intersect and union")
    func differenceAndAlgebraicIdentities() throws {
        let math = try Self.makeMask(
            layerCount: 1,
            expertCount: 3,
            donorIntermediateSize: 128,
            activeNeurons: [[[1, 2, 3, 4], [10, 20], [50]]],
            priorityScores: [[[0.9, 0.8, 0.7, 0.6], [0.5, 0.4], [0.3]]]
        )
        let python = try Self.makeMask(
            layerCount: 1,
            expertCount: 3,
            donorIntermediateSize: 128,
            activeNeurons: [[[2, 4, 6], [20, 30], [50]]]
        )
        let diffMP = try CaleCartridgeAlgebraCore.compose(lhs: math, rhs: python, operation: .difference)
        let diffPM = try CaleCartridgeAlgebraCore.compose(lhs: python, rhs: math, operation: .difference)
        #expect(!CaleAlgebraOperation.difference.isCommutative)
        #expect(diffMP.mask.activeNeurons == [[[1, 3], [10], []]])
        #expect(diffMP.mask.priorityScores == [[[0.9, 0.7], [0.5], []]])
        #expect(diffPM.mask.activeNeurons == [[[6], [30], []]])
        #expect(diffMP.maskSHA256 != diffPM.maskSHA256)

        let shared = try CaleCartridgeAlgebraCore.compose(lhs: math, rhs: python, operation: .intersect)
        let reconstructed = try CaleCartridgeAlgebraCore.compose(lhs: diffMP.mask, rhs: shared.mask, operation: .union)
        #expect(reconstructed.maskSHA256 == math.maskSHA256)
        let selfDiff = try CaleCartridgeAlgebraCore.compose(lhs: math, rhs: math, operation: .difference)
        #expect(selfDiff.mask.totalActiveNeurons == 0)
        #expect(selfDiff.deletedPct == 100.0)
    }
}

extension W44CaleCartridgeAlgebraTests {
    @Test("Weighted union enforces top-K cap, preserves floorPerExpert neurons, respects asymmetric weights, and rejects infeasible floor")
    func weightedUnionPriorityAndFloorPreservation() throws {
        let lhs = try Self.makeMask(
            layerCount: 1,
            expertCount: 3,
            donorIntermediateSize: 64,
            activeNeurons: [[[0, 1, 2], [10, 11], []]],
            priorityScores: [[[0.9, 0.2, 0.1], [0.3, 0.1], []]]
        )
        let rhs = try Self.makeMask(
            layerCount: 1,
            expertCount: 3,
            donorIntermediateSize: 64,
            activeNeurons: [[[1, 3], [12], [20]]],
            priorityScores: [[[0.8, 0.95], [0.25], [0.05]]]
        )
        let limit = CaleWeightedUnionLimit(maxTotalNeurons: 5, floorPerExpert: 1, maxPerExpert: 3, lhsWeight: 1.0, rhsWeight: 1.0)
        let composed = try CaleCartridgeAlgebraCore.compose(lhs: lhs, rhs: rhs, operation: .weightedUnion, weightedLimit: limit)
        #expect(composed.mask.totalActiveNeurons == 5)
        #expect(composed.mask.activeNeurons[0][0] == [0, 1, 3])
        #expect(composed.mask.activeNeurons[0][1] == [10])
        #expect(composed.mask.activeNeurons[0][2] == [20])

        let reversed = try CaleCartridgeAlgebraCore.compose(lhs: rhs, rhs: lhs, operation: .weightedUnion, weightedLimit: limit)
        #expect(composed.mask == reversed.mask)
        #expect(composed.maskSHA256 == reversed.maskSHA256)

        let unscoredA = try Self.makeMask(layerCount: 1, expertCount: 2, donorIntermediateSize: 32, activeNeurons: [[[0, 1], [2]]])
        let unscoredB = try Self.makeMask(layerCount: 1, expertCount: 2, donorIntermediateSize: 32, activeNeurons: [[[1, 3], [4]]])
        let biasedLimit = CaleWeightedUnionLimit(maxTotalNeurons: 3, floorPerExpert: 1, lhsWeight: 3.0, rhsWeight: 1.0)
        let biased = try CaleCartridgeAlgebraCore.compose(lhs: unscoredA, rhs: unscoredB, operation: .weightedUnion, weightedLimit: biasedLimit)
        #expect(biased.mask.activeNeurons == [[[0, 1], [2]]])

        let infeasible = CaleWeightedUnionLimit(maxTotalNeurons: 2, floorPerExpert: 1)
        #expect {
            _ = try CaleCartridgeAlgebraCore.compose(lhs: lhs, rhs: rhs, operation: .weightedUnion, weightedLimit: infeasible)
        } throws: { error in
            guard case CaleAlgebraError.invalidWeightedLimit = error else { return false }
            return true
        }
    }

    @Test(
        "Incompatible parentModelId, layerCount, expertCount, or donorIntermediateSize fail closed across all operations",
        arguments: CaleAlgebraOperation.allCases
    )
    func incompatibleParentFailClosedRejection(operation: CaleAlgebraOperation) throws {
        let base = try Self.makeMask(layerCount: 2, expertCount: 2, donorIntermediateSize: 128, activeNeurons: [[[0, 1], [2]], [[3], [4]]])
        let candidates = [
            try Self.makeMask(parentModelId: "Different/Model-30B", layerCount: 2, expertCount: 2, donorIntermediateSize: 128, activeNeurons: [[[0, 1], [2]], [[3], [4]]]),
            try Self.makeMask(layerCount: 1, expertCount: 2, donorIntermediateSize: 128, activeNeurons: [[[0, 1], [2]]]),
            try Self.makeMask(layerCount: 2, expertCount: 1, donorIntermediateSize: 128, activeNeurons: [[[0, 1]], [[3]]]),
            try Self.makeMask(layerCount: 2, expertCount: 2, donorIntermediateSize: 256, activeNeurons: [[[0, 1], [2]], [[3], [4]]]),
        ]
        let limit = operation == .weightedUnion ? CaleWeightedUnionLimit(maxTotalNeurons: 10) : nil
        for candidate in candidates {
            #expect {
                _ = try CaleCartridgeAlgebraCore.compose(lhs: base, rhs: candidate, operation: operation, weightedLimit: limit)
            } throws: { error in
                guard case CaleAlgebraError.incompatibleMasks = error else { return false }
                return true
            }
        }
    }

    @Test("Re-bucketing into [64, 192, 512] assigns tightest bucket widths, marks empty experts remap = -1, and computes exact deletedPct and paddingOverheadPct")
    func rebucketIntoStandardWidthsWithEmptyExperts() throws {
        let mask = try Self.makeMask(
            layerCount: 2,
            expertCount: 4,
            donorIntermediateSize: 1_000,
            activeNeurons: [
                [[], Array(0 ..< 64), Array(0 ..< 65), Array(0 ..< 192)],
                [Array(0 ..< 193), [], Array(0 ..< 512), Array(0 ..< 1)],
            ]
        )
        let plan = try CaleCartridgeAlgebraCore.rebucket(mask: mask, allowedWidths: [512, 64, 192, 64])
        #expect(plan.allowedWidths == [64, 192, 512])
        #expect(plan.expertRemap == [[-1, 0, 0, 1], [0, -1, 1, 0]])
        #expect(plan.assignedWidths == [[0, 64, 192, 192], [512, 0, 512, 64]])
        #expect(plan.bucketIndices == [[-1, 0, 1, 1], [2, -1, 2, 0]])
        #expect(plan.bucketCounts == [64: 2, 192: 2, 512: 2])
        #expect(plan.emptyExpertCount == 2)
        #expect(plan.activeExpertCount == 6)
        #expect(plan.experts(inLayer: 0, bucketWidth: 192) == [2, 3])
        #expect(plan.experts(inLayer: 1, bucketWidth: 512) == [0, 2])

        let expectedActive = 64 + 65 + 192 + 193 + 512 + 1
        let expectedAllocated = 64 + 192 + 192 + 512 + 512 + 64
        let expectedDonor = 2 * 4 * 1_000
        let expectedDeletedPct = Double(expectedDonor - expectedActive) / Double(expectedDonor) * 100.0
        let expectedPaddingPct = Double(expectedAllocated - expectedActive) / Double(expectedActive) * 100.0
        #expect(plan.totalDonorNeurons == expectedDonor)
        #expect(plan.totalActiveNeurons == expectedActive)
        #expect(plan.totalAllocatedNeurons == expectedAllocated)
        #expect(plan.totalPaddingNeurons == expectedAllocated - expectedActive)
        #expect(abs(plan.deletedPct - expectedDeletedPct) < 1e-12)
        #expect(abs(plan.paddingOverheadPct - expectedPaddingPct) < 1e-12)
        #expect(abs(plan.deletedPct - mask.deletedPct) < 1e-12)
    }
}

extension W44CaleCartridgeAlgebraTests {
    @Test("Re-bucketing handles exact-fit zero padding, all-empty 100% deletion, bucket overflow, and invalid widths")
    func rebucketEdgeCasesAndExactDeletedPctArithmetic() throws {
        let exactFit = try Self.makeMask(
            layerCount: 1,
            expertCount: 4,
            donorIntermediateSize: 512,
            activeNeurons: [[Array(0 ..< 64), Array(0 ..< 192), Array(0 ..< 512), []]]
        )
        let exactPlan = try CaleCartridgeAlgebraCore.rebucket(mask: exactFit, allowedWidths: [64, 192, 512])
        #expect(exactPlan.totalPaddingNeurons == 0)
        #expect(exactPlan.paddingOverheadPct == 0.0)
        #expect(exactPlan.deletedPct == 62.5)
        #expect(exactPlan.expertRemap == [[0, 0, 0, -1]])

        let allEmpty = try Self.makeMask(layerCount: 1, expertCount: 2, donorIntermediateSize: 256, activeNeurons: [[[], []]])
        let emptyPlan = try CaleCartridgeAlgebraCore.rebucket(mask: allEmpty, allowedWidths: [64, 192, 512])
        #expect(emptyPlan.expertRemap == [[-1, -1]])
        #expect(emptyPlan.totalAllocatedNeurons == 0)
        #expect(emptyPlan.deletedPct == 100.0)
        #expect(emptyPlan.paddingOverheadPct == 0.0)

        let overflow = try Self.makeMask(layerCount: 1, expertCount: 1, donorIntermediateSize: 600, activeNeurons: [[Array(0 ..< 513)]])
        #expect(throws: CaleAlgebraError.activeCountExceedsMaxBucket(layer: 0, expert: 0, activeCount: 513, maxWidth: 512)) {
            _ = try CaleCartridgeAlgebraCore.rebucket(mask: overflow, allowedWidths: [64, 192, 512])
        }
        #expect {
            _ = try CaleCartridgeAlgebraCore.rebucket(mask: allEmpty, allowedWidths: [])
        } throws: { error in
            guard case CaleAlgebraError.invalidAllowedWidths = error else { return false }
            return true
        }
        #expect {
            _ = try CaleCartridgeAlgebraCore.rebucket(mask: allEmpty, allowedWidths: [0, 64])
        } throws: { error in
            guard case CaleAlgebraError.invalidAllowedWidths = error else { return false }
            return true
        }
    }

    @Test("Mask constructor rejects out-of-bounds indices, invalid headers, and non-finite or negative scores")
    func maskConstructorFailClosedValidation() throws {
        #expect(throws: CaleAlgebraError.neuronIndexOutOfBounds(layer: 0, expert: 1, index: 64, upperBound: 64)) {
            _ = try Self.makeMask(layerCount: 1, expertCount: 2, donorIntermediateSize: 64, activeNeurons: [[[0], [64]]])
        }
        #expect(throws: CaleAlgebraError.neuronIndexOutOfBounds(layer: 0, expert: 0, index: -1, upperBound: 64)) {
            _ = try Self.makeMask(layerCount: 1, expertCount: 1, donorIntermediateSize: 64, activeNeurons: [[[-1]]])
        }
        #expect {
            _ = try Self.makeMask(parentModelId: "  ", layerCount: 1, expertCount: 1, donorIntermediateSize: 64, activeNeurons: [[[0]]])
        } throws: { error in
            guard case CaleAlgebraError.invalidHeader = error else { return false }
            return true
        }
        #expect {
            _ = try Self.makeMask(layerCount: 1, expertCount: 1, donorIntermediateSize: 64, activeNeurons: [[[0]]], priorityScores: [[[Double.nan]]])
        } throws: { error in
            guard case CaleAlgebraError.invalidPriorityScores = error else { return false }
            return true
        }
        #expect {
            _ = try Self.makeMask(layerCount: 1, expertCount: 1, donorIntermediateSize: 64, activeNeurons: [[[0]]], priorityScores: [[[-0.5]]])
        } throws: { error in
            guard case CaleAlgebraError.invalidPriorityScores = error else { return false }
            return true
        }
        #expect(CaleAlgebraError.invalidHeader("bad").asBasaltError.httpStatus == 400)
    }

    @Test("Compose-and-rebucket round-trips through Codable while tampered mask_sha256 and misplaced weightedLimit fail closed")
    func codableRoundTripAndIntegrityGuards() throws {
        let math = try Self.makeMask(layerCount: 1, expertCount: 2, donorIntermediateSize: 256, activeNeurons: [[[1, 2], []]])
        let python = try Self.makeMask(layerCount: 1, expertCount: 2, donorIntermediateSize: 256, activeNeurons: [[[2, 3], [4]]])
        let composed = try CaleCartridgeAlgebraCore.composeAndRebucket(lhs: math, rhs: python, operation: .union, allowedWidths: [64, 192, 512])
        let encoded = try JSONEncoder().encode(composed)
        let decoded = try JSONDecoder().decode(CaleCompositeCartridgeResult.self, from: encoded)
        #expect(decoded == composed)
        #expect(decoded.rebucketPlan?.assignedWidths == [[64, 64]])
        let coreEncoded = try JSONEncoder().encode(CaleCartridgeAlgebraCore())
        #expect(try JSONDecoder().decode(CaleCartridgeAlgebraCore.self, from: coreEncoded) == CaleCartridgeAlgebraCore())

        let maskJSON = try JSONEncoder().encode(math)
        let tamperedText = try #require(String(data: maskJSON, encoding: .utf8))
            .replacingOccurrences(of: math.maskSHA256, with: String(repeating: "0", count: 64))
        #expect {
            _ = try JSONDecoder().decode(CaleNeuronMask.self, from: Data(tamperedText.utf8))
        } throws: { error in
            guard case CaleAlgebraError.invalidMaskShape = error else { return false }
            return true
        }
        #expect {
            _ = try CaleCartridgeAlgebraCore.compose(lhs: math, rhs: python, operation: .union, weightedLimit: CaleWeightedUnionLimit(maxTotalNeurons: 5))
        } throws: { error in
            guard case CaleAlgebraError.invalidWeightedLimit = error else { return false }
            return true
        }
    }
}

extension W44CaleCartridgeAlgebraTests {
    @Test("Reject overflowing allocation in a layer and across layers", arguments: [1, 2])
    func oversizedBucketAllocation(layerCount: Int) throws {
        let row = Array(repeating: [0], count: 2 / layerCount)
        let mask = try Self.makeMask(
            layerCount: layerCount,
            expertCount: row.count,
            donorIntermediateSize: 1,
            activeNeurons: Array(repeating: row, count: layerCount)
        )
        #expect(throws: CaleAlgebraError.self) {
            _ = try CaleCartridgeAlgebraCore.rebucket(mask: mask, allowedWidths: [.max])
        }
    }

    @Test("Every packed slot maps back to the donor in its own bucket")
    func interleavedBucketRoutes() throws {
        let mask = try Self.makeMask(
            layerCount: 1, expertCount: 5, activeNeurons: [[[1, 2], [3], [], [4], [5, 6]]]
        )
        let plan = try CaleCartridgeAlgebraCore.rebucket(mask: mask, allowedWidths: [2, 1, 2])
        let remap = try #require(plan.expertRemap.first)
        try #require(remap.count == mask.expertCount)
        #expect(remap == [0, 0, -1, 1, 1])
        for width in plan.allowedWidths {
            let donors = plan.experts(inLayer: 0, bucketWidth: width)
            #expect(donors.map { remap[$0] } == Array(donors.indices))
        }
    }
}
