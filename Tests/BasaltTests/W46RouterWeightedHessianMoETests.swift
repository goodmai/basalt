import BasaltCore
import Foundation
import Testing

@Suite("W46RouterWeightedHessianMoETests")
struct W46RouterWeightedHessianMoETests {
    @Test("Weighted sensitivity computes exact product and sanitizes non-finite or negative values")
    func sensitivityFormulaAndSanitization() {
        let valid = MoEExpertSensitivityInput(
            layerIndex: 2, expertIndex: 7, parameterCount: 1_048_576,
            routerActivationProb: 0.25, meanRouterGateSquared: 0.4, hessianTrace: 120.0
        )
        #expect(abs(valid.weightedSensitivity - 12.0) < 1e-12)
        #expect(abs(RouterWeightedHessianMoEAllocator.distortion(sensitivity: 12.0, bits: 2) - 0.75) < 1e-12)
        #expect(abs(RouterWeightedHessianMoEAllocator.distortion(sensitivity: 12.0, bits: 3) - 0.1875) < 1e-12)

        let badInputs: [MoEExpertSensitivityInput] = [
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 0, parameterCount: 64, routerActivationProb: .nan, meanRouterGateSquared: 1.0, hessianTrace: 1.0),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 1, parameterCount: 64, routerActivationProb: .infinity, meanRouterGateSquared: 1.0, hessianTrace: 1.0),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 2, parameterCount: 64, routerActivationProb: 0.5, meanRouterGateSquared: -.infinity, hessianTrace: 1.0),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 3, parameterCount: 64, routerActivationProb: 0.5, meanRouterGateSquared: 1.0, hessianTrace: .nan),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 4, parameterCount: 64, routerActivationProb: -0.2, meanRouterGateSquared: 1.0, hessianTrace: 5.0),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 5, parameterCount: 64, routerActivationProb: 0.5, meanRouterGateSquared: -0.1, hessianTrace: 5.0),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 6, parameterCount: 64, routerActivationProb: 0.5, meanRouterGateSquared: 0.5, hessianTrace: -3.0),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 7, parameterCount: 64, routerActivationProb: 1e200, meanRouterGateSquared: 1e200, hessianTrace: 10.0)
        ]
        for input in badInputs {
            #expect(RouterWeightedHessianMoEAllocator.sensitivity(for: input) == 0.0)
        }
    }

    @Test("High-router-traffic experts strictly receive higher bitwidths than cold experts under 2.8 bpp budget")
    func hotExpertsStrictlyBeatColdExpertsAt2p8Bpp() throws {
        let experts = Self.makeHotColdMoE(layers: 16, routedPerLayer: 16, hotCount: 3)
        let plan = try RouterWeightedHessianMoEAllocator.allocate(
            experts: experts,
            config: RouterWeightedHessianMoEConfig(targetAverageBits: 2.8)
        )
        #expect(plan.totalBytes <= plan.budgetBytes)
        #expect(plan.effectiveAverageBits <= 2.8 + 1e-9)
        #expect(plan.budgetUtilization > 0.90)
        #expect(plan.budgetUtilization <= 1.0)
        #expect(plan.estimatedDistortionReductionRatio > 0.50)
        #expect(plan.bitwidthHistogram.values.reduce(0, +) == experts.count)

        let interiorHot = plan.allocations.filter { !$0.isSharedExpert && !$0.isBoundaryProtected && $0.expertIndex <= 3 }
        let interiorCold = plan.allocations.filter { !$0.isSharedExpert && !$0.isBoundaryProtected && $0.expertIndex > 3 }
        let minHotBits = try #require(interiorHot.map(\.allocatedBits).min())
        let maxColdBits = try #require(interiorCold.map(\.allocatedBits).max())
        #expect(minHotBits > maxColdBits)
    }

    @Test("Shared experts and first/last layers keep floor protection even when sensitivity is negligible")
    func sharedAndBoundaryFloorProtection() throws {
        let experts = Self.makeColdProtectedMoE(layers: 10, routedPerLayer: 15)
        let config = RouterWeightedHessianMoEConfig(targetAverageBits: 3.0, sharedExpertMinBits: 4, protectBoundaryLayers: true)
        let plan = try RouterWeightedHessianMoEAllocator.allocate(experts: experts, config: config)
        #expect(plan.totalBytes <= plan.budgetBytes)
        for alloc in plan.allocations {
            if alloc.isSharedExpert {
                #expect(alloc.allocatedBits >= 4)
                #expect(alloc.floorBits >= 4)
            }
            if alloc.layerIndex == 0 || alloc.layerIndex == 9 {
                #expect(alloc.isBoundaryProtected)
                #expect(alloc.allocatedBits >= 4)
            } else {
                #expect(!alloc.isBoundaryProtected)
            }
        }
        let customConfig = RouterWeightedHessianMoEConfig(
            targetAverageBits: 4.5, candidateBits: [2, 3, 6, 8], sharedExpertMinBits: 4, protectBoundaryLayers: false
        )
        let customPlan = try RouterWeightedHessianMoEAllocator.allocate(experts: experts, config: customConfig)
        for alloc in customPlan.allocations where alloc.isSharedExpert {
            #expect(alloc.allocatedBits >= 6)
            #expect(alloc.floorBits == 6)
        }
        let coldBoundary = try #require(customPlan.allocation(layerIndex: 0, expertIndex: 1))
        #expect(!coldBoundary.isBoundaryProtected)
        #expect(coldBoundary.allocatedBits == 2)
    }

    @Test("Large-scale 512 experts x 41 layers (20,992 experts) satisfies exact 64-bit UInt64 byte budget without overflow")
    func largeScaleHy41Flash512Experts41Layers() throws {
        let experts = Self.makeLargeScaleMoE(layers: 41, expertsPerLayer: 512, paramsPerExpert: 10_000_000)
        let plan = try RouterWeightedHessianMoEAllocator.allocate(
            experts: experts,
            config: RouterWeightedHessianMoEConfig(targetAverageBits: 2.8)
        )
        #expect(plan.allocations.count == 20_992)
        #expect(plan.totalParameters == 209_920_000_000)
        #expect(plan.budgetBytes == 73_472_000_000)
        #expect(plan.totalBytes > UInt64(UInt32.max))
        #expect(plan.totalBytes <= plan.budgetBytes)
        #expect(plan.remainingBytes == plan.budgetBytes - plan.totalBytes)
        #expect(plan.effectiveAverageBits <= 2.8 + 1e-9)
        #expect(plan.effectiveAverageBits > 2.75)
        #expect(plan.bitwidthHistogram.values.reduce(0, +) == 20_992)

        let sharedMid = try #require(plan.allocation(layerIndex: 20, expertIndex: 0))
        let hotMid = try #require(plan.allocation(layerIndex: 20, expertIndex: 1))
        let coldMid = try #require(plan.allocation(layerIndex: 20, expertIndex: 511))
        let firstCold = try #require(plan.allocation(layerIndex: 0, expertIndex: 511))
        let lastCold = try #require(plan.allocation(layerIndex: 40, expertIndex: 511))
        #expect(sharedMid.allocatedBits >= 4)
        #expect(firstCold.allocatedBits >= 4)
        #expect(lastCold.allocatedBits >= 4)
        #expect(hotMid.allocatedBits > coldMid.allocatedBits)
    }
}

extension W46RouterWeightedHessianMoETests {
    @Test("Deterministic tie-breaking prioritizes lowest (layerIndex, expertIndex) identically across input permutations")
    func deterministicTieBreakingAcrossPermutations() throws {
        let canonical = Self.makeUniformExperts(layers: 3, expertsPerLayer: 4, params: 1_024)
        let reversed = Array(canonical.reversed())
        let interleaved = [5, 0, 11, 2, 7, 1, 9, 4, 10, 3, 8, 6].map { canonical[$0] }
        let b2 = try RouterWeightedHessianMoEAllocator.effectiveBytes(
            parameterCount: 1_024, bits: 2, groupSize: 128, groupScaleOverheadBits: 32
        )
        let b3 = try RouterWeightedHessianMoEAllocator.effectiveBytes(
            parameterCount: 1_024, bits: 3, groupSize: 128, groupScaleOverheadBits: 32
        )
        let exactBudget = b2 * 12 + (b3 - b2) * 5
        let config = RouterWeightedHessianMoEConfig(targetAverageBits: 2.8, protectBoundaryLayers: false)
            .withExplicitBudgetBytes(exactBudget)
        let planA = try RouterWeightedHessianMoEAllocator.allocate(experts: canonical, config: config)
        let planB = try RouterWeightedHessianMoEAllocator.allocate(experts: reversed, config: config)
        let planC = try RouterWeightedHessianMoEAllocator.allocate(experts: interleaved, config: config)
        #expect(planA == planB)
        #expect(planA == planC)
        #expect(planA.totalBytes == exactBudget)

        let upgraded = planA.allocations.filter { $0.allocatedBits == 3 }.map { ($0.layerIndex, $0.expertIndex) }
        #expect(upgraded.count == 5)
        #expect(upgraded[0] == (0, 0))
        #expect(upgraded[1] == (0, 1))
        #expect(upgraded[2] == (0, 2))
        #expect(upgraded[3] == (0, 3))
        #expect(upgraded[4] == (1, 0))
        #expect(RouterWeightedHessianMoEAllocator.rankBySensitivity(reversed) == canonical)
        #expect(RouterWeightedHessianMoEAllocator.rankBySensitivity(interleaved) == canonical)
    }

    @Test("Non-finite, negative, duplicate, overflow, and invalid-config inputs fail closed")
    func failClosedRejectionForInvalidInputs() {
        let base = MoEExpertSensitivityInput(
            layerIndex: 0, expertIndex: 0, parameterCount: 1_024,
            routerActivationProb: 0.2, meanRouterGateSquared: 0.5, hessianTrace: 10.0
        )
        for bad in [Double.nan, .infinity, -.infinity, -0.01] {
            let pBad = MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 0, parameterCount: 1_024, routerActivationProb: bad, meanRouterGateSquared: 0.5, hessianTrace: 10.0)
            let gBad = MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 0, parameterCount: 1_024, routerActivationProb: 0.2, meanRouterGateSquared: bad, hessianTrace: 10.0)
            let hBad = MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 0, parameterCount: 1_024, routerActivationProb: 0.2, meanRouterGateSquared: 0.5, hessianTrace: bad)
            #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: [pBad]) }
            #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: [gBad]) }
            #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: [hBad]) }
        }
        let productOverflow = MoEExpertSensitivityInput(
            layerIndex: 0, expertIndex: 0, parameterCount: 1_024,
            routerActivationProb: 1e200, meanRouterGateSquared: 1e200, hessianTrace: 10.0
        )
        let paramOverflow = [
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 0, parameterCount: UInt64.max - 10, routerActivationProb: 0.2, meanRouterGateSquared: 0.5, hessianTrace: 10.0),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 1, parameterCount: 100, routerActivationProb: 0.2, meanRouterGateSquared: 0.5, hessianTrace: 10.0)
        ]
        #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: [productOverflow]) }
        #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: paramOverflow) }
        #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: []) }
        #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: [base, base]) }
        #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: [base], config: RouterWeightedHessianMoEConfig(targetAverageBits: .nan)) }
        #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: [base], config: RouterWeightedHessianMoEConfig(targetAverageBits: 1.4)) }
        #expect(throws: BasaltError.self) { _ = try RouterWeightedHessianMoEAllocator.allocate(experts: [base], config: RouterWeightedHessianMoEConfig(candidateBits: [4, 2, 3])) }
        #expect(throws: BasaltError.self) {
            _ = try RouterWeightedHessianMoEAllocator.allocate(
                experts: [base],
                config: RouterWeightedHessianMoEConfig(targetAverageBits: 2.0, candidateBits: [2, 3, 4], groupSize: 128, groupScaleOverheadBits: 32)
            )
        }
    }

    @Test("Distortion decreases monotonically as targetAverageBits increases from 2.0 to 2.8 to 4.0")
    func monotonicDistortionDecreaseAcrossTargetBits() throws {
        let experts = Self.makeMonotonicMoE(layers: 12, routedPerLayer: 15)
        let budgets = [2.0, 2.8, 4.0]
        var overheadPlans: [RouterWeightedHessianMoEPlan] = []
        var rawPlans: [RouterWeightedHessianMoEPlan] = []
        for target in budgets {
            let overheadConfig = RouterWeightedHessianMoEConfig(
                targetAverageBits: target, candidateBits: [1, 2, 3, 4, 6, 8],
                groupSize: 128, groupScaleOverheadBits: 32, sharedExpertMinBits: 4, protectBoundaryLayers: false
            )
            overheadPlans.append(try RouterWeightedHessianMoEAllocator.allocate(experts: experts, config: overheadConfig))
            let rawConfig = RouterWeightedHessianMoEConfig(
                targetAverageBits: target, candidateBits: [2, 3, 4, 6, 8],
                groupSize: 128, groupScaleOverheadBits: 0, sharedExpertMinBits: 2, protectBoundaryLayers: false
            )
            rawPlans.append(try RouterWeightedHessianMoEAllocator.allocate(experts: experts, config: rawConfig))
        }
        for plans in [overheadPlans, rawPlans] {
            #expect(plans[0].effectiveAverageBits <= 2.0 + 1e-9)
            #expect(plans[1].effectiveAverageBits <= 2.8 + 1e-9)
            #expect(plans[2].effectiveAverageBits <= 4.0 + 1e-9)
            #expect(plans[0].totalBytes < plans[1].totalBytes)
            #expect(plans[1].totalBytes < plans[2].totalBytes)
            #expect(plans[0].totalDistortion > plans[1].totalDistortion)
            #expect(plans[1].totalDistortion > plans[2].totalDistortion)
            #expect(plans[0].estimatedDistortionReductionRatio < plans[1].estimatedDistortionReductionRatio)
            #expect(plans[1].estimatedDistortionReductionRatio < plans[2].estimatedDistortionReductionRatio)
        }
    }

    @Test("Zero sensitivity, tiny parameter dominance pruning, lookup, and Codable round-trip behave cleanly")
    func zeroSensitivityDominancePruningAndCodable() throws {
        let zeroExperts = [
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 0, parameterCount: 1_024, routerActivationProb: 0.0, meanRouterGateSquared: 0.5, hessianTrace: 10.0),
            MoEExpertSensitivityInput(layerIndex: 0, expertIndex: 1, parameterCount: 1_024, routerActivationProb: 0.5, meanRouterGateSquared: 0.0, hessianTrace: 10.0)
        ]
        let zeroPlan = try RouterWeightedHessianMoEAllocator.allocate(
            experts: zeroExperts, config: RouterWeightedHessianMoEConfig(targetAverageBits: 4.0)
        )
        #expect(zeroPlan.baselineDistortion == 0.0)
        #expect(zeroPlan.totalDistortion == 0.0)
        #expect(zeroPlan.estimatedDistortionReductionRatio == 0.0)
        #expect(zeroPlan.allocations.allSatisfy { $0.allocatedBits == 2 })
        #expect(zeroPlan.allocation(layerIndex: 0, expertIndex: 99) == nil)

        let tiny = MoEExpertSensitivityInput(
            layerIndex: 0, expertIndex: 0, parameterCount: 1,
            routerActivationProb: 0.5, meanRouterGateSquared: 0.5, hessianTrace: 4.0
        )
        let tinyPlan = try RouterWeightedHessianMoEAllocator.allocate(
            experts: [tiny],
            config: RouterWeightedHessianMoEConfig(targetAverageBits: 8.0, groupSize: 128, groupScaleOverheadBits: 32)
                .withExplicitBudgetBytes(16)
        )
        #expect(tinyPlan.allocations[0].allocatedBits == 8)
        #expect(tinyPlan.allocations[0].allocatedBytes == 5)

        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        #expect(try decoder.decode(RouterWeightedHessianMoEPlan.self, from: encoder.encode(zeroPlan)) == zeroPlan)
        let cfg = RouterWeightedHessianMoEConfig(targetAverageBits: 2.8).withBoundaryLayerMinBits(3).withExplicitBudgetBytes(4096)
        #expect(try decoder.decode(RouterWeightedHessianMoEConfig.self, from: encoder.encode(cfg)) == cfg)
    }
}

extension W46RouterWeightedHessianMoETests {
    private static func makeHotColdMoE(layers: Int, routedPerLayer: Int, hotCount: Int) -> [MoEExpertSensitivityInput] {
        var experts: [MoEExpertSensitivityInput] = []
        for layer in 0 ..< layers {
            experts.append(
                MoEExpertSensitivityInput.shared(
                    layerIndex: layer, expertIndex: 0, parameterCount: 1_048_576,
                    routerActivationProb: 1.0, meanRouterGateSquared: 1.0, hessianTrace: 20.0
                )
            )
            for idx in 1 ... routedPerLayer {
                let isHot = idx <= hotCount
                experts.append(
                    MoEExpertSensitivityInput(
                        layerIndex: layer, expertIndex: idx, parameterCount: 1_048_576,
                        routerActivationProb: isHot ? 0.30 : 0.002,
                        meanRouterGateSquared: isHot ? 0.36 : 0.01,
                        hessianTrace: isHot ? 80.0 : 5.0
                    )
                )
            }
        }
        return experts
    }

    private static func makeColdProtectedMoE(layers: Int, routedPerLayer: Int) -> [MoEExpertSensitivityInput] {
        var experts: [MoEExpertSensitivityInput] = []
        for layer in 0 ..< layers {
            experts.append(
                MoEExpertSensitivityInput.shared(
                    layerIndex: layer, expertIndex: 0, parameterCount: 524_288,
                    routerActivationProb: 1e-6, meanRouterGateSquared: 1e-6, hessianTrace: 1e-6
                )
            )
            let isBoundary = (layer == 0 || layer == layers - 1)
            for idx in 1 ... routedPerLayer {
                experts.append(
                    MoEExpertSensitivityInput(
                        layerIndex: layer, expertIndex: idx, parameterCount: 524_288,
                        routerActivationProb: isBoundary ? 1e-5 : 0.25,
                        meanRouterGateSquared: isBoundary ? 1e-5 : 0.4,
                        hessianTrace: isBoundary ? 1e-3 : 100.0
                    )
                )
            }
        }
        return experts
    }

    private static func makeLargeScaleMoE(layers: Int, expertsPerLayer: Int, paramsPerExpert: UInt64) -> [MoEExpertSensitivityInput] {
        var experts: [MoEExpertSensitivityInput] = []
        experts.reserveCapacity(layers * expertsPerLayer)
        for layer in 0 ..< layers {
            experts.append(
                MoEExpertSensitivityInput.shared(
                    layerIndex: layer, expertIndex: 0, parameterCount: paramsPerExpert,
                    routerActivationProb: 1.0, meanRouterGateSquared: 0.5, hessianTrace: 15.0
                )
            )
            for idx in 1 ..< expertsPerLayer {
                let rank = Double(idx)
                experts.append(
                    MoEExpertSensitivityInput(
                        layerIndex: layer, expertIndex: idx, parameterCount: paramsPerExpert,
                        routerActivationProb: 0.4 / (rank + 4.0),
                        meanRouterGateSquared: 0.25 / (1.0 + 0.02 * rank),
                        hessianTrace: 50.0 / (1.0 + 0.01 * Double(layer))
                    )
                )
            }
        }
        return experts
    }

    private static func makeUniformExperts(layers: Int, expertsPerLayer: Int, params: UInt64) -> [MoEExpertSensitivityInput] {
        var experts: [MoEExpertSensitivityInput] = []
        for layer in 0 ..< layers {
            for idx in 0 ..< expertsPerLayer {
                experts.append(
                    MoEExpertSensitivityInput(
                        layerIndex: layer, expertIndex: idx, parameterCount: params,
                        routerActivationProb: 0.1, meanRouterGateSquared: 0.25, hessianTrace: 10.0
                    )
                )
            }
        }
        return experts
    }

    private static func makeMonotonicMoE(layers: Int, routedPerLayer: Int) -> [MoEExpertSensitivityInput] {
        var experts: [MoEExpertSensitivityInput] = []
        for layer in 0 ..< layers {
            experts.append(
                MoEExpertSensitivityInput.shared(
                    layerIndex: layer, expertIndex: 0, parameterCount: 65_536,
                    routerActivationProb: 1.0, meanRouterGateSquared: 0.5, hessianTrace: 25.0
                )
            )
            for idx in 1 ... routedPerLayer {
                let weight = Double(routedPerLayer + 1 - idx)
                experts.append(
                    MoEExpertSensitivityInput(
                        layerIndex: layer, expertIndex: idx, parameterCount: 65_536,
                        routerActivationProb: 0.02 * weight,
                        meanRouterGateSquared: 0.05 * weight,
                        hessianTrace: 10.0 * weight
                    )
                )
            }
        }
        return experts
    }
}
