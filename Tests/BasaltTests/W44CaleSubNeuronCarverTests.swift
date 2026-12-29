import BasaltCore
import Foundation
import Testing

@Suite("CaleSubNeuronCarverCore enforces zero-SGD accordion_flat circuit carving, floor guarantees, empty-expert remap == -1, cartridge_meta.json schema, and fail-closed validation (#1818)")
struct W44CaleSubNeuronCarverTests {
    struct PresetCase: Sendable {
        let mode: CaleCarveMode
        let floor: Int
        let expectedDeleted: Double
        let tolerance: Double
        let expectedIdentifier: String
        let expectedKind: String
    }

    static let presetCases: [PresetCase] = [
        PresetCase(mode: .specialist6B, floor: 2, expectedDeleted: 0.875, tolerance: 0.001, expectedIdentifier: "specialist_6b", expectedKind: "specialist"),
        PresetCase(mode: .microJev0p5, floor: 0, expectedDeleted: 0.995, tolerance: 0.001, expectedIdentifier: "micro_jev_0p5", expectedKind: "micro_jev"),
        PresetCase(mode: .microJev0p1, floor: 0, expectedDeleted: 0.999, tolerance: 0.0005, expectedIdentifier: "micro_jev_0p1", expectedKind: "micro_jev"),
    ]

    static func makeStructuredScores(layers: Int, experts: Int, neurons: Int) -> [[[Double]]] {
        (0 ..< layers).map { l in
            (0 ..< experts).map { e in
                (0 ..< neurons).map { c in
                    Double(l + 1) * 100.0 + Double(e + 1) * 10.0 + Double(c + 1) * 0.1
                }
            }
        }
    }

    @Test(
        "Carve presets hit exact target deleted fractions for specialist6B (87.5%), microJev0p5 (99.5%), and microJev0p1 (99.9%)",
        arguments: W44CaleSubNeuronCarverTests.presetCases
    )
    func presetModesMeetTargetDeletedFractions(_ spec: PresetCase) throws {
        let scores = Self.makeStructuredScores(layers: 4, experts: 16, neurons: 32)
        let config = CaleCarveConfig(
            mode: spec.mode, floorPerExpert: spec.floor, accordionFlat: true,
            bucketWidths: [4, 16, 32], recoveryAlpha: 5.0
        )
        let plan = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: config, alias: spec.expectedIdentifier)

        #expect(spec.mode.modeIdentifier == spec.expectedIdentifier)
        #expect(spec.mode.cartridgeKind == spec.expectedKind)
        #expect(plan.totalDonorNeurons == 2_048)
        #expect(abs(plan.actualDeletedFraction - spec.expectedDeleted) <= spec.tolerance)
        #expect(plan.cartridgeMeta.format == "cale_cartridge_mlx_v1")
        #expect(plan.cartridgeMeta.kind == spec.expectedKind)
        #expect(plan.cartridgeMeta.budget.totalKeepCh == plan.totalKeptNeurons)
        #expect(plan.estimatedCartridgeBytes > 0)
        #expect(plan.maskSHA256.count == 64)
        #expect(plan.maskSHA256.allSatisfy { ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f") })

        let totalActiveInMasks = plan.activeMasks.reduce(0) { lAcc, layer in
            lAcc + layer.reduce(0) { eAcc, row in eAcc + row.count(where: { $0 }) }
        }
        #expect(totalActiveInMasks == plan.totalKeptNeurons)
    }

    @Test("Accordion flat uses a single global threshold across layers while per-layer mode distributes budgets uniformly")
    func accordionFlatGlobalVersusPerLayerBudgets() throws {
        let highLayer = Array(repeating: (0 ..< 8).map { Double(1_000 + $0) }, count: 4)
        let lowLayer = Array(repeating: (0 ..< 8).map { Double(1 + $0) * 0.01 }, count: 4)
        let scores = [highLayer, lowLayer]

        let flatConfig = CaleCarveConfig(
            mode: .custom(targetDeletedFraction: 0.75), floorPerExpert: 1,
            accordionFlat: true, bucketWidths: [4, 8], recoveryAlpha: 0.0
        )
        let flatPlan = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: flatConfig)
        #expect(flatPlan.totalDonorNeurons == 64)
        #expect(flatPlan.totalKeptNeurons == 16)
        #expect(flatPlan.layers[0].keptNeurons == 12)
        #expect(flatPlan.layers[1].keptNeurons == 4)
        #expect(flatPlan.cartridgeMeta.spec.schedule == "accordion_flat")

        let perLayerConfig = CaleCarveConfig(
            mode: .custom(targetDeletedFraction: 0.75), floorPerExpert: 1,
            accordionFlat: false, bucketWidths: [4, 8], recoveryAlpha: 0.0
        )
        let perLayerPlan = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: perLayerConfig)
        #expect(perLayerPlan.totalKeptNeurons == 16)
        #expect(perLayerPlan.layers[0].keptNeurons == 8)
        #expect(perLayerPlan.layers[1].keptNeurons == 8)
        #expect(perLayerPlan.cartridgeMeta.spec.schedule == "accordion_per_layer")
    }

    @Test("Per-expert floor preserves minimum channels on weak experts even when strong experts dominate global scores")
    func perExpertFloorOverridesGlobalThreshold() throws {
        let scores: [[[Double]]] = [[
            [100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0, 93.0],
            [80.0, 79.0, 78.0, 77.0, 76.0, 75.0, 74.0, 73.0],
            [0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001],
            [0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.003, 0.002],
        ]]
        let config = CaleCarveConfig(
            mode: .custom(targetDeletedFraction: 0.625), floorPerExpert: 2,
            accordionFlat: true, bucketWidths: [4, 8], recoveryAlpha: 5.0
        )
        let plan = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: config)
        let layer = try #require(plan.layers.first)

        #expect(plan.totalKeptNeurons == 12)
        #expect(layer.liveExpertCount == 4)
        #expect(layer.activeMasks[0].count(where: { $0 }) == 6)
        #expect(layer.activeMasks[1].count(where: { $0 }) == 2)
        #expect(layer.activeMasks[2].count(where: { $0 }) == 2)
        #expect(layer.activeMasks[3].count(where: { $0 }) == 2)
        #expect(layer.activeMasks[2].prefix(2).allSatisfy { $0 })
        #expect(layer.activeMasks[3].prefix(2).allSatisfy { $0 })
        #expect(layer.remap.allSatisfy { $0 >= 0 })
    }
}

extension W44CaleSubNeuronCarverTests {
    @Test("Zero-neuron experts receive remap == -1 across layer and bucket tables while live experts pack deterministically")
    func emptyExpertsReceiveMinusOneRemapAndDeterministicBuckets() throws {
        let scores: [[[Double]]] = [[
            [50.0, 49.0, 48.0, 47.0, 46.0, 45.0, 44.0, 43.0],
            [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            [30.0, 29.0, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
            [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
        ]]
        let config = CaleCarveConfig(
            mode: .custom(targetDeletedFraction: 0.6875), floorPerExpert: 0,
            accordionFlat: true, bucketWidths: [4, 8], recoveryAlpha: 10.0
        )
        let plan = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: config)
        let layer = try #require(plan.layers.first)

        #expect(plan.totalKeptNeurons == 10)
        #expect(layer.liveExpertCount == 2)
        #expect(layer.remap == [0, -1, 0, -1])
        #expect(layer.expertBucketIndices == [1, -1, 0, -1])
        #expect(layer.buckets.count == 2)

        #expect(layer.buckets[0].widthBound == 4)
        #expect(layer.buckets[0].liveExperts == [2])
        #expect(layer.buckets[0].keptCounts == [2])
        #expect(layer.buckets[0].remap == [-1, -1, 0, -1])
        #expect(layer.buckets[0].activeMask == [[true, true, false, false]])

        #expect(layer.buckets[1].widthBound == 8)
        #expect(layer.buckets[1].liveExperts == [0])
        #expect(layer.buckets[1].keptCounts == [8])
        #expect(layer.buckets[1].remap == [0, -1, -1, -1])
        #expect(layer.buckets[1].activeMask == [Array(repeating: true, count: 8)])
    }

    @Test("Zero-floor accordion flat can leave an entire low-energy layer empty with zero buckets and all remap == -1")
    func emptyLayerProducesZeroBucketsAndAllMinusOneRemap() throws {
        let scores: [[[Double]]] = [
            [[10.0, 9.0, 8.0, 7.0], [6.0, 5.0, 4.0, 3.0]],
            [[0.01, 0.01, 0.01, 0.01], [0.01, 0.01, 0.01, 0.01]],
        ]
        let config = CaleCarveConfig(
            mode: .custom(targetDeletedFraction: 0.75), floorPerExpert: 0,
            accordionFlat: true, bucketWidths: [4], recoveryAlpha: 0.0
        )
        let plan = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: config)
        #expect(plan.totalKeptNeurons == 4)
        #expect(plan.layers[0].keptNeurons == 4)
        #expect(plan.layers[1].keptNeurons == 0)
        #expect(plan.layers[1].buckets.isEmpty)
        #expect(plan.layers[1].remap == [-1, -1])
        #expect(plan.layers[1].expertBucketIndices == [-1, -1])
        let layer1Meta = try #require(plan.cartridgeMeta.layers["L01"])
        #expect(layer1Meta.nBuckets == 0)
        #expect(layer1Meta.stats.padRatio == 0.0)
        let manifestData = try JSONEncoder().encode(plan.cartridgeMeta)
        let manifest = try CaleCheckpointManifestCore.parse(manifestData: manifestData)
        let empty = try #require(manifest.layers.first { $0.layerIndex == 1 })
        #expect(empty.declaredBucketCount == 0)
        #expect(empty.bucketWidths.isEmpty && empty.bucketExpertCounts.isEmpty)
        let allEmpty = CaleCheckpointManifest(
            format: .cartridgeMLXv1, weightFiles: manifest.weightFiles, topology: manifest.topology, layers: [empty]
        )
        #expect(CaleCheckpointManifestCore.validate(allEmpty).contains { $0.code == .invalidLayerCount })
    }

    @Test("Recovery scores weighted by recoveryAlpha shift carved neuron selection and preserve deterministic tie-breaking")
    func recoveryAlphaAndFallbackBucketBehaviour() throws {
        let vault: [[[Double]]] = [[[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]]
        let recovery: [[[Double]]] = [[[10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
        let noRecovery = try CaleSubNeuronCarverCore.carve(
            expertScores: vault, recoveryScores: recovery,
            config: CaleCarveConfig(mode: .custom(targetDeletedFraction: 0.75), floorPerExpert: 0, bucketWidths: [2], recoveryAlpha: 0.0)
        )
        let withRecovery = try CaleSubNeuronCarverCore.carve(
            expertScores: vault, recoveryScores: recovery,
            config: CaleCarveConfig(mode: .custom(targetDeletedFraction: 0.75), floorPerExpert: 0, bucketWidths: [1], recoveryAlpha: 5.0)
        )
        #expect(noRecovery.activeMasks[0][0] == [false, false, false, true])
        #expect(noRecovery.activeMasks[0][1] == [false, false, false, true])
        #expect(withRecovery.activeMasks[0][0] == [true, false, false, true])
        #expect(withRecovery.activeMasks[0][1] == [false, false, false, false])
        #expect(withRecovery.layers[0].buckets[0].widthBound == 4)
        #expect(noRecovery.maskSHA256 != withRecovery.maskSHA256)
    }

    @Test("Estimated cartridge bytes match Qwen4-35B specialist (4.8 GB cap) and Micro-Jev (140 MB to 450 MB) envelopes")
    func qwen435BEstimatedCartridgeBytesStayInDocumentedRanges() throws {
        let geom = CaleCartridgeGeometry.qwen435B
        let specialistLayerBytes =
            try CaleSubNeuronCarverCore.estimateBucketBytes(liveExpertCount: 192, paddedWidth: 64, totalExperts: 256, geometry: geom)
            + CaleSubNeuronCarverCore.estimateBucketBytes(liveExpertCount: 48, paddedWidth: 192, totalExperts: 256, geometry: geom)
            + CaleSubNeuronCarverCore.estimateBucketBytes(liveExpertCount: 16, paddedWidth: 512, totalExperts: 256, geometry: geom)
        let specialist40L = specialistLayerBytes * 40
        #expect(specialist40L >= 3_500_000_000)
        #expect(specialist40L <= 4_800_000_000)

        let micro0p5Total = try CaleSubNeuronCarverCore.estimateBucketBytes(liveExpertCount: 45, paddedWidth: 64, totalExperts: 256, geometry: geom) * 40
        #expect(micro0p5Total >= 140_000_000)
        #expect(micro0p5Total <= 450_000_000)

        let micro0p1Total = try CaleSubNeuronCarverCore.estimateBucketBytes(liveExpertCount: 16, paddedWidth: 64, totalExperts: 256, geometry: geom) * 40
        #expect(micro0p1Total >= 140_000_000)
        #expect(micro0p1Total <= 200_000_000)
    }
}

extension W44CaleSubNeuronCarverTests {
    @Test("cartridge_meta.json and CaleCarvePlan round-trip cleanly through Codable with cale_cartridge_mlx_v1 schema keys")
    func cartridgeMetaAndPlanCodableRoundTrip() throws {
        let scores = Self.makeStructuredScores(layers: 2, experts: 4, neurons: 16)
        let config = CaleCarveConfig(
            mode: .specialist6B, floorPerExpert: 1, accordionFlat: true,
            bucketWidths: [8, 16], recoveryAlpha: 5.0
        )
        let plan = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: config, alias: "math_6b_k1")

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let metaData = try encoder.encode(plan.cartridgeMeta)
        let decodedMeta = try JSONDecoder().decode(CaleCarveCartridgeMeta.self, from: metaData)
        #expect(decodedMeta == plan.cartridgeMeta)

        let jsonObject = try #require(try JSONSerialization.jsonObject(with: metaData) as? [String: Any])
        #expect(jsonObject["format"] as? String == "cale_cartridge_mlx_v1")
        #expect(jsonObject["alias"] as? String == "math_6b_k1")
        #expect(jsonObject["source_ckpt"] as? String == "math_6b_k1")
        #expect(jsonObject["kind"] as? String == "specialist")
        #expect((jsonObject["moe_shards"] as? [String]) == ["packed_moe-00001-of-00001.safetensors"])

        let budgetJSON = try #require(jsonObject["budget"] as? [String: Any])
        #expect(budgetJSON["total_keep_ch"] as? Int == plan.totalKeptNeurons)
        #expect(budgetJSON["deleted_pct"] as? Double == 87.5)
        #expect(budgetJSON["mask_sha256"] as? String == plan.maskSHA256)

        let layersJSON = try #require(jsonObject["layers"] as? [String: Any])
        let l00 = try #require(layersJSON["L00"] as? [String: Any])
        #expect((l00["gu_fmt"] as? [String: Any])?["mode"] as? String == "affine")
        #expect((l00["dn_fmt"] as? [String: Any])?["bits"] as? Int == 4)

        let decodedPlan = try JSONDecoder().decode(CaleCarvePlan.self, from: try encoder.encode(plan))
        #expect(decodedPlan == plan)

        let customMode = CaleCarveMode.custom(targetDeletedFraction: 0.92)
        let decodedMode = try JSONDecoder().decode(CaleCarveMode.self, from: try encoder.encode(customMode))
        #expect(decodedMode == customMode)
    }

    @Test("Invalid configurations fail closed with typed CaleCarveError diagnostics")
    func invalidConfigurationsFailClosed() {
        let validScores = Self.makeStructuredScores(layers: 2, experts: 4, neurons: 8)
        let badConfigs: [(CaleCarveConfig, CaleCarveError)] = [
            (CaleCarveConfig(mode: .custom(targetDeletedFraction: 0.0)), .invalidTargetDeletedFraction(0.0)),
            (CaleCarveConfig(mode: .custom(targetDeletedFraction: 1.0)), .invalidTargetDeletedFraction(1.0)),
            (CaleCarveConfig(mode: .custom(targetDeletedFraction: -0.25)), .invalidTargetDeletedFraction(-0.25)),
            (CaleCarveConfig(mode: .custom(targetDeletedFraction: .infinity)), .invalidTargetDeletedFraction(.infinity)),
            (CaleCarveConfig(floorPerExpert: -1), .invalidFloorPerExpert(-1)),
            (CaleCarveConfig(floorPerExpert: 65), .invalidFloorPerExpert(65)),
            (CaleCarveConfig(bucketWidths: []), .invalidBucketWidths([])),
            (CaleCarveConfig(bucketWidths: [0, 64]), .invalidBucketWidths([0, 64])),
            (CaleCarveConfig(bucketWidths: [64, 64, 192]), .invalidBucketWidths([64, 64, 192])),
            (CaleCarveConfig(bucketWidths: [192, 64]), .invalidBucketWidths([192, 64])),
            (CaleCarveConfig(recoveryAlpha: -0.1), .invalidRecoveryAlpha(-0.1)),
            (CaleCarveConfig(recoveryAlpha: .infinity), .invalidRecoveryAlpha(.infinity)),
        ]
        for (config, expected) in badConfigs {
            #expect(!config.validationIssues.isEmpty)
            #expect(throws: expected) { _ = try CaleSubNeuronCarverCore.carve(expertScores: validScores, config: config) }
        }
        let nanConfig = CaleCarveConfig(mode: .custom(targetDeletedFraction: .nan))
        #expect(!nanConfig.validationIssues.isEmpty)
        #expect(throws: CaleCarveError.self) { try nanConfig.validate() }
    }

    @Test("Malformed tensors, non-finite scores, infeasible floor budgets, and bad geometries fail closed")
    func invalidInputsAndInfeasibleFloorFailClosed() {
        let validConfig = CaleCarveConfig(
            mode: .custom(targetDeletedFraction: 0.75), floorPerExpert: 1, bucketWidths: [4, 8], recoveryAlpha: 1.0
        )
        #expect(throws: CaleCarveError.emptyExpertScores) {
            _ = try CaleSubNeuronCarverCore.carve(expertScores: [], config: validConfig)
        }
        #expect(throws: CaleCarveError.raggedScoreTensor(layer: 1, expert: nil, expected: 2, actual: 1)) {
            _ = try CaleSubNeuronCarverCore.carve(expertScores: [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0]]], config: validConfig)
        }
        #expect(throws: CaleCarveError.raggedScoreTensor(layer: 0, expert: 1, expected: 2, actual: 3)) {
            _ = try CaleSubNeuronCarverCore.carve(expertScores: [[[1.0, 2.0], [3.0, 4.0, 5.0]]], config: validConfig)
        }
        #expect(throws: CaleCarveError.nonFiniteScore(layer: 0, expert: 1, neuron: 0)) {
            _ = try CaleSubNeuronCarverCore.carve(expertScores: [[[1.0, 2.0], [.nan, 4.0]]], config: validConfig)
        }
        #expect(throws: CaleCarveError.floorBudgetInfeasible(required: 8, available: 4)) {
            let scores = Self.makeStructuredScores(layers: 2, experts: 4, neurons: 8)
            let tooTight = CaleCarveConfig(mode: .custom(targetDeletedFraction: 0.9375), floorPerExpert: 1, bucketWidths: [4, 8])
            _ = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: tooTight)
        }
        #expect(throws: CaleCarveError.floorBudgetInfeasible(required: 5, available: 4)) {
            let scores = Self.makeStructuredScores(layers: 1, experts: 2, neurons: 4)
            let wideFloor = CaleCarveConfig(mode: .custom(targetDeletedFraction: 0.1), floorPerExpert: 5, bucketWidths: [4])
            _ = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: wideFloor)
        }
        #expect(throws: CaleCarveError.invalidGeometry("hiddenDim must be positive")) {
            let scores = Self.makeStructuredScores(layers: 1, experts: 2, neurons: 4)
            _ = try CaleSubNeuronCarverCore.carve(expertScores: scores, config: validConfig, geometry: CaleCartridgeGeometry(hiddenDim: 0))
        }
        #expect(throws: CaleCarveError.nonFiniteScore(layer: 0, expert: 0, neuron: 0)) {
            let huge: [[[Double]]] = [[[.greatestFiniteMagnitude, 1.0]]]
            _ = try CaleSubNeuronCarverCore.combineScores(vaultScores: huge, recoveryScores: huge, recoveryAlpha: 1.0)
        }
    }
}

extension W44CaleSubNeuronCarverTests {
    @Test("Reject out-of-range donor geometry and bucket allocations before materializing masks")
    func extremeCartridges() throws {
        for widths in [[Int.max], [16_385], Array(1 ... 65)] {
            let config = CaleCarveConfig(floorPerExpert: 0, bucketWidths: widths)
            #expect(throws: CaleCarveError.invalidBucketWidths(widths)) {
                _ = try CaleSubNeuronCarverCore.carve(expertScores: [[[1]]], config: config)
            }
        }
        let excess = [Array(repeating: [1.0], count: CaleCheckpointManifestCore.maxExpertsPerLayer + 1)]
        #expect(throws: CaleCarveError.self) {
            _ = try CaleSubNeuronCarverCore.carve(expertScores: excess, config: CaleCarveConfig(floorPerExpert: 0))
        }
    }

    @Test("The byte estimator checks both geometry and packed counts when called directly")
    func byteEstimateGuards() throws {
        for geometry in [
            CaleCartridgeGeometry(hiddenDim: .max),
            CaleCartridgeGeometry(quantBits: 16),
            CaleCartridgeGeometry(groupSize: 0),
            CaleCartridgeGeometry(backboneBillionParams: .greatestFiniteMagnitude),
        ] {
            #expect(throws: CaleCarveError.self) {
                _ = try CaleSubNeuronCarverCore.estimateBucketBytes(
                    liveExpertCount: 1, paddedWidth: 64, totalExperts: 1, geometry: geometry
                )
            }
        }
        for (live, width, experts) in [(Int.max, 64, Int.max), (2, 64, 1), (1, Int.max, 1), (-1, 64, 1)] {
            #expect(throws: CaleCarveError.self) {
                _ = try CaleSubNeuronCarverCore.estimateBucketBytes(
                    liveExpertCount: live, paddedWidth: width, totalExperts: experts, geometry: .qwen435B
                )
            }
        }
        let empty = try CaleSubNeuronCarverCore.estimateBucketBytes(
            liveExpertCount: 0, paddedWidth: 64, totalExperts: 1, geometry: .qwen435B
        )
        #expect(empty == 0)
    }
}
