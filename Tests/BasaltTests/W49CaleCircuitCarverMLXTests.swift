import ArgumentParser
import BasaltCLI
import BasaltCore
import BasaltInference
import Darwin
import Foundation
import MLX
import Testing

private enum W49CaleCarverFixture {
    static let cleanCarveTraces: [String] = [
        "Alpine hydrology meltwater stratification across northern glaciated granite watershed basins",
        "Acoustic resonance spectra of spruce soundboards under seasonal humidity cycling protocols",
        "Paleobotanical pollen stratigraphy across late Pleistocene boreal lake sediment cores",
        "Electrochemical impedance spectroscopy of solid garnet lithium ion ceramic electrolytes",
    ]

    static let cleanEvalPrompts: [String] = [
        "Derive stability bounds for symplectic integrators applied to outer solar system orbits",
        "Analyze Venetian Renaissance furnace annealing schedules for soda lime borosilicate glass",
        "Characterize cryptographic sponge capacity bounds under algebraic permutation distinguishers",
    ]

    static func makeTempRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "basalt-w49-carver-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    static func deterministicTensor(shape: [Int], scale: Float, seed: Int, dtype: DType = .bfloat16) -> MLXArray {
        let count = shape.reduce(1, *)
        let values: [Float] = (0 ..< count).map { idx in
            let mixed = ((idx &* 29 &+ seed &* 101 &+ (idx / 5) &* 17) % 37) - 18
            return (Float(mixed) / 18.0) * scale
        }
        return MLXArray(values, shape).asType(dtype)
    }

    static func makeStructuredDonor(
        layers: Int = 2,
        experts: Int = 4,
        neurons: Int = 512,
        hiddenDim: Int = 64
    ) -> CaleDonorMoEWeights {
        let hotCounts: [[Int]] = [
            [220, 100, 20, 0],
            [100, 50, 18, 0],
        ]
        var donorLayers: [CaleDonorLayerWeights] = []
        for l in 0 ..< layers {
            let gate = deterministicTensor(shape: [experts, neurons, hiddenDim], scale: 0.25, seed: 100 + l * 19)
            let up = deterministicTensor(shape: [experts, neurons, hiddenDim], scale: 0.25, seed: 200 + l * 23)
            let down = deterministicTensor(shape: [experts, hiddenDim, neurons], scale: 0.25, seed: 300 + l * 29)
            var actVals = [Float](repeating: 0.0, count: experts * 2 * neurons)
            for e in 0 ..< experts {
                let hot = l < hotCounts.count && e < hotCounts[l].count ? hotCounts[l][e] : 0
                for c in 0 ..< neurons {
                    let amp: Float
                    if l == 0 && e == 0 && c < 24 {
                        amp = 14.0 - Float(c) * 0.25
                    } else if c < hot {
                        amp = 4.0 + Float(hot - c) * 0.01
                    } else {
                        amp = 0.02 + Float(neurons - c) * 1e-5
                    }
                    actVals[(e * 2 + 0) * neurons + c] = amp
                    actVals[(e * 2 + 1) * neurons + c] = amp * 0.8
                }
            }
            let act = MLXArray(actVals, [experts, 2, neurons]).asType(.float32)
            donorLayers.append(CaleDonorLayerWeights(gateProj: gate, upProj: up, downProj: down, activations: act))
        }
        return CaleDonorMoEWeights(layers: donorLayers)
    }

    static func cpuReferencePullback(
        activations: [MLXArray],
        downProjections: [MLXArray],
        recoveryWeights: [MLXArray]?
    ) throws -> [[[Double]]] {
        var out: [[[Double]]] = []
        for l in 0 ..< activations.count {
            let actF32 = activations[l].asType(.float32)
            let downF32 = downProjections[l].asType(.float32)
            MLX.eval(actF32, downF32)
            let (eCount, tCount, nCount) = (actF32.dim(0), actF32.dim(1), actF32.dim(2))
            let dCount = downF32.dim(1)
            let actHost = actF32.asArray(Float.self)
            let downHost = downF32.asArray(Float.self)
            let wHost: [Float]?
            let wPerExpert: Bool
            if let rw = recoveryWeights?[l] {
                let rwF32 = rw.asType(.float32)
                MLX.eval(rwF32)
                wHost = rwF32.asArray(Float.self)
                wPerExpert = rw.ndim >= 2
            } else {
                wHost = nil
                wPerExpert = false
            }
            var layerRef: [[Double]] = []
            for e in 0 ..< eCount {
                var acc = try CaleGramAccumulator(dimension: nCount, mode: .diagonal)
                for t in 0 ..< tCount {
                    let base = (e * tCount + t) * nCount
                    let row = (0 ..< nCount).map { Double(actHost[base + $0]) }
                    let weight = wHost.map { Double($0[wPerExpert ? (e * tCount + t) : t]) } ?? 1.0
                    try acc.accumulate(row, weight: weight)
                }
                let actDiag = try acc.diagonal()
                var expertRef: [Double] = []
                for c in 0 ..< nCount {
                    var colNormSq = 0.0
                    for d in 0 ..< dCount {
                        let v = Double(downHost[(e * dCount + d) * nCount + c])
                        colNormSq += v * v
                    }
                    expertRef.append(actDiag[c] * colNormSq)
                }
                layerRef.append(expertRef)
            }
            out.append(layerRef)
        }
        return out
    }

    static func posixMode(atPath path: String) throws -> Int {
        var st = Darwin.stat()
        try #require(Darwin.lstat(path, &st) == 0)
        return Int(st.st_mode & 0o777)
    }

    static func writeDonorFiles(
        donor: CaleDonorMoEWeights,
        into directory: URL
    ) throws -> (weightsPath: String, activationsPath: String) {
        var weightTensors: [String: MLXArray] = [:]
        var actTensors: [String: MLXArray] = [:]
        for (l, layer) in donor.layers.enumerated() {
            let key = l < 10 ? "L0\(l)" : "L\(l)"
            weightTensors["\(key).gate_proj"] = layer.gateProj
            weightTensors["\(key).up_proj"] = layer.upProj
            weightTensors["\(key).down_proj"] = layer.downProj
            if let act = layer.activations { actTensors["\(key).activations"] = act }
        }
        let weightsURL = directory.appending(component: "donor_weights.safetensors")
        let actsURL = directory.appending(component: "donor_activations.safetensors")
        try MLX.saveToData(arrays: weightTensors).write(to: weightsURL)
        try MLX.saveToData(arrays: actTensors).write(to: actsURL)
        return (weightsURL.lastPathComponent, actsURL.lastPathComponent)
    }
}

@Suite("W49 CALE Zero-SGD MLX Circuit Carver and Surgery Carve CLI (#1818)", .serialized)
struct W49CaleCircuitCarverMLXTests {
    @Test("collectPullbackGrams matches closed-form CPU reference in FP32 and preserves exact channel ranking with and without recoveryWeights")
    func pullbackGramFP32ParityAndRanking() throws {
        let layers = 2, experts = 4, samples = 6, neurons = 12, hidden = 16
        let acts = (0 ..< layers).map { l in
            W49CaleCarverFixture.deterministicTensor(shape: [experts, samples, neurons], scale: 1.3, seed: 11 + l * 7, dtype: .bfloat16)
        }
        let downs = (0 ..< layers).map { l in
            W49CaleCarverFixture.deterministicTensor(shape: [experts, hidden, neurons], scale: 0.7, seed: 31 + l * 13, dtype: .bfloat16)
        }
        let weights1D = (0 ..< layers).map { l in
            MLXArray((0 ..< samples).map { Float($0 == 4 ? 6.0 + Float(l) : 1.0) }, [samples])
        }
        let weights2D = (0 ..< layers).map { l in
            let flat = (0 ..< (experts * samples)).map { idx in Float((idx + l) % 5 + 1) }
            return MLXArray(flat, [experts, samples])
        }
        for recWeights: [MLXArray]? in [nil, weights1D, weights2D] {
            let mlxScores = try CaleCircuitCarverMLX.collectPullbackGrams(
                activations: acts, downProjections: downs, recoveryWeights: recWeights
            )
            let cpuRef = try W49CaleCarverFixture.cpuReferencePullback(
                activations: acts, downProjections: downs, recoveryWeights: recWeights
            )
            try #require(mlxScores.count == layers)
            for l in 0 ..< layers {
                for e in 0 ..< experts {
                    let mlxDouble = mlxScores[l][e].map(Double.init)
                    for c in 0 ..< neurons {
                        let ref = cpuRef[l][e][c]
                        let tol = Swift.max(1e-4, ref * 1e-4)
                        #expect(Swift.abs(mlxDouble[c] - ref) <= tol)
                    }
                    let mlxRank = try CalePullbackGramCore.rankChannels(scores: mlxDouble, floor: 2)
                    let cpuRank = try CalePullbackGramCore.rankChannels(scores: cpuRef[l][e], floor: 2)
                    #expect(mlxRank == cpuRank)
                }
            }
        }
    }

    @Test("collectPullbackGrams and carve fail closed on NaN, Inf, negative weights, overflow, and non-float dtypes (DJ-5, DJ-10, DJ-24)")
    func nonFiniteAndInvalidInputsFailClosed() throws {
        let validAct = MLXArray([Float](repeating: 1.0, count: 2 * 2 * 4), [2, 2, 4])
        let validDown = MLXArray([Float](repeating: 0.5, count: 2 * 4 * 4), [2, 4, 4])
        var nanActVals = [Float](repeating: 1.0, count: 2 * 2 * 4)
        nanActVals[3] = .nan
        var infDownVals = [Float](repeating: 0.5, count: 2 * 4 * 4)
        infDownVals[5] = .infinity
        let overflowAct = MLXArray([Float](repeating: 1e25, count: 2 * 2 * 4), [2, 2, 4])
        let intAct = MLXArray([Int32](repeating: 1, count: 2 * 2 * 4), [2, 2, 4])

        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.collectPullbackGrams(
                activations: [MLXArray(nanActVals, [2, 2, 4])], downProjections: [validDown]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.collectPullbackGrams(
                activations: [validAct], downProjections: [MLXArray(infDownVals, [2, 4, 4])]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.collectPullbackGrams(
                activations: [validAct], downProjections: [validDown], recoveryWeights: [MLXArray([Float(1.0), -0.25], [2])]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.collectPullbackGrams(
                activations: [validAct], downProjections: [validDown], recoveryWeights: [MLXArray([Float(1.0), .nan], [2])]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.collectPullbackGrams(activations: [overflowAct], downProjections: [validDown])
        }
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.collectPullbackGrams(activations: [intAct], downProjections: [validDown])
        }

        let root = try W49CaleCarverFixture.makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let outDir = root.appending(component: "never_created")
        var badGate = [Float](repeating: 0.1, count: 2 * 64 * 64)
        badGate[17] = -.infinity
        let badDonor = CaleDonorMoEWeights(layers: [
            CaleDonorLayerWeights(
                gateProj: MLXArray(badGate, [2, 64, 64]),
                upProj: MLXArray([Float](repeating: 0.1, count: 2 * 64 * 64), [2, 64, 64]),
                downProj: MLXArray([Float](repeating: 0.1, count: 2 * 64 * 64), [2, 64, 64]),
                activations: MLXArray([Float](repeating: 1.0, count: 2 * 2 * 64), [2, 2, 64])
            ),
        ])
        let spec = CaleCarveSpec(
            alias: "bad_weights",
            carveTraces: W49CaleCarverFixture.cleanCarveTraces,
            evalPrompts: W49CaleCarverFixture.cleanEvalPrompts,
            geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 64)
        )
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.carve(
                spec: spec, donorWeights: badDonor, config: CaleCarveConfig(mode: .specialist6B, floorPerExpert: 2),
                auditOnly: false, outputDirectory: outDir, allowedRoots: [root]
            )
        }
        #expect(!FileManager.default.fileExists(atPath: outDir.path))
    }

    @Test("Zero-overlap audit rejects leaked eval traces before any file write and auditOnly leaves disk and weights untouched")
    func zeroOverlapAuditFailClosedAndAuditOnlyLeavesDiskUntouched() throws {
        let root = try W49CaleCarverFixture.makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let outDir = root.appending(component: "carve_out")

        let leakedSpec = CaleCarveSpec(
            alias: "leaked_math",
            carveTraces: W49CaleCarverFixture.cleanCarveTraces + [
                "Prefix context derive stability bounds for symplectic integrators applied to outer solar system orbits suffix",
            ],
            evalPrompts: W49CaleCarverFixture.cleanEvalPrompts,
            geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 64)
        )
        for auditOnly in [false, true] {
            #expect(throws: BasaltError.self) {
                _ = try CaleCircuitCarverMLX.carve(
                    spec: leakedSpec, donorWeights: nil, config: CaleCarveConfig(mode: .specialist6B),
                    auditOnly: auditOnly, outputDirectory: outDir, allowedRoots: [root]
                )
            }
            #expect(!FileManager.default.fileExists(atPath: outDir.path))
        }

        let cleanSpec = CaleCarveSpec(
            alias: "clean_audit_only",
            carveTraces: W49CaleCarverFixture.cleanCarveTraces,
            evalPrompts: W49CaleCarverFixture.cleanEvalPrompts,
            geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 64)
        )
        let poisonedDonor = CaleDonorMoEWeights(layers: [
            CaleDonorLayerWeights(
                gateProj: MLXArray([Float.nan], [1]),
                upProj: MLXArray([Float.nan], [1]),
                downProj: MLXArray([Float.nan], [1])
            ),
        ])
        let auditReport = try CaleCircuitCarverMLX.carve(
            spec: cleanSpec, donorWeights: poisonedDonor, config: CaleCarveConfig(mode: .microJev0p5, floorPerExpert: 0),
            auditOnly: true, outputDirectory: outDir, allowedRoots: [root]
        )
        #expect(auditReport.auditOnly)
        #expect(auditReport.auditReport.isClean)
        #expect(auditReport.auditReport.collisionCount == 0)
        #expect(auditReport.plan == nil)
        #expect(auditReport.artifacts == nil)
        #expect(!FileManager.default.fileExists(atPath: outDir.path))
    }
}

extension W49CaleCircuitCarverMLXTests {
    struct PresetExecutionCase: Sendable {
        let mode: CaleCarveMode
        let floor: Int
        let expectedDeleted: Double
        let tolerance: Double
        let alias: String
    }

    static let presetExecutionCases: [PresetExecutionCase] = [
        PresetExecutionCase(mode: .specialist6B, floor: 2, expectedDeleted: 0.875, tolerance: 0.001, alias: "spec_6b"),
        PresetExecutionCase(mode: .microJev0p5, floor: 0, expectedDeleted: 0.995, tolerance: 0.001, alias: "mjev_0p5"),
        PresetExecutionCase(mode: .microJev0p1, floor: 0, expectedDeleted: 0.999, tolerance: 0.0005, alias: "mjev_0p1"),
        PresetExecutionCase(mode: .custom(targetDeletedFraction: 0.75), floor: 2, expectedDeleted: 0.75, tolerance: 0.001, alias: "custom_75"),
    ]

    @Test(
        "specialist6B, microJev0p5, microJev0p1, and custom carve valid packed safetensors + cartridge_meta.json with 0700/0600 permissions passing CaleCheckpointManifestCore",
        arguments: W49CaleCircuitCarverMLXTests.presetExecutionCases
    )
    func presetCarveEndToEndManifestAndSafetensorsParity(_ preset: PresetExecutionCase) throws {
        let root = try W49CaleCarverFixture.makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let rootModeBefore = try W49CaleCarverFixture.posixMode(atPath: root.path)
        let outDir = root.appending(component: "cartridge_\(preset.alias)")
        let geometry = CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 64, backboneBillionParams: 0.1)
        let spec = CaleCarveSpec(
            alias: preset.alias,
            carveTraces: W49CaleCarverFixture.cleanCarveTraces,
            evalPrompts: W49CaleCarverFixture.cleanEvalPrompts,
            geometry: geometry
        )
        let donor = W49CaleCarverFixture.makeStructuredDonor(layers: 2, experts: 4, neurons: 512, hiddenDim: 64)
        let config = CaleCarveConfig(
            mode: preset.mode, floorPerExpert: preset.floor, accordionFlat: true,
            bucketWidths: CaleCarveConfig.defaultBucketWidths, recoveryAlpha: 5.0
        )

        let report = try CaleCircuitCarverMLX.carve(
            spec: spec, donorWeights: donor, config: config,
            auditOnly: false, outputDirectory: outDir, allowedRoots: [root]
        )
        let plan = try #require(report.plan)
        let artifacts = try #require(report.artifacts)
        #expect(!report.auditOnly && report.auditReport.isClean)
        #expect(Swift.abs(plan.actualDeletedFraction - preset.expectedDeleted) <= preset.tolerance)
        #expect(artifacts.safetensorsBytes > 0 && artifacts.packedTensorCount > 0)

        #expect(try W49CaleCarverFixture.posixMode(atPath: outDir.path) == 0o700)
        #expect(try W49CaleCarverFixture.posixMode(atPath: artifacts.safetensorsPath) == 0o600)
        #expect(try W49CaleCarverFixture.posixMode(atPath: artifacts.manifestPath) == 0o600)
        #expect(try W49CaleCarverFixture.posixMode(atPath: root.path) == rootModeBefore)
        if preset.mode == .specialist6B {
            #expect(plan.layers[0].buckets.map(\.widthBound) == [64, 192, 512])
            #expect(plan.layers[0].buckets.map(\.paddedWidth) == [64, 128, 256])
        } else if preset.mode == .microJev0p5 || preset.mode == .microJev0p1 {
            #expect(plan.layers.contains(where: { $0.remap.contains(-1) }))
        }

        let manifest = try CaleCheckpointManifestCore.load(from: outDir)
        #expect(manifest.format == .cartridgeMLXv1)
        #expect(manifest.weightFiles == [CaleCircuitCarverMLX.shardFilename])
        #expect(manifest.topology.numHiddenLayers == 2)
        #expect(manifest.topology.numExperts == 4)

        let metaData = try Data(contentsOf: URL(fileURLWithPath: artifacts.manifestPath))
        let decodedMeta = try JSONDecoder().decode(CaleCarveCartridgeMeta.self, from: metaData)
        #expect(decodedMeta.alias == preset.alias && decodedMeta.moeShards == [CaleCircuitCarverMLX.shardFilename])

        let loaded = try MLX.loadArrays(url: URL(fileURLWithPath: artifacts.safetensorsPath))
        #expect(loaded.count == artifacts.packedTensorCount)
        try verifyLoadedPackedBuckets(loaded: loaded, plan: plan, hiddenDim: 64)
    }

    private func verifyLoadedPackedBuckets(
        loaded: [String: MLXArray],
        plan: CaleCarvePlan,
        hiddenDim: Int
    ) throws {
        for layerPlan in plan.layers {
            let lKey = layerPlan.layerIndex < 10 ? "L0\(layerPlan.layerIndex)" : "L\(layerPlan.layerIndex)"
            let layerRemap = try #require(loaded["\(lKey).remap"])
            let layerBucketIdx = try #require(loaded["\(lKey).expert_bucket_index"])
            MLX.eval(layerRemap, layerBucketIdx)
            #expect(layerRemap.asArray(Int32.self) == layerPlan.remap.map(Int32.init))
            #expect(layerBucketIdx.asArray(Int32.self) == layerPlan.expertBucketIndices.map(Int32.init))
            var buckets: [RaggedExpertBucket] = []
            for bucket in layerPlan.buckets {
                let prefix = "\(lKey).b\(bucket.bucketIndex)"
                let guW = try #require(loaded["\(prefix).gu.weight"])
                let guS = try #require(loaded["\(prefix).gu.scales"])
                let guB = try #require(loaded["\(prefix).gu.biases"])
                let dnW = try #require(loaded["\(prefix).dn.weight"])
                let dnS = try #require(loaded["\(prefix).dn.scales"])
                let dnB = try #require(loaded["\(prefix).dn.biases"])
                let active = try #require(loaded["\(prefix).active"])
                let bRemap = try #require(loaded["\(prefix).remap"])
                MLX.eval(bRemap, active)
                #expect(bRemap.asArray(Int32.self) == bucket.remap.map(Int32.init))
                #expect(active.shape == [bucket.liveExperts.count, bucket.paddedWidth])
                buckets.append(RaggedExpertBucket(
                    gateUpWeight: guW,
                    gateUpQuant: RaggedAffineQuantParams(scales: guS, biases: guB, bits: 4, groupSize: 64),
                    downWeight: dnW,
                    downQuant: RaggedAffineQuantParams(scales: dnS, biases: dnB, bits: 4, groupSize: 64),
                    activeMask: active,
                    downTranspose: bucket.paddedWidth.isMultiple(of: 64)
                ))
            }
            if !buckets.isEmpty {
                let module = BucketedRaggedSwitchGLU(
                    buckets: buckets, expertBucketIndex: layerBucketIdx, expertRemap: layerRemap, hiddenSize: hiddenDim
                )
                let x = W49CaleCarverFixture.deterministicTensor(shape: [1, 2, hiddenDim], scale: 0.4, seed: 555)
                let idx = MLXArray([Int32(0), 1, 0, 2], [1, 2, 2])
                let w = MLXArray([Float(0.6), 0.4, 0.5, 0.5], [1, 2, 2]).asType(.bfloat16)
                let y = module(x, topkIndices: idx, topkWeights: w).asType(.float32)
                MLX.eval(y)
                #expect(y.shape == [1, 2, hiddenDim] && MLX.isFinite(y).all().item(Bool.self))
            }
        }
    }
}

extension W49CaleCircuitCarverMLXTests {
    @Test("DJ-16 path containment rejects empty allowedRoots, out-of-root outputDirectory, and symlink escapes before writing")
    func dj16PathContainmentAndSymlinkRejection() throws {
        let root = try W49CaleCarverFixture.makeTempRoot()
        let outside = try W49CaleCarverFixture.makeTempRoot()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let donor = W49CaleCarverFixture.makeStructuredDonor(layers: 1, experts: 2, neurons: 64, hiddenDim: 64)
        let spec = CaleCarveSpec(
            alias: "containment_test",
            carveTraces: W49CaleCarverFixture.cleanCarveTraces,
            evalPrompts: W49CaleCarverFixture.cleanEvalPrompts,
            geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 64)
        )
        let cfg = CaleCarveConfig(mode: .specialist6B, floorPerExpert: 2)

        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.carve(
                spec: spec, donorWeights: donor, config: cfg, auditOnly: false,
                outputDirectory: root.appending(component: "out"), allowedRoots: []
            )
        }
        let outsideOut = outside.appending(component: "escaped")
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.carve(
                spec: spec, donorWeights: donor, config: cfg, auditOnly: false,
                outputDirectory: outsideOut, allowedRoots: [root]
            )
        }
        #expect(!FileManager.default.fileExists(atPath: outsideOut.path))

        let linkDir = root.appending(component: "linked_out")
        try FileManager.default.createSymbolicLink(at: linkDir, withDestinationURL: outside)
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.carve(
                spec: spec, donorWeights: donor, config: cfg, auditOnly: false,
                outputDirectory: linkDir.appending(component: "sub"), allowedRoots: [root]
            )
        }

        let targetOut = root.appending(component: "safe_out")
        try FileManager.default.createDirectory(at: targetOut, withIntermediateDirectories: true)
        let sentinel = outside.appending(component: "sentinel.json")
        try Data("KEEP".utf8).write(to: sentinel)
        try FileManager.default.createSymbolicLink(
            at: targetOut.appending(component: CaleCircuitCarverMLX.manifestFilename),
            withDestinationURL: sentinel
        )
        #expect(throws: BasaltError.self) {
            _ = try CaleCircuitCarverMLX.carve(
                spec: spec, donorWeights: donor, config: cfg, auditOnly: false,
                outputDirectory: targetOut, allowedRoots: [root]
            )
        }
        #expect(try Data(contentsOf: sentinel) == Data("KEEP".utf8))
    }

    @Test("CaleSurgeryCarveCommand wires CaleCommandCore.parseSurgery (--spec, --audit-only, --mode, --out) to CaleCircuitCarverMLX with JSON output")
    func surgeryCarveCLIEndToEndAndAuditOnly() throws {
        let root = try W49CaleCarverFixture.makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(CaleSurgeryCommand.configuration.commandName == "surgery")
        #expect(CaleSurgeryCarveCommand.configuration.commandName == "carve")

        let donor = W49CaleCarverFixture.makeStructuredDonor(layers: 2, experts: 4, neurons: 512, hiddenDim: 64)
        let (weightsRel, actsRel) = try W49CaleCarverFixture.writeDonorFiles(donor: donor, into: root)
        var spec = CaleCarveSpec(
            alias: "cli_spec_6b",
            carveTraces: W49CaleCarverFixture.cleanCarveTraces,
            evalPrompts: W49CaleCarverFixture.cleanEvalPrompts,
            geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 64)
        )
        spec.donorWeightsPath = weightsRel
        spec.activationsPath = actsRel
        let specURL = root.appending(component: "carve_spec.json")
        try JSONEncoder().encode(spec).write(to: specURL)

        let auditCmd = try CaleSurgeryCarveCommand.parse(["--spec", specURL.path, "--mode", "micro_jev_0p5", "--audit-only"])
        let (auditReport, auditJSON) = try auditCmd.execute(allowedRoots: [root])
        #expect(auditReport.auditOnly && auditReport.auditReport.isClean && auditReport.plan == nil)
        let decodedAudit = try JSONDecoder().decode(CaleCarveExecutionReport.self, from: Data(auditJSON.utf8))
        #expect(decodedAudit == auditReport)

        let outDir = root.appending(component: "cli_out")
        let carveCmd = try CaleSurgeryCarveCommand.parse(["--spec", specURL.path, "--mode", "specialist_6b", "--out", outDir.path])
        let (carveReport, carveJSON) = try carveCmd.execute(allowedRoots: [root])
        let decodedCarve = try JSONDecoder().decode(CaleCarveExecutionReport.self, from: Data(carveJSON.utf8))
        #expect(decodedCarve == carveReport)
        #expect(!carveReport.auditOnly && carveReport.auditReport.isClean)
        let manifest = try CaleCheckpointManifestCore.load(from: outDir)
        #expect(manifest.format == .cartridgeMLXv1 && manifest.topology.numHiddenLayers == 2)

        let outDirAlias = root.appending(component: "cli_out_alias")
        let aliasCmd = try CaleSurgeryCarveCommand.parse(["--spec", specURL.path, "--mode", "micro_jev_0p5", "--out-dir", outDirAlias.path])
        let (aliasReport, _) = try aliasCmd.execute(allowedRoots: [root])
        #expect(!aliasReport.auditOnly && aliasReport.mode == .microJev0p5)
        #expect(try CaleCheckpointManifestCore.load(from: outDirAlias).format == .cartridgeMLXv1)

        let leakedSpec = CaleCarveSpec(
            alias: "cli_leaked",
            carveTraces: [W49CaleCarverFixture.cleanEvalPrompts[0]],
            evalPrompts: W49CaleCarverFixture.cleanEvalPrompts,
            geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 64)
        )
        let leakedURL = root.appending(component: "leaked_spec.json")
        try JSONEncoder().encode(leakedSpec).write(to: leakedURL)
        let leakedOut = root.appending(component: "leaked_out")
        let leakedCmd = try CaleSurgeryCarveCommand.parse(["--spec", leakedURL.path, "--mode", "micro_jev_0p1", "--out", leakedOut.path])
        #expect(throws: BasaltError.self) { _ = try leakedCmd.execute(allowedRoots: [root]) }
        #expect(!FileManager.default.fileExists(atPath: leakedOut.path))

        let badModeCmd = try CaleSurgeryCarveCommand.parse(["--spec", specURL.path, "--mode", "bad_mode", "--audit-only"])
        #expect(throws: ValidationError.self) { _ = try badModeCmd.execute(allowedRoots: [root]) }
        let missingOutCmd = try CaleSurgeryCarveCommand.parse(["--spec", specURL.path, "--mode", "specialist_6b"])
        #expect(throws: ValidationError.self) { _ = try missingOutCmd.execute(allowedRoots: [root]) }
    }
}
