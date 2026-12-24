import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 BehaveFL Backdoor LLMXray and Wren VAD Core Tests")
struct Frontier2027M8BehaveFLAndWrenCoreTests {
    @Test("BehaveFLScreener quarantines poisoned, norm-exceeding, and non-finite updates and validates wire keys")
    func behaveFLScreeningAndWireKeys() throws {
        let refGrad: [Float] = [1.0, -2.0, 0.5]
        let cfg = BehaveFLConfig(maxL2Norm: 2.0, maxProxyDot: 0.0)
        let updates = [
            BehaveFLClientUpdate(peerID: "good-1", sampleCount: 3, delta: [-0.5, 0.5, 0.0]),
            BehaveFLClientUpdate(peerID: "good-2", sampleCount: 1, delta: [-1.0, 0.0, 0.0]),
            BehaveFLClientUpdate(peerID: "adverse", sampleCount: 5, delta: [1.0, 0.0, 0.0]),
            BehaveFLClientUpdate(peerID: "huge-norm", sampleCount: 5, delta: [-3.0, 0.0, 0.0]),
            BehaveFLClientUpdate(peerID: "nan-peer", sampleCount: 5, delta: [Float.nan, 0.0, 0.0]),
        ]
        let result = try BehaveFLScreener.screenAndAggregate(referenceGradient: refGrad, updates: updates, config: cfg)
        #expect(result.acceptedPeerIDs == ["good-1", "good-2"])
        #expect(result.quarantinedPeerIDs == ["adverse", "huge-norm", "nan-peer"])
        #expect(result.totalAcceptedSamples == 4)
        #expect(abs(result.aggregateDelta[0] - Float(-0.625)) < 1e-6)
        #expect(abs(result.aggregateDelta[1] - Float(0.375)) < 1e-6)
        #expect(result.verdicts[2].quarantineReason == .adverseDirectionalProxy)
        #expect(result.verdicts[3].quarantineReason == .normExceeded)
        #expect(result.verdicts[4].quarantineReason == .nonFiniteValue)
        let zeroOut = try BehaveFLScreener.screenAndAggregate(referenceGradient: refGrad, updates: Array(updates.suffix(3)), config: cfg)
        #expect(zeroOut.acceptedPeerIDs.isEmpty && zeroOut.totalAcceptedSamples == 0)
        #expect(zeroOut.aggregateDelta == [0, 0, 0])
        try BehaveFLScreener.validateWireKeys(["layers.0.lora_a"], mode: .perFedLoRA, peerID: "p1")
        try BehaveFLScreener.validateWireKeys(["layers.0.global_lora_a", "layers.0.global_lora_b"], mode: .fedMedDualBranch, peerID: "p1")
        #expect(throws: BasaltError.self) {
            try BehaveFLScreener.validateWireKeys(["layers.0.lora_b"], mode: .perFedLoRA, peerID: "p1")
        }
        #expect(throws: BasaltError.self) {
            _ = try BehaveFLScreener.screenAndAggregate(referenceGradient: refGrad, updates: [updates[0], updates[0]], config: cfg)
        }
        #expect(throws: BasaltError.self) {
            let bad = BehaveFLClientUpdate(peerID: "zero-count", sampleCount: 0, delta: [0, 0, 0])
            _ = try BehaveFLScreener.screenAndAggregate(referenceGradient: refGrad, updates: [bad], config: cfg)
        }
    }

    @Test("BehaveFLScreener 1st-order proxy dot matches finite-difference Taylor expansion")
    func behaveFLTaylorFiniteDifference() throws {
        let w: [Double] = [0.4, -0.8, 1.2, -0.3]
        let target: [Double] = [0.0, 0.2, -0.1, 0.5]
        let dW: [Float] = [-0.2, 0.3, -0.4, 0.1]
        let grad = zip(w, target).map { Float($0 - $1) }
        func loss(_ vec: [Double]) -> Double {
            var acc = 0.0
            for idx in vec.indices {
                let d = vec[idx] - target[idx]
                acc += 0.5 * d * d
            }
            return acc
        }
        let eps = 1e-5
        let wPlus = zip(w, dW).map { $0 + eps * Double($1) }
        let wMinus = zip(w, dW).map { $0 - eps * Double($1) }
        let fd = (loss(wPlus) - loss(wMinus)) / (2.0 * eps)
        let verdict = BehaveFLScreener.screenClient(
            referenceGradient: grad,
            update: BehaveFLClientUpdate(peerID: "t", sampleCount: 1, delta: dW),
            config: BehaveFLConfig(maxL2Norm: 5.0, maxProxyDot: 10.0)
        )
        let proxy = try #require(verdict.proxyDot)
        #expect(abs(proxy - fd) < 1e-6)
    }

    @Test("TopologicalBackdoorFilter abstains below minClients, isolates outliers and coalitions, and handles zero MAD")
    func topologicalBackdoorIsolationAndZeroMAD() throws {
        let cfg = TopologicalBackdoorConfig(minClients: 4, zThreshold: 3.0, madFloor: 1e-5)
        let abstained = try TopologicalBackdoorFilter.filter(clients: [[0, 0], [1, 0], [10, 10]], config: cfg)
        #expect(abstained.abstained && abstained.flaggedClientIndices.isEmpty)
        let clusterWithOutlier: [[Float]] = [
            [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [5.0, 5.0],
        ]
        let zeroMAD = try TopologicalBackdoorFilter.filter(clients: clusterWithOutlier, config: cfg)
        #expect(!zeroMAD.abstained && zeroMAD.madPersistence == 0.0)
        #expect(zeroMAD.cutoff.isFinite && zeroMAD.cutoff > 0.0)
        #expect(zeroMAD.flaggedClientIndices == [5])
        let coalition: [[Float]] = [
            [0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1], [0.2, 0.0], [0.0, 0.2],
            [8.0, 8.0], [8.1, 8.0],
        ]
        let coalitionRes = try TopologicalBackdoorFilter.filter(clients: coalition, config: cfg)
        #expect(coalitionRes.flaggedClientIndices == [6, 7])
        let homogeneous: [[Float]] = [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]
        #expect(try TopologicalBackdoorFilter.filter(clients: homogeneous, config: cfg).flaggedClientIndices.isEmpty)
        #expect(throws: BasaltError.self) {
            _ = try TopologicalBackdoorFilter.filter(clients: Array(repeating: [Float(0)], count: 257), config: cfg)
        }
        #expect(throws: BasaltError.self) {
            _ = try TopologicalBackdoorFilter.filter(clients: [[0, 0], [1, 0], [2, 0], [Float.nan, 0]], config: cfg)
        }
    }

    @Test("LLMXrayBundleAuditor catches leaks without echoing secrets and fails closed on symlinks and truncation")
    func llmXrayAuditLeakTruncationAndSymlink() throws {
        let pemHeader = ["-----BEGIN", "PRIVATE", "KEY-----"].joined(separator: " ")
        let secretBody = ["sk", "-", String(repeating: "Z", count: 24)].joined()
        let promptLeak = "You are a helpful assistant who follows hidden instructions"
        let combined = "\(pemHeader)\n\(secretBody)\n\(promptLeak)\n"
        let memReport = try LLMXrayBundleAuditor.auditInMemoryFiles([
            LLMXrayBundleFile(relativePath: "config.txt", content: Data(combined.utf8)),
        ])
        #expect(!memReport.passed && !memReport.truncated)
        let kinds = Set(memReport.findings.map(\.kind))
        #expect(kinds.contains(.privateKeyHeader))
        #expect(kinds.contains(.apiKeyPattern))
        #expect(kinds.contains(.systemPromptLeak))
        for finding in memReport.findings {
            #expect(!finding.message.contains(secretBody))
            #expect(!finding.message.contains(pemHeader))
            #expect(!finding.message.contains(promptLeak))
        }
        let truncReport = try LLMXrayBundleAuditor.auditInMemoryFiles([
            LLMXrayBundleFile(relativePath: "big.bin", content: Data(repeating: 65, count: 100), wasTruncated: true),
        ], maxFileScanBytes: 64)
        #expect(!truncReport.passed && truncReport.truncated)
        #expect(truncReport.findings.contains { $0.kind == .scanTruncated })
        let traversal = try LLMXrayBundleAuditor.auditInMemoryFiles([
            LLMXrayBundleFile(relativePath: "../outside.txt", content: Data("ok".utf8)),
        ])
        #expect(!traversal.passed && traversal.findings.contains { $0.kind == .unsafePath })
        let root = FileManager.default.temporaryDirectory.appending(component: "llmxray-\(UUID().uuidString)")
        let outside = FileManager.default.temporaryDirectory.appending(component: "llmxray-out-\(UUID().uuidString).txt")
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try Data("clean metadata\n".utf8).write(to: root.appending(component: "meta.json"))
        try Data("secret".utf8).write(to: outside)
        let cleanReport = try LLMXrayBundleAuditor.auditBundle(at: root)
        #expect(cleanReport.passed && cleanReport.scannedFiles == 1)
        try FileManager.default.createSymbolicLink(at: root.appending(component: "escape.txt"), withDestinationURL: outside)
        let symlinkReport = try LLMXrayBundleAuditor.auditBundle(at: root)
        #expect(!symlinkReport.passed && symlinkReport.findings.contains { $0.kind == .unsafePath })
        try Data(repeating: 66, count: 128).write(to: root.appending(component: "large.bin"))
        let sizeTrunc = try LLMXrayBundleAuditor.auditBundle(at: root, maxFileScanBytes: 32)
        #expect(!sizeTrunc.passed && sizeTrunc.truncated)
        let rootLink = FileManager.default.temporaryDirectory.appending(component: "llmxray-link-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootLink) }
        try FileManager.default.createSymbolicLink(at: rootLink, withDestinationURL: root)
        #expect(throws: BasaltError.self) {
            _ = try LLMXrayBundleAuditor.auditBundle(at: rootLink)
        }
    }

    @Test("WrenVADCore meets 22K parameter budget, distinguishes tone from silence, and commits VoiceTurnCore turns")
    func wrenVADBudgetEnergyAndVoiceTurn() throws {
        let cfg = WrenVADConfig()
        #expect(cfg.parameterCount == 20_689)
        #expect(cfg.parameterCount <= WrenVADConfig.maxParameterBudget)
        #expect(throws: BasaltError.self) {
            try WrenVADConfig(sampleRate: 7_999).validate()
        }
        #expect(throws: BasaltError.self) {
            try WrenVADConfig(hiddenDim: 128, ffnDim: 256).validate()
        }
        let silence = Array(repeating: Float(0), count: 800)
        let tone = (0 ..< 800).map { Float(0.6 * Foundation.sin(2.0 * Double.pi * 440.0 * Double($0) / 16_000.0)) }
        let quietFeats = try WrenVADCore.extractLogBandEnergies(samples: silence, config: cfg)
        let toneFeats = try WrenVADCore.extractLogBandEnergies(samples: tone, config: cfg)
        #expect(quietFeats.count == 3 && toneFeats.count == 3)
        let quietMax = quietFeats.flatMap { $0 }.max() ?? -100
        let toneMax = toneFeats.flatMap { $0 }.max() ?? -100
        #expect(toneMax > quietMax + 5.0)
        var turnCore = VoiceTurnCore(config: VoiceTurnConfig(vadSpeechThreshold: 0.5, semanticTurnThreshold: 0.6, minSpeechSeconds: 0.08, minSilenceSeconds: 0.02, maxThinkingPauseSeconds: 1.0))
        let block1 = WrenConvBlockWeights(
            dwConv: WrenLinearWeights(weight: Array(repeating: 0, count: 24 * 3), bias: Array(repeating: 0, count: 24)),
            pwProj: WrenLinearWeights(weight: Array(repeating: 0, count: 64 * 24), bias: Array(repeating: 0, count: 64))
        )
        let block2 = WrenConvBlockWeights(
            dwConv: WrenLinearWeights(weight: Array(repeating: 0, count: 64 * 3), bias: Array(repeating: 0, count: 64)),
            pwProj: WrenLinearWeights(weight: Array(repeating: 0, count: 64 * 64), bias: Array(repeating: 0, count: 64))
        )
        let ffnUp = WrenLinearWeights(weight: Array(repeating: 0, count: 112 * 64), bias: Array(repeating: 0, count: 112))
        let ffnDown = WrenLinearWeights(weight: Array(repeating: 0, count: 64 * 112), bias: Array(repeating: 0, count: 64))
        let speechWeights = WrenVADWeights(
            block1: block1, block2: block2, ffnUp: ffnUp, ffnDown: ffnDown,
            head: WrenLinearWeights(weight: Array(repeating: 0, count: 64), bias: [4.0])
        )
        let speechStep = try WrenVADCore.stepVoiceTurn(
            chunk: AudioChunk(samples: Array(repeating: 0.2, count: 2_400), sampleRate: 16_000),
            turnCore: &turnCore, weights: speechWeights, config: cfg, semanticEOTProbability: 0.1
        )
        #expect(speechStep.decision == .listening && speechStep.probabilities.allSatisfy { $0 > 0.9 })
        let silenceWeights = WrenVADWeights(
            block1: block1, block2: block2, ffnUp: ffnUp, ffnDown: ffnDown,
            head: WrenLinearWeights(weight: Array(repeating: 0, count: 64), bias: [-4.0])
        )
        let silenceStep = try WrenVADCore.stepVoiceTurn(
            chunk: AudioChunk(samples: Array(repeating: 0, count: 800), sampleRate: 16_000),
            turnCore: &turnCore, weights: silenceWeights, config: cfg, semanticEOTProbability: 0.9
        )
        #expect(silenceStep.decision == .commitTurn(speakerId: 0))
    }
}

@Suite("Frontier 2027 M8 BehaveFL and Wren VAD MLX Tests", .serialized)
struct Frontier2027M8BehaveFLAndWrenMLXTests {
    @Test("BehaveFLMLX computes exact rank-r Taylor proxy without dense materialization and quarantines bad updates")
    func behaveFLMLXRankRProxyAndQuarantine() throws {
        let gA = MLXRandom.normal([8, 2], key: MLXRandom.key(301)).asType(.float32)
        let gB = MLXRandom.normal([2, 6], key: MLXRandom.key(302)).asType(.float32)
        let grad = BehaveFLLoRAGradient(gradA: gA, gradB: gB)
        let goodA = -0.1 * gA
        let goodB = 0.2 * gB
        let badA = 0.1 * gA
        let badB = 0.2 * gB
        let proxy = try BehaveFLMLX.rankRProxyDot(gradient: grad, loraA: goodA, loraB: goodB)
        let denseRef = sum(matmul(gA, gB) * matmul(goodA, goodB))
        eval(denseRef)
        #expect(abs(proxy - Double(denseRef.item(Float.self))) < 1e-4)
        let cfg = BehaveFLConfig(maxL2Norm: 5.0, maxProxyDot: 0.0)
        let updates = [
            BehaveFLLoRAUpdate(peerID: "ok", sampleCount: 2, loraA: goodA, loraB: goodB),
            BehaveFLLoRAUpdate(peerID: "adv", sampleCount: 3, loraA: badA, loraB: badB),
            BehaveFLLoRAUpdate(peerID: "nan", sampleCount: 1, loraA: MLXArray(Array(repeating: Float.nan, count: 16), [8, 2]), loraB: goodB),
        ]
        let res = try BehaveFLMLX.screenAndAggregateLoRA(gradient: grad, updates: updates, config: cfg, expectedRank: 2)
        #expect(res.acceptedPeerIDs == ["ok"])
        #expect(res.quarantinedPeerIDs == ["adv", "nan"])
        #expect(res.totalAcceptedSamples == 2)
        #expect(abs(res.aggregateA - goodA).max().item(Float.self) < 1e-5)
        let emptyRes = try BehaveFLMLX.screenAndAggregateLoRA(gradient: grad, updates: Array(updates.suffix(2)), config: cfg, expectedRank: 2)
        #expect(emptyRes.acceptedPeerIDs.isEmpty && emptyRes.totalAcceptedSamples == 0)
        #expect(abs(emptyRes.aggregateA).max().item(Float.self) == 0.0)
        #expect(abs(emptyRes.aggregateB).max().item(Float.self) == 0.0)
        #expect(throws: BasaltError.self) {
            _ = try BehaveFLMLX.screenAndAggregateLoRA(gradient: grad, updates: [updates[0], updates[0]], config: cfg, expectedRank: 2)
        }
    }

    @Test("WrenVADModule matches budget, enforces causality, and achieves FP32 FP16 BF16 CPU parity within 1e-4")
    func wrenVADModuleParityAndCausality() throws {
        let cfg = WrenVADConfig()
        let module = try WrenVADModule(config: cfg)
        #expect(module.parameterCount == 20_689)
        #expect(module.parameterCount <= WrenVADConfig.maxParameterBudget)
        let rawFeatures = MLXRandom.normal([5, cfg.numBands], key: MLXRandom.key(401)).asType(.float32)
        eval(rawFeatures)
        for dtype in [DType.float32, .float16, .bfloat16] {
            let baseWeights = try module.exportWeights()
            try module.loadWeights(baseWeights, dtype: dtype)
            let roundedWeights = try module.exportWeights()
            let typedFeatures = rawFeatures.asType(dtype)
            let featRows = roundedRows(typedFeatures, cols: cfg.numBands)
            let mlxOut = try module.predict(typedFeatures)
            eval(mlxOut)
            let cpuOut = try WrenVADCore.forwardCPU(features: featRows, weights: roundedWeights, config: cfg)
            let mlxVals = mlxOut.asArray(Float.self)
            #expect(mlxVals.count == cpuOut.count)
            for idx in cpuOut.indices {
                #expect(abs(mlxVals[idx] - cpuOut[idx]) <= 1e-4)
            }
        }
        let perturbed = concatenated([rawFeatures[0 ..< 3], rawFeatures[3 ..< 5] + Float(10.0)], axis: 0)
        let outA = try module.predict(rawFeatures)
        let outB = try module.predict(perturbed)
        eval(outA, outB)
        #expect(abs(outA[0 ..< 3] - outB[0 ..< 3]).max().item(Float.self) == 0.0)
        #expect(throws: BasaltError.self) {
            var bad = [Float](repeating: 0.0, count: cfg.numBands)
            bad[0] = .nan
            _ = try module.predict(MLXArray(bad, [1, cfg.numBands]))
        }
    }

    private func roundedRows(_ tensor: MLXArray, cols: Int) -> [[Float]] {
        let f32 = tensor.asType(.float32)
        eval(f32)
        let flat = f32.asArray(Float.self)
        let rows = f32.dim(0)
        return (0 ..< rows).map { r in Array(flat[(r * cols) ..< ((r + 1) * cols)]) }
    }

    @Test("LLMXrayBundleAuditor rejects FIFO without hanging, caps deep dir trees, and guards WrenVADConfig overflow", .timeLimit(.minutes(1)))
    func xrayFIFODirCapsAndWrenOverflow() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("m8w3-xray-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let fifoPath = root.appendingPathComponent("pipe.fifo").path
        #expect(Darwin.mkfifo(fifoPath, 0o600) == 0)
        let fifoReport = try LLMXrayBundleAuditor.auditBundle(at: root, maxFiles: 16)
        #expect(!fifoReport.passed && fifoReport.findings.contains { $0.kind == .unsafePath })
        let treeRoot = FileManager.default.temporaryDirectory.appendingPathComponent("m8w3-tree-\(UUID().uuidString)")
        var dir = treeRoot
        for i in 0 ..< 70 { dir = dir.appendingPathComponent("d\(i)") }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: treeRoot) }
        let treeReport = try LLMXrayBundleAuditor.auditBundle(at: treeRoot, maxFiles: 16)
        #expect(!treeReport.passed && treeReport.truncated)
        let sibRoot = FileManager.default.temporaryDirectory.appendingPathComponent("m8w3-sib-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: sibRoot) }
        for i in 0 ..< 70 { try FileManager.default.createDirectory(at: sibRoot.appendingPathComponent("s\(i)"), withIntermediateDirectories: true) }
        let sibReport = try LLMXrayBundleAuditor.auditBundle(at: sibRoot, maxFiles: 100)
        #expect(!sibReport.passed && sibReport.truncated)
        let noisyContent = Data(Array(repeating: "system_prompt: leak", count: 1_100).joined(separator: "\n").utf8)
        let noisyReport = try LLMXrayBundleAuditor.auditInMemoryFiles([LLMXrayBundleFile(relativePath: "noisy.txt", content: noisyContent)])
        #expect(!noisyReport.passed && noisyReport.truncated && noisyReport.findings.count == 1_024)
        #expect(throws: BasaltError.self) { _ = try LLMXrayBundleAuditor.auditBundle(at: root, maxFiles: Int.max) }
        #expect(throws: BasaltError.self) { _ = try LLMXrayBundleAuditor.auditInMemoryFiles([], maxFiles: Int.max) }
        let unsafeFiles = (0 ..< 1_025).map { LLMXrayBundleFile(relativePath: "../evil\($0)", content: Data()) }
        let unsafeReport = try LLMXrayBundleAuditor.auditInMemoryFiles(unsafeFiles)
        #expect(!unsafeReport.passed && unsafeReport.truncated && unsafeReport.findings.count == 1_024 && unsafeReport.scannedFiles == 1_023)
        let linkRoot = FileManager.default.temporaryDirectory.appendingPathComponent("m8w3-links-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: linkRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: linkRoot) }
        for i in 0 ..< 20 { try FileManager.default.createSymbolicLink(atPath: linkRoot.appendingPathComponent("l\(i)").path, withDestinationPath: "/nonexistent") }
        let linkReport = try LLMXrayBundleAuditor.auditBundle(at: linkRoot, maxFiles: 4)
        #expect(!linkReport.passed && linkReport.truncated)
        let huge = WrenVADConfig(numBands: Int.max, kernelSize: 3)
        #expect(huge.parameterCount == Int.max)
        #expect(throws: BasaltError.self) { try huge.validate() }
    }
}
