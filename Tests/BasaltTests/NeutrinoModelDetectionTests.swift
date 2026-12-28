import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Neutrino-2 detection core, DJ-16 path containment, RAM/KV budgets, download allowlist and facets (#1783)")
struct NeutrinoModelDetectionTests {
    static func makeContainerBytes(magic: String, jsonHeader: String, trailingBytes: Int = 64) -> Data {
        var data = Data(magic.utf8)
        let headerData = Data(jsonHeader.utf8)
        var length = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
        data.append(headerData)
        if trailingBytes > 0 { data.append(Data(repeating: 0x5A, count: trailingBytes)) }
        return data
    }

    static func withTempDirectory(_ body: (URL) throws -> Void) throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("neutrino2-detect-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try body(dir)
    }

    @Test("Detects model_type == neutrino2 with FV51MAC1 weights, FEAG3M01 draft head, WEIGHTS_MANIFEST.json and Fermion Community License 1.1")
    func detectsCompleteNeutrino2Directory() throws {
        try Self.withTempDirectory { dir in
            try Data(#"{"model_type":"neutrino2","hidden_size":2304}"#.utf8)
                .write(to: dir.appendingPathComponent("config.json"))
            let weightsPayload = Self.makeContainerBytes(
                magic: "FV51MAC1",
                jsonHeader: #"{"format":"fermion_v51_mac_v1","avg_bpw":1.45,"n_side":475}"#,
                trailingBytes: 128
            )
            try weightsPayload.write(to: dir.appendingPathComponent("neutrino-2-mac.weights"))
            let draftPayload = Self.makeContainerBytes(
                magic: "FEAG3M01",
                jsonHeader: #"{"format":"fermion_v51_eagle3_v2_nf4_mac_v2"}"#,
                trailingBytes: 96
            )
            try draftPayload.write(to: dir.appendingPathComponent("neutrino-2-draft-mac-v4.weights"))
            try Data(#"{"format":"fermion_v51_mac_v1","model_type":"neutrino2","avg_bpw":1.45,"parameter_billions":26.4,"files":["neutrino-2-mac.weights","neutrino-2-draft-mac-v4.weights"],"license":"Fermion Community License 1.1"}"#.utf8)
                .write(to: dir.appendingPathComponent("WEIGHTS_MANIFEST.json"))
            try Data("Licensed under Fermion Community License 1.1. Non-Apache-2.0.\n".utf8)
                .write(to: dir.appendingPathComponent("LICENSE.md"))

            let detection = try NeutrinoModelDetectionCore.detect(in: dir)
            #expect(detection.isNeutrino2 && detection.detectedByModelType && detection.hasDraftHead)
            #expect(detection.modelType == "neutrino2")
            #expect(detection.primaryWeights?.filename == "neutrino-2-mac.weights")
            #expect(detection.primaryWeights?.kind == .weightsFV51)
            #expect(detection.primaryWeights?.fileSizeBytes == Int64(weightsPayload.count))
            #expect(detection.draftHead?.filename == "neutrino-2-draft-mac-v4.weights")
            #expect(detection.draftHead?.kind == .draftEagle3)
            #expect(detection.manifest?.weightsFiles == ["neutrino-2-mac.weights", "neutrino-2-draft-mac-v4.weights"])
            #expect(detection.license.detectedInDirectory && detection.license.licenseFileName == "LICENSE.md")
            #expect(detection.license.licenseIdentifier == "Fermion Community License 1.1")
            #expect(detection.license.isCompliantAttribution && !detection.license.redistributesWeights && !detection.license.isApache2Compatible)
            #expect(detection.rejectedWeightFiles.isEmpty)

            let facets = NeutrinoModelDetectionCore.modelFacets(id: "FermionResearch/Neutrino-2", detection: detection)
            #expect(facets.quantization == "fv51" && facets.bitWidth == 1.45 && facets.parameterBillions == 26.4)
            #expect(facets.author == "FermionResearch" && facets.name == "Neutrino-2")
            #expect(facets.quantizationAliases.contains("fv51") && facets.quantizationAliases.contains("1.45bpw"))
        }
    }

    @Test("Detects neutrino2 without optional WEIGHTS_MANIFEST.json or LICENSE.md and accepts contained HF Hub blob symlinks")
    func detectsMinimalCheckpointAndHubBlobSymlink() throws {
        try Self.withTempDirectory { cacheRoot in
            let repoRoot = cacheRoot.appendingPathComponent("models--FermionResearch--Neutrino-2", isDirectory: true)
            let blobsDir = repoRoot.appendingPathComponent("blobs", isDirectory: true)
            let snapshotDir = repoRoot.appendingPathComponent("snapshots/main", isDirectory: true)
            try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: snapshotDir, withIntermediateDirectories: true)

            let blobFile = blobsDir.appendingPathComponent("abc123blob")
            let payload = Self.makeContainerBytes(magic: "FV51MAC1", jsonHeader: #"{"format":"fermion_v51_mac_v1"}"#)
            try payload.write(to: blobFile)
            try FileManager.default.createSymbolicLink(
                atPath: snapshotDir.appendingPathComponent("custom-shard.weights").path,
                withDestinationPath: "../../blobs/abc123blob"
            )
            try Data(#"{"text_config":{"model_type":"neutrino2"}}"#.utf8)
                .write(to: snapshotDir.appendingPathComponent("config.json"))

            let detection = try NeutrinoModelDetectionCore.detect(in: snapshotDir)
            #expect(detection.isNeutrino2 && detection.primaryWeights?.filename == "custom-shard.weights")
            #expect(detection.manifest == nil && !detection.license.detectedInDirectory)
            #expect(detection.license.isCompliantAttribution)
        }
    }

    @Test("DJ-16 path containment rejects escaping symlinks, FIFOs, path traversal in manifests, and corrupt containers without blocking")
    func pathContainmentRejectsEscapesFIFOsAndBadManifests() throws {
        try Self.withTempDirectory { dir in
            let fifoWeights = dir.appendingPathComponent("pipe.weights")
            try #require(Darwin.mkfifo(fifoWeights.path, 0o600) == 0)
            #expect(throws: NeutrinoDetectionError.notRegularFile("pipe.weights")) {
                try NeutrinoModelDetectionCore.inspectWeightContainer(at: fifoWeights, under: dir)
            }

            try Self.withTempDirectory { outside in
                let outsideWeights = outside.appendingPathComponent("secret.weights")
                try Self.makeContainerBytes(magic: "FV51MAC1", jsonHeader: "{}").write(to: outsideWeights)
                let escapeLink = dir.appendingPathComponent("escape.weights")
                try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: outsideWeights)
                #expect(throws: NeutrinoDetectionError.pathEscapesRoot("escape.weights")) {
                    try NeutrinoModelDetectionCore.inspectWeightContainer(at: escapeLink, under: dir)
                }

                let detection = try NeutrinoModelDetectionCore.detect(in: dir)
                #expect(!detection.isNeutrino2 && detection.rejectedWeightFiles == ["escape.weights", "pipe.weights"])

                let outsideLicense = outside.appendingPathComponent("outside-license.md")
                try Data("outside".utf8).write(to: outsideLicense)
                try FileManager.default.createSymbolicLink(
                    at: dir.appendingPathComponent("LICENSE.md"),
                    withDestinationURL: outsideLicense
                )
                #expect(throws: NeutrinoDetectionError.pathEscapesRoot("LICENSE.md")) {
                    try NeutrinoModelDetectionCore.detect(in: dir)
                }
            }
        }

        try Self.withTempDirectory { dir in
            try Data(#"{"files":["../escape.weights"]}"#.utf8)
                .write(to: dir.appendingPathComponent("WEIGHTS_MANIFEST.json"))
            #expect(throws: NeutrinoDetectionError.invalidManifest("unsafe filename '../escape.weights'")) {
                try NeutrinoModelDetectionCore.detect(in: dir)
            }
        }
    }
}

extension NeutrinoModelDetectionTests {
    @Test("4.84 GB static weights + 131K compact Fermion-KV fits <= 6.3 GB and 16 GB Mac; 131 MB draft head auto-cuts off above 32,768")
    func ramKVBudget131KAnd32KDraftCutoffMath() throws {
        let at131K = try NeutrinoModelDetectionCore.estimateRAMBudget(
            contextTokens: 131_072, kvMode: .fermionCompact, includeDraftHead: true
        )
        #expect(at131K.staticWeightBytes == 4_841_920_896)
        #expect(!at131K.draftActive && at131K.draftWeightBytes == 0 && at131K.draftKVBytes == 0)
        #expect(at131K.globalKVBytes == 1_207_959_552 && at131K.localKVBytes == 167_772_160)
        #expect(at131K.fixedConvStateBytes == 1_916_928 && at131K.totalRAMBytes == 6_219_569_536)
        #expect(at131K.fits63GBCeiling && at131K.fits16GBMac)
        #expect(at131K.fitLevel(forPhysicalRAMBytes: NeutrinoModelDetectionCore.mac16GBBytes) == .perfect)

        let all4Bit131K = try NeutrinoModelDetectionCore.estimateRAMBudget(contextTokens: 131_072, kvMode: .fermionAll4Bit)
        #expect(all4Bit131K.totalRAMBytes == 6_098_983_296 && all4Bit131K.fits63GBCeiling)

        let bf16At131K = try NeutrinoModelDetectionCore.estimateRAMBudget(contextTokens: 131_072, kvMode: .hybridBF16)
        #expect(!bf16At131K.fits63GBCeiling && bf16At131K.totalRAMBytes > 9_000_000_000)

        let at32K = try NeutrinoModelDetectionCore.estimateRAMBudget(
            contextTokens: 32_768, kvMode: .fermionCompact, includeDraftHead: true
        )
        #expect(at32K.draftActive && at32K.draftWeightBytes == 137_539_456 && at32K.draftKVBytes == 41_943_040)
        #expect(at32K.fits63GBCeiling)

        let above32K = try NeutrinoModelDetectionCore.estimateRAMBudget(
            contextTokens: 32_769, kvMode: .fermionCompact, includeDraftHead: true
        )
        #expect(!above32K.draftActive && above32K.draftWeightBytes == 0 && above32K.draftKVBytes == 0)
        #expect(NeutrinoModelDetectionCore.isDraftActive(contextTokens: 32_768))
        #expect(!NeutrinoModelDetectionCore.isDraftActive(contextTokens: 32_769))
        #expect(NeutrinoModelDetectionCore.isDraftActive(contextTokens: 32_752, requestedDraftTokens: 16))
        #expect(!NeutrinoModelDetectionCore.isDraftActive(contextTokens: 32_753, requestedDraftTokens: 16))
        #expect(NeutrinoModelDetectionCore.maxContextTokens() >= 131_072)

        #expect(throws: NeutrinoDetectionError.invalidContextTokens(-1)) {
            try NeutrinoModelDetectionCore.estimateRAMBudget(contextTokens: -1)
        }
        #expect(throws: NeutrinoDetectionError.budgetOverflow(Int.max)) {
            try NeutrinoModelDetectionCore.estimateRAMBudget(contextTokens: Int.max, kvMode: .hybridBF16)
        }
    }

    @Test("Download allowlist keeps *.weights, WEIGHTS_MANIFEST.json, config, tokenizer files and LICENSE.md while blocking traversal and binaries")
    func downloadAllowlistFiltering() {
        let candidates = [
            "neutrino-2-mac.weights", "neutrino-2-draft-mac-v4.weights", "WEIGHTS_MANIFEST.json",
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "chat_template.jinja", "LICENSE.md", "neutrino-2-mac.weights",
            "README.md", "model.safetensors", "model.gguf", "eval.py", "libfermion.dylib",
            ".weights", ".git/config", "../escape.weights", "/etc/passwd", "bad\\path.weights", "nul\0.weights",
        ]
        #expect(NeutrinoModelDetectionCore.filterDownloadableFiles(candidates) == [
            "neutrino-2-mac.weights", "neutrino-2-draft-mac-v4.weights", "WEIGHTS_MANIFEST.json",
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "chat_template.jinja", "LICENSE.md",
        ])
        let descriptor = NeutrinoModelDetectionCore.facetDescriptor()
        #expect(descriptor.quant == "fv51" && descriptor.effectiveBPW == 1.45 && descriptor.parameterBillions == 26.4)
    }
}

@Suite("Inkling-2 Neutrino runtime: side-tensor mapping, sg+Q rotation, rank-32 EoRA and 4-tap draft bridge (#1783)", .serialized)
struct Inkling2NeutrinoRuntimeTests {
    static func makeOrthogonalBlockMatrix(blocks: Int, angle: Float = 0.57) -> MLXArray {
        var values = [Float](repeating: 0, count: blocks * blocks)
        let (c, s) = (Foundation.cos(angle), Foundation.sin(angle))
        for i in 0 ..< blocks { values[i * blocks + i] = 1.0 }
        var pair = 0
        while pair + 1 < blocks {
            values[pair * blocks + pair] = c
            values[pair * blocks + pair + 1] = -s
            values[(pair + 1) * blocks + pair] = s
            values[(pair + 1) * blocks + pair + 1] = c
            pair += 2
        }
        return MLXArray(values, [blocks, blocks])
    }

    @Test("Side-tensor mapper routes side.* and router_bias tensors into canonical Inkling-2 layout and rejects duplicates or out-of-range layers")
    func sideTensorAndRouterBiasMapping() throws {
        let geometry = Inkling2NeutrinoGeometry(numLayers: 6, hiddenSize: 16, loopCoreStart: 2, loopCoreEnd: 4, loopPasses: 3, numExperts: 8)
        let raw: [String: MLXArray] = [
            "side.embed_norm.weight": MLXArray.ones([16], dtype: .float32),
            "side.norm.weight": MLXArray.ones([16], dtype: .float32),
            "side.final_input.query": MLXArray.ones([1, 16], dtype: .float32),
            "side.layers.0.attn_norm.weight": MLXArray.ones([16], dtype: .float32),
            "side.layers.0.attn_conv": MLXArray.ones([16, 4], dtype: .float32),
            "side.L1.mlp.router_bias": MLXArray((0 ..< 8).map(Float.init), [8]),
            "L2.router_bias": MLXArray((0 ..< 8).map { Float($0) * 0.5 }, [8]),
            "side.layers.2.loop_message.query": MLXArray.ones([4, 16], dtype: .float32),
            "side.layers.3.loop_message.query": MLXArray.ones([4, 16], dtype: .float32) * Float(2.0),
            "L0.moe.gu_pay": MLXArray.zeros([8, 8], dtype: .uint8),
        ]

        let result = try Inkling2NeutrinoSideMapper.mapTensors(raw, geometry: geometry)
        #expect(result.mappedSideCount == 8 && result.mappedRouterBiasLayers == [1, 2] && result.skippedKeys == ["L0.moe.gu_pay"])
        #expect(result.weights["model.language_model.embed_norm.weight"]?.shape == [16])
        #expect(result.weights["model.language_model.norm.weight"]?.shape == [16])
        #expect(result.weights["model.language_model.final_input.query"]?.shape == [1, 16])
        #expect(result.weights["model.language_model.layers.0.input_layernorm.weight"]?.shape == [16])
        #expect(result.weights["model.language_model.layers.0.post_attention_convolution.conv1d.weight"]?.shape == [16, 4, 1])
        #expect(result.weights["model.language_model.layers.1.mlp.gate.e_score_correction_bias"]?.shape == [8])
        #expect(result.weights["model.language_model.layers.2.mlp.gate.e_score_correction_bias"]?.shape == [8])
        #expect(result.weights["model.language_model.message_input.query"]?.shape == [2, 4, 16])

        #expect(throws: Inkling2NeutrinoRuntimeError.duplicateMappedTensor("model.language_model.layers.1.mlp.gate.e_score_correction_bias")) {
            _ = try Inkling2NeutrinoSideMapper.mapTensors([
                "side.L1.router_bias": MLXArray.zeros([8], dtype: .float32),
                "L1.mlp.router_bias": MLXArray.zeros([8], dtype: .float32),
            ], geometry: geometry)
        }
        #expect(throws: Inkling2NeutrinoRuntimeError.invalidLayerIndex(6, maxLayers: 6)) {
            _ = try Inkling2NeutrinoSideMapper.mapTensors(["L6.router_bias": MLXArray.zeros([8], dtype: .float32)], geometry: geometry)
        }
    }

    @Test("Input scaling sg + block-orthogonal Q rotation preserves L2 norm, round-trips via inverse, matches CPU reference and rejects non-orthogonal Q")
    func rotationOrthogonalityAndParity() throws {
        let (inFeatures, blocks) = (32, 4)
        let sgValues = (0 ..< inFeatures).map { ($0 % 3 == 0) ? Float(-1.25) : Float(0.75) }
        let sg = MLXArray(sgValues, [inFeatures])
        let qMat = Self.makeOrthogonalBlockMatrix(blocks: blocks)
        let rotation = try Inkling2NeutrinoBasisRotation(sg: sg, qMatrix: qMat, orthogonalityTolerance: 1e-5)
        #expect(rotation.isOrthogonal(tolerance: 1e-5) && rotation.orthogonalityError() < 1e-5)

        let rawX = (0 ..< (3 * inFeatures)).map { Float(($0 * 19 % 29) - 14) * 0.1 }
        let x = MLXArray(rawX, [1, 3, inFeatures])
        let rotated = try rotation.apply(x)
        let restored = try rotation.applyInverse(rotated)
        let cpuRef = try NeutrinoFV51Decoder.cpuApplyBasisRotation(
            x: rawX, tokens: 3, inFeatures: inFeatures, sg: sgValues, qMatrix: qMat.asArray(Float.self), blocks: blocks
        )
        let scaledNorm = sqrt(((x * sg) * (x * sg)).sum(axis: -1))
        let rotNorm = sqrt((rotated * rotated).sum(axis: -1))
        eval(rotated, restored, scaledNorm, rotNorm)

        #expect(MLX.max(MLX.abs(rotated - MLXArray(cpuRef, [1, 3, inFeatures]))).item(Float.self) < 1e-5)
        #expect(MLX.max(MLX.abs(restored - x)).item(Float.self) < 1e-5)
        #expect(MLX.max(MLX.abs(rotNorm - scaledNorm)).item(Float.self) < 1e-5)

        #expect(throws: Inkling2NeutrinoRuntimeError.self) {
            _ = try Inkling2NeutrinoBasisRotation(sg: sg, qMatrix: MLXArray.ones([blocks, blocks], dtype: .float32), orthogonalityTolerance: 1e-4)
        }
        var zeroSG = sgValues
        zeroSG[0] = 0
        let singular = try Inkling2NeutrinoBasisRotation(sg: MLXArray(zeroSG, [inFeatures]), qMatrix: qMat)
        #expect(throws: Inkling2NeutrinoRuntimeError.singularInputScale("sg")) {
            _ = try singular.applyInverse(rotated)
        }
    }
}

extension Inkling2NeutrinoRuntimeTests {
    @Test("Rank-32 EoRA Q/O residual adapter matches dense W + A@B across looped core 6...17, installs on TinyModel(.inkling2Loop) and rejects out-of-core layers")
    func eoraRank32ResidualParityAndModelInstall() throws {
        let rng = MLXRandom.RandomState(seed: 1783_41)
        let (inDim, outDim, rank) = (64, 48, 32)
        let baseW = MLXRandom.normal([outDim, inDim], dtype: .float32, key: rng) * Float(0.05)
        let aQ = MLXRandom.normal([outDim, rank], dtype: .float32, key: rng) * Float(0.02)
        let bQ = MLXRandom.normal([rank, inDim], dtype: .float32, key: rng) * Float(0.02)
        let aO = MLXRandom.normal([inDim, rank], dtype: .float32, key: rng) * Float(0.02)
        let bO = MLXRandom.normal([rank, outDim], dtype: .float32, key: rng) * Float(0.02)

        let bank = try Inkling2NeutrinoEoRABank.extract(
            from: ["L6.attn.q_proj.eora_A": aQ, "L6.attn.q_proj.eora_B": bQ, "L17.attn.o_proj.eora_A": aO, "L17.attn.o_proj.eora_B": bO],
            coreRange: 6 ..< 18, expectedRank: 32
        )
        let qAdapter = try #require(bank.adapter(layer: 6, projection: .qProj))
        let oAdapter = try #require(bank.adapter(layer: 17, projection: .oProj))
        #expect(qAdapter.rank == 32 && oAdapter.rank == 32)

        let x = MLXRandom.normal([1, 4, inDim], dtype: .float32, key: rng)
        let adaptedOut = try qAdapter.apply(to: matmul(x, baseW.T), input: x)
        let denseMerged = matmul(x, try qAdapter.effectiveDenseWeight(addingTo: baseW).T)
        let wrappedLinear = try Inkling2NeutrinoEoRALinear(base: Linear(weight: baseW, bias: nil), adapter: qAdapter)
        let wrappedOut = wrappedLinear(x)
        eval(adaptedOut, denseMerged, wrappedOut)
        #expect(MLX.max(MLX.abs(adaptedOut - denseMerged)).item(Float.self) < 1e-4)
        #expect(MLX.max(MLX.abs(wrappedOut - denseMerged)).item(Float.self) < 1e-4)

        let tinyAdapted = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        let tinyMerged = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        let tinyA = MLXRandom.normal([64, 32], dtype: .float32, key: rng) * Float(0.03)
        let tinyB = MLXRandom.normal([32, 64], dtype: .float32, key: rng) * Float(0.03)
        let tinyBank = try Inkling2NeutrinoEoRABank.extract(
            from: ["L2.attn.q_proj.eora_A": tinyA, "L2.attn.q_proj.eora_B": tinyB, "L3.attn.o_proj.eora_A": tinyA, "L3.attn.o_proj.eora_B": tinyB],
            coreRange: 2 ..< 4, expectedRank: 32
        )
        try tinyBank.install(onto: tinyAdapted)
        let deltaW = matmul(tinyA, tinyB)
        let origQ = tinyMerged.model.languageModel.layers[2].attention.qProj.weight
        let origO = tinyMerged.model.languageModel.layers[3].attention.oProj.weight
        let mergedQ = (origQ.asType(.float32) + deltaW).asType(origQ.dtype)
        let mergedO = (origO.asType(.float32) + deltaW).asType(origO.dtype)
        tinyMerged.model.languageModel.layers[2].attention.update(modules: ModuleChildren(values: ["q_proj": .value(Linear(weight: mergedQ, bias: nil))]))
        tinyMerged.model.languageModel.layers[3].attention.update(modules: ModuleChildren(values: ["o_proj": .value(Linear(weight: mergedO, bias: nil))]))
        tinyMerged.invalidateCompiledTraces()
        let toks = MLXArray([Int32(2), 5, 9]).reshaped(1, 3)
        let (logitsA, logitsM) = (tinyAdapted(toks, cache: nil), tinyMerged(toks, cache: nil))
        eval(logitsA, logitsM)
        #expect(MLX.max(MLX.abs(logitsA - logitsM)).item(Float.self) < 1e-3)

        #expect(throws: Inkling2NeutrinoRuntimeError.eoraOutsideLoopedCore(layer: 5, coreStart: 6, coreEnd: 18)) {
            _ = try Inkling2NeutrinoEoRAAdapter(layerIndex: 5, projection: .qProj, eoraA: aQ, eoraB: bQ)
        }
        #expect(throws: Inkling2NeutrinoRuntimeError.eoraOutsideLoopedCore(layer: 18, coreStart: 6, coreEnd: 18)) {
            _ = try Inkling2NeutrinoEoRAAdapter(layerIndex: 18, projection: .oProj, eoraA: aO, eoraB: bO)
        }
        #expect(throws: Inkling2NeutrinoRuntimeError.incompleteEoRAPair(layer: 6, projection: "q_proj")) {
            _ = try Inkling2NeutrinoEoRABank.extract(from: ["L6.attn.q_proj.eora_A": aQ])
        }
    }

    @Test("4-tap core_exit_post_l17_plus_final_norm collector captures [17, 29, 41, 48] geometry, fuses via fuse_ch_weight and bridges TinyModel(.inkling2Loop) to NeutrinoEagle3DraftHead (#228)")
    func fourTapCapturePerChannelFusionAndDraftHeadBridge() throws {
        #expect(Inkling2NeutrinoGeometry.neutrino2.fourTapVisitIds == [17, 29, 41, 48])
        #expect(Inkling2NeutrinoGeometry.neutrino2.coreExitLayer == 17)
        #expect(Inkling2NeutrinoRuntime.tapCaptureMode == "core_exit_post_l17_plus_final_norm")

        let model = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        let tokens = MLXArray([Int32(1), 7, 15, 3]).reshaped(1, 4)
        let stockLogits = model(tokens, cache: nil)
        let captured = try Inkling2NeutrinoRuntime.captureFourTaps(model: model, tokens: tokens, cache: nil, includeLogits: true)
        let capturedLogits = try #require(captured.logits)
        eval(stockLogits, capturedLogits, captured.finalHidden)

        #expect(captured.tapVisitIds == [3, 5, 7, 10] && captured.taps.count == 4)
        #expect(captured.taps.allSatisfy { $0.shape == [1, 4, 64] })
        #expect(MLX.max(MLX.abs(capturedLogits - stockLogits)).item(Float.self) < 1e-5)
        #expect(MLX.max(MLX.abs(captured.taps[3] - captured.finalHidden)).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(captured.taps[0] - captured.taps[1])).item(Float.self) > 1e-6)

        let rng = MLXRandom.RandomState(seed: 1783_77)
        let fuseW = MLXRandom.normal([4, 64], dtype: .float32, key: rng) * Float(0.25)
        let fuseB = MLXRandom.normal([64], dtype: .float32, key: rng) * Float(0.05)
        let fused = try Inkling2NeutrinoRuntime.fusePerChannel(taps: captured.taps, fuseChWeight: fuseW, fuseChBias: fuseB)
        var manual = MLXArray.zeros([1, 4, 64], dtype: .float32)
        for i in 0 ..< 4 { manual = manual + captured.taps[i].asType(.float32) * fuseW[i].reshaped(1, 1, 64) }
        manual = manual + fuseB.reshaped(1, 1, 64)
        eval(fused, manual)
        #expect(MLX.max(MLX.abs(fused.asType(.float32) - manual)).item(Float.self) < 1e-5)

        let draftHeader = NeutrinoEagle3Header(
            shape: NeutrinoEagle3ModelShape(vocabSize: 256, hiddenSize: 64, intermediateSize: 128, numLayers: 2),
            attention: NeutrinoEagle3AttentionConfig(
                numAttentionHeads: 4, numKeyValueHeads: 2, headDim: 16, layerWindows: [64, 64], targetLayerIds: captured.tapVisitIds
            ),
            limits: NeutrinoEagle3DraftLimits(maxDraftTokens: 4, contextCutoff: 32_768)
        )
        let draftHead = try withRandomState(rng) { try NeutrinoEagle3DraftHead(header: draftHeader) }
        let embeddings = model.embedding(tokens)
        let proposal = try Inkling2NeutrinoRuntime.proposeDraftsFromCapturedTaps(
            captured: captured, tokenEmbeddings: embeddings, draftHead: draftHead,
            contextLength: 1024, fuseChWeight: fuseW, options: NeutrinoDraftRolloutOptions(maxSteps: 4, temperature: 0, seed: 42)
        )
        #expect(!proposal.disabledByContextCutoff && proposal.count == 4 && proposal.tokens.allSatisfy { (0 ..< 256).contains($0) })

        let cutoffProposal = try Inkling2NeutrinoRuntime.proposeDraftsFromCapturedTaps(
            captured: captured, tokenEmbeddings: embeddings, draftHead: draftHead,
            contextLength: 32_769, fuseChWeight: fuseW, options: NeutrinoDraftRolloutOptions(maxSteps: 4, temperature: 0, seed: 42)
        )
        #expect(cutoffProposal.disabledByContextCutoff && cutoffProposal.isEmpty)
    }

    @Test("NeutrinoRAMBudgetEstimate clamps direct Int64.max sums and rejects negative or overflowing decoded payloads")
    func ramBudgetEstimateOverflowAndCodableBounds() throws {
        let extremeKV = NeutrinoRAMBudgetEstimate.KVBreakdown(
            globalBytes: Int64.max, localBytes: Int64.max, draftKVBytes: 1, fixedConvBytes: 1
        )
        #expect(extremeKV.totalBytes == Int64.max)
        let extremeBudget = NeutrinoRAMBudgetEstimate(
            contextTokens: 1024, kvMode: .fermionCompact, staticWeightBytes: Int64.max,
            draftWeightBytes: Int64.max, kv: extremeKV, draftActive: true
        )
        #expect(extremeBudget.totalRAMBytes == Int64.max)
        let valid = try NeutrinoModelDetectionCore.estimateRAMBudget(contextTokens: 4096, includeDraftHead: true)
        let encoded = try JSONEncoder().encode(valid)
        #expect(try JSONDecoder().decode(NeutrinoRAMBudgetEstimate.self, from: encoded) == valid)
        let overflowJSON = Data(
            #"{"contextTokens":1,"kvMode":"fermion_compact","staticWeightBytes":9223372036854775807,"draftWeightBytes":1,"kv":{"globalBytes":0,"localBytes":0,"draftKVBytes":0,"fixedConvBytes":0},"draftActive":false}"#.utf8
        )
        #expect(throws: DecodingError.self) { _ = try JSONDecoder().decode(NeutrinoRAMBudgetEstimate.self, from: overflowJSON) }
        let negKVJSON = Data(#"{"globalBytes":-1,"localBytes":0,"draftKVBytes":0,"fixedConvBytes":0}"#.utf8)
        #expect(throws: DecodingError.self) { _ = try JSONDecoder().decode(NeutrinoRAMBudgetEstimate.KVBreakdown.self, from: negKVJSON) }
    }
}
