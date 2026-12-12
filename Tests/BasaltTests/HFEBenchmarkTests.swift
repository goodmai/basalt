import Testing
import Foundation
import CryptoKit
@testable import BasaltCore
@testable import BasaltBench
@testable import BasaltCLI

private actor HFERequestRecorder {
    var count = 0
    var sawSystem = false
    var sawTools = false
    var sawImageURL = false
    var temperatures: [Double] = []
    var seeds: Set<Int> = []

    func record(_ body: Data?) -> String {
        count += 1
        guard let body,
              let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else {
            return "42"
        }
        if obj["tools"] != nil || obj["tool_choice"] != nil { sawTools = true }
        if let temp = obj["temperature"] as? Double { temperatures.append(temp) }
        if let seed = obj["seed"] as? Int { seeds.insert(seed) }
        if let msgs = obj["messages"] as? [[String: Any]] {
            if msgs.contains(where: { ($0["role"] as? String) == "system" }) { sawSystem = true }
            if let parts = msgs.first?["content"] as? [[String: Any]],
               parts.contains(where: { ($0["type"] as? String) == "image_url" }) {
                sawImageURL = true
                return "<think>1 red pixel</think>\n1"
            }
        }
        return "42"
    }

    struct Snapshot: Sendable {
        var count: Int
        var sawSystem: Bool
        var sawTools: Bool
        var sawImageURL: Bool
        var seedCount: Int
        var allTempOne: Bool
    }

    func snapshot() -> Snapshot {
        Snapshot(
            count: count,
            sawSystem: sawSystem,
            sawTools: sawTools,
            sawImageURL: sawImageURL,
            seedCount: seeds.count,
            allTempOne: temperatures.allSatisfy { $0 == 1.0 }
        )
    }
}

private actor HFEJudgePromptCapture {
    var lastPrompt = ""

    func capture(_ body: Data?) {
        if let body,
           let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
           let msgs = obj["messages"] as? [[String: Any]],
           let content = msgs.first?["content"] as? String {
            lastPrompt = content
        }
    }
}

@Suite("HFE benchmark value core: exact C(c,4)/15 combinatorics, family aggregation, and reliability gap (#1283)")
struct HFEBenchmarkCoreTests {
    @Test("Exact hypergeometric prompt pass^4 and pass@4 match closed-form golden values for n=6, k=4", arguments: [
        (0, 0.0, 0.0),
        (1, 0.0, 10.0 / 15.0),
        (2, 0.0, 14.0 / 15.0),
        (3, 0.0, 1.0),
        (4, 1.0 / 15.0, 1.0),
        (5, 5.0 / 15.0, 1.0),
        (6, 1.0, 1.0),
    ])
    func exactHypergeometricGoldenValues(c: Int, expectedPow4: Double, expectedAt4: Double) {
        let pow4 = HFEBenchmarkCore.promptPassPow(successes: c, draws: 6, k: 4)
        let at4 = HFEBenchmarkCore.promptPassAt(successes: c, draws: 6, k: 4)
        #expect(abs(pow4 - expectedPow4) < 1e-12)
        #expect(abs(at4 - expectedAt4) < 1e-12)
    }

    @Test("Combinatorial math guards invalid n<k, k<=0, negative c, and c>n cleanly")
    func guardsEdgeCombinatorics() {
        #expect(HFEBenchmarkCore.binomial(6, 4) == 15.0)
        #expect(HFEBenchmarkCore.binomial(4, 6) == 0.0)
        #expect(HFEBenchmarkCore.binomial(-1, 2) == 0.0)
        #expect(HFEBenchmarkCore.promptPassPow(successes: 3, draws: 3, k: 4) == 0.0)
        #expect(HFEBenchmarkCore.promptPassPow(successes: 6, draws: 6, k: 0) == 0.0)
        #expect(HFEBenchmarkCore.promptPassPow(successes: 99, draws: 6, k: 4) == 1.0)
        #expect(HFEBenchmarkCore.promptPassAt(successes: -2, draws: 6, k: 4) == 0.0)
        #expect(HFEBenchmarkCore.promptPassAt(successes: 1, draws: 3, k: 4) == 0.0)
    }

    static func makeFamilyDraws(familyID: String, modality: HFEModality, capability: String, successes: [Int], baseOffset: Int) -> [HFEDrawResult] {
        var draws: [HFEDrawResult] = []
        for (variant, succ) in successes.enumerated() {
            for draw in 0 ..< 6 {
                var item = HFEDrawResult(
                    promptID: "\(familyID)-v\(variant)",
                    familyID: familyID,
                    modality: modality,
                    drawIndex: draw,
                    seed: HFEBenchmarkCore.drawSeed(baseSeed: 42, promptIndex: baseOffset + variant, drawIndex: draw),
                    passed: draw < succ
                )
                item.variantIndex = variant
                item.capability = capability
                item.finalAnswer = modality == .text ? "42" : "1"
                draws.append(item)
            }
        }
        return draws
    }

    @Test("4-variant family pass^4 multiplies variant pass^4 probabilities and separates text vs image capabilities")
    func aggregatesFamilyModalityAndCapabilities() {
        let draws = Self.makeFamilyDraws(familyID: "fam-t", modality: .text, capability: "basic_math", successes: [6, 6, 5, 6], baseOffset: 0)
            + Self.makeFamilyDraws(familyID: "fam-i", modality: .image, capability: "visual_counting", successes: [4, 4, 4, 4], baseOffset: 4)
        let card = HFEBenchmarkCore.score(draws: draws, k: 4, expectedDrawsPerPrompt: 6)
        let expectedTextFamPow = 1.0 * 1.0 * (5.0 / 15.0) * 1.0
        let expectedImgFamPow = pow(1.0 / 15.0, 4.0)
        let expectedOverallPow = (expectedTextFamPow + expectedImgFamPow) / 2.0
        #expect(card.totalFamilies == 2)
        #expect(card.totalPrompts == 8)
        #expect(card.totalDraws == 48)
        #expect(abs((card.textFamilyPassPow4 ?? -1) - expectedTextFamPow) < 1e-12)
        #expect(abs((card.imageFamilyPassPow4 ?? -1) - expectedImgFamPow) < 1e-12)
        #expect(abs(card.familyPassPow4 - expectedOverallPow) < 1e-12)
        #expect(abs(card.familyPassAt4 - 1.0) < 1e-12)
        #expect(abs(card.reliabilityGap - (1.0 - expectedOverallPow)) < 1e-12)
        #expect(card.completeness == .partialSubset)
        #expect(card.capabilities.map(\.capability) == ["basic_math", "visual_counting"])
        let metrics = HFEBenchmarkCore.metricsDictionary(from: card)
        #expect(abs((metrics["hfe_family_pass_pow4"] ?? -1) - expectedOverallPow) < 1e-12)
        #expect(metrics["hfe_text_family_pass_pow4"] != nil)
        #expect(metrics["hfe_image_family_pass_pow4"] != nil)
    }

    @Test("Deterministic per-draw seed derivation produces distinct non-negative seeds across prompts and draws")
    func derivesDistinctDeterministicSeeds() {
        var seeds: Set<UInt64> = []
        for p in 0 ..< 8 {
            for d in 0 ..< 6 {
                let s1 = HFEBenchmarkCore.drawSeed(baseSeed: 1234, promptIndex: p, drawIndex: d)
                let s2 = HFEBenchmarkCore.drawSeed(baseSeed: 1234, promptIndex: p, drawIndex: d)
                #expect(s1 == s2)
                #expect(s1 <= UInt64(Int64.max))
                seeds.insert(s1)
            }
        }
        #expect(seeds.count == 48)
    }
}

@Suite("HFE grader: thinking-block stripping, Unicode-safe extraction, normalizers, and fail-closed judge (#1283)")
struct HFEGraderTests {
    @Test("Strips <think>, <|channel>thought, and extracts FINAL ANSWER cleanly including Unicode Turkish I")
    func stripsThinkingAndHandlesUnicode() {
        let qwenRaw = "<think>Let me add 17 + 25 = 42.</think>\nFINAL ANSWER: 42"
        var qwenItem = HFEPromptItem(promptID: "p1", familyID: "f1", prompt: "17+25", expectedAnswer: "42", capability: "basic_math")
        qwenItem.gradingKind = .numeric
        let qwenVerdict = HFEGrader.gradeDeterministic(item: qwenItem, rawResponse: qwenRaw)
        #expect(qwenVerdict.passed)
        #expect(qwenVerdict.finalAnswer == "42")
        #expect(qwenVerdict.reasoningTrace?.contains("17 + 25") == true)

        let gemmaRaw = "<|channel>thought\nchecking İstanbul city name\n<channel|>İstanbul\nFINAL ANSWER: İstanbul"
        var unicodeItem = HFEPromptItem(promptID: "p2", familyID: "f2", prompt: "City?", expectedAnswer: "İstanbul", capability: "geography")
        unicodeItem.gradingKind = .exactMatch
        let unicodeVerdict = HFEGrader.gradeDeterministic(item: unicodeItem, rawResponse: gemmaRaw)
        #expect(unicodeVerdict.passed)
        #expect(unicodeVerdict.finalAnswer == "İstanbul")
    }

    @Test("Numeric, ordered list, normalized text aliases, and fail-closed llm_judge modes grade accurately")
    func gradesAllDeterministicKindsAndFailsClosedOnJudge() {
        var fracItem = HFEPromptItem(promptID: "n1", familyID: "fn", prompt: "3/4?", expectedAnswer: "0.75", capability: "math")
        fracItem.gradingKind = .numeric
        #expect(HFEGrader.gradeDeterministic(item: fracItem, rawResponse: "The ratio is 3/4").passed)
        #expect(HFEGrader.gradeDeterministic(item: fracItem, rawResponse: "$0.7500001").passed)
        #expect(!HFEGrader.gradeDeterministic(item: fracItem, rawResponse: "0.5").passed)

        var listItem = HFEPromptItem(promptID: "l1", familyID: "fl", prompt: "Sort", expectedAnswer: "apple, banana, cherry", capability: "ordering")
        listItem.gradingKind = .orderedList
        #expect(HFEGrader.gradeDeterministic(item: listItem, rawResponse: "1. Apple\n2. Banana\n3. Cherry").passed)
        #expect(!HFEGrader.gradeDeterministic(item: listItem, rawResponse: "banana, apple, cherry").passed)

        var aliasItem = HFEPromptItem(promptID: "t1", familyID: "ft", prompt: "Day?", expectedAnswer: "Wednesday", capability: "logic")
        aliasItem.gradingKind = .normalizedText
        aliasItem.acceptedAliases = ["Wed"]
        #expect(HFEGrader.gradeDeterministic(item: aliasItem, rawResponse: "**Wed**.").passed)

        var judgeItem = HFEPromptItem(promptID: "j1", familyID: "fj", prompt: "Explain", expectedAnswer: "gravity", capability: "open")
        judgeItem.gradingKind = .llmJudge
        let unavailable = HFEGrader.gradeDeterministic(item: judgeItem, rawResponse: "gravity")
        #expect(!unavailable.passed)
        #expect(unavailable.gradeSource == "judge_unavailable")
    }
}

@Suite("HFE dataset loader, DJ-16 containment security, checkpoint resume, and judge client (#1283)")
struct HFELoaderAndRuntimeTests {
    static let tinyPNGBytes = Data(
        base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )!

    @Test("Loads JSONL and RFC-4180 CSV datasets with relative PNG images and rejects symlinks and path traversal")
    func loadsDatasetsAndEnforcesContainment() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("hfe-ds-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("images", isDirectory: true), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let imgURL = dir.appendingPathComponent("images/sample.png")
        try Self.tinyPNGBytes.write(to: imgURL)
        let jsonl = """
        {"prompt_id":"p0","family_id":"f0","variant_index":0,"modality":"image","capability":"visual_counting","prompt":"Count dots","expected_answer":"1","image_path":"images/sample.png","grading_kind":"numeric"}
        {"prompt_id":"p1","family_id":"f1","variant_index":0,"modality":"text","capability":"basic_math","prompt":"2+2","expected_answer":"4","grading_kind":"numeric"}
        """
        try Data(jsonl.utf8).write(to: dir.appendingPathComponent("prompts.jsonl"))

        let loaded = try HFEDatasetLoader.load(from: dir.path, modality: .all)
        #expect(loaded.prompts.count == 2)
        let uri = try HFEDatasetLoader.loadImageDataURI(imagePath: "images/sample.png", datasetRoot: loaded.datasetRoot)
        #expect(uri.hasPrefix("data:image/png;base64,"))

        let csvText = """
        prompt_id,family_id,variant_index,modality,capability,prompt,expected_answer,grading_kind,accepted_aliases
        c0,fc0,0,text,ordering,"Sort ""a, b"", cleanly",a,ordered_list,alpha|beta
        """
        let csvURL = dir.appendingPathComponent("custom.csv")
        try Data(csvText.utf8).write(to: csvURL)
        let csvLoaded = try HFEDatasetLoader.load(from: csvURL.path, modality: .text)
        #expect(csvLoaded.prompts.count == 1)
        #expect(csvLoaded.prompts[0].prompt == "Sort \"a, b\", cleanly")
        #expect(csvLoaded.prompts[0].acceptedAliases == ["alpha", "beta"])

        #expect(throws: BenchmarkError.self) {
            _ = try HFEDatasetLoader.loadImageDataURI(imagePath: "../etc/passwd", datasetRoot: loaded.datasetRoot)
        }
        let linkURL = dir.appendingPathComponent("images/symlink.png")
        try FileManager.default.createSymbolicLink(at: linkURL, withDestinationURL: imgURL)
        #expect(throws: BenchmarkError.self) {
            _ = try HFEDatasetLoader.loadImageDataURI(imagePath: "images/symlink.png", datasetRoot: loaded.datasetRoot)
        }
        let badImg = dir.appendingPathComponent("images/corrupt.png")
        try Data("not a real image at all".utf8).write(to: badImg)
        #expect(throws: BenchmarkError.self) {
            _ = try HFEDatasetLoader.loadImageDataURI(imagePath: "images/corrupt.png", datasetRoot: loaded.datasetRoot)
        }
    }

    @Test("HFEBenchmarkAdapter enforces zero system prompt, zero tools, temperature=1.0, 6 draws, multimodal image_url, and checkpoint resume")
    func executesProtocolAndResumesFromCheckpoint() async throws {
        let ckptURL = FileManager.default.temporaryDirectory.appendingPathComponent("hfe-ckpt-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: ckptURL) }

        let recorder = HFERequestRecorder()
        let endpoint = BenchmarkEndpoint.mock { req in
            if req.path == "/api/v1/stats" {
                return BenchmarkHTTPResponse(body: Data("{\"peak_memory_gb\":9.5}".utf8))
            }
            let answer = await recorder.record(req.body)
            let payload: [String: Any] = [
                "choices": [["message": ["role": "assistant", "content": answer]]],
                "usage": ["prompt_tokens": 12, "completion_tokens": 4],
            ]
            let data = try JSONSerialization.data(withJSONObject: payload)
            return BenchmarkHTTPResponse(body: data, ttftMs: 14.0, totalMs: 42.0)
        }

        let task = BenchmarkTaskSpec(
            adapter: "hfe",
            target: "model:vlm",
            params: [
                "draws": .int(6),
                "temperature": .double(1.0),
                "modality": .string("all"),
                "checkpoint": .string(ckptURL.path),
                "subset_tag": .string("hfe-smoke"),
            ]
        )
        let spec = ComposeSpec(
            name: "hfe-test",
            models: ["vlm": ComposeSpec.Model(source: .local("mlx-community/gemma-4-12B-it-qat-4bit"))],
            answer: "vlm"
        )
        let context = BenchmarkTaskContext(
            spec: spec,
            suiteName: "hfe",
            task: task,
            defaults: BenchmarkDefaultsSpec(seed: 7, temperature: 1.0),
            endpoint: endpoint
        )

        let first = try await HFEBenchmarkAdapter().evaluate(context: context)
        #expect(first.scorecard.totalFamilies == 2 && first.scorecard.totalPrompts == 8 && first.scorecard.totalDraws == 48)
        #expect(first.scorecard.familyPassPow4 == 1.0 && first.scorecard.familyPassAt4 == 1.0 && first.scorecard.reliabilityGap == 0.0)
        #expect(first.output.metrics["peak_gb"] == 9.5)
        let snap = await recorder.snapshot()
        #expect(snap.count == 48 && !snap.sawSystem && !snap.sawTools)
        #expect(snap.sawImageURL && snap.seedCount == 48 && snap.allTempOne)

        let handle = try FileHandle(forUpdating: ckptURL)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("{corrupt-trailing-line\n".utf8))
        try handle.close()

        let resumed = try await HFEBenchmarkAdapter().evaluate(context: context)
        #expect(resumed.scorecard.familyPassPow4 == 1.0)
        #expect(await recorder.count == 48)
    }

    @Test("Pluggable HFEJudgeClient grades strictly final answer, parses JSON/token verdicts, and fails closed on malformed replies")
    func evaluatesJudgeClientAndFailsClosed() async throws {
        let capture = HFEJudgePromptCapture()
        let judgeEndpoint = BenchmarkEndpoint.mock { req in
            await capture.capture(req.body)
            let body = Data("{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"{\\\"verdict\\\":\\\"correct\\\"}\"}}]}".utf8)
            return BenchmarkHTTPResponse(body: body)
        }
        let client = HFEJudgeClient(mode: .local(model: "judge-mini"), endpoint: judgeEndpoint)
        var item = HFEPromptItem(promptID: "j1", familyID: "fj1", prompt: "What color is the sky?", expectedAnswer: "blue", capability: "open")
        item.gradingKind = .llmJudge
        item.rubric = "Accept blue or azure"
        let verdict = try await client.grade(item: item, finalAnswer: "azure", reasoningTrace: "SECRET_THINK_TRACE", seed: 99)
        #expect(verdict.passed)
        #expect(verdict.gradeSource == "llm_judge:json")
        let sent = await capture.lastPrompt
        #expect(sent.contains("azure"))
        #expect(!sent.contains("SECRET_THINK_TRACE"))

        #expect(HFEJudgeClient.parseVerdict("{\"verdict\":\"incorrect\"}").passed == false)
        #expect(HFEJudgeClient.parseVerdict("CORRECT").passed == true)
        #expect(HFEJudgeClient.parseVerdict("maybe unsure").passed == false)
        #expect(HFEJudgeClient.parseVerdict("maybe unsure").source == "llm_judge:parse_failed")
    }
}

@Suite("HFE Kaggle submission target, official 544x6 completeness guard, and CLI validation (#1283)")
struct HFEKaggleSubmissionAndCLITests {
    static func makeSyntheticHFEArtifact(
        textFamilies: Int,
        imageFamilies: Int,
        drawsPerPrompt: Int = 6
    ) -> BenchmarkRunArtifact {
        var samples: [BenchmarkSampleRecord] = []
        let totalFamilies = textFamilies + imageFamilies
        for famIdx in 0 ..< totalFamilies {
            let isText = famIdx < textFamilies
            let modality: HFEModality = isText ? .text : .image
            let familyID = String(format: "hfe-%@-%03d", isText ? "t" : "i", famIdx)
            let capability = isText ? "basic_math" : "visual_counting"
            for variant in 0 ..< 4 {
                let promptID = "\(familyID)-v\(variant)"
                for draw in 0 ..< drawsPerPrompt {
                    var rec = BenchmarkSampleRecord(
                        id: "\(promptID)#draw\(draw)",
                        adapter: "hfe",
                        model: "mlx-community/gemma-4-12B-it-qat-4bit",
                        prompt: "Prompt \(promptID)",
                        answer: "42",
                        score: 1.0
                    )
                    rec.passed = true
                    rec.latencyMs = 20.0
                    rec.metadata = [
                        "hfe_prompt_id": promptID,
                        "hfe_family_id": familyID,
                        "hfe_variant_index": String(variant),
                        "hfe_modality": modality.rawValue,
                        "hfe_capability": capability,
                        "hfe_draw_index": String(draw),
                        "hfe_seed": String(draw + 1),
                        "hfe_grade_source": "deterministic:numeric",
                    ]
                    samples.append(rec)
                }
            }
        }
        var manifest = BenchmarkManifest(runID: "hfe-full-test", composeName: "gemma-4", suite: "hfe", seed: 42, temperature: 1.0)
        manifest.adapters = ["hfe"]
        let provenance = BasaltProvenance(gitCommit: "abc1234", composeSHA256: BasaltProvenance.sha256Hex("hfe"), chip: "M4 Pro", unifiedMemoryGB: 24)
        let card = BenchmarkScorecard.evaluate(metrics: ["hfe_family_pass_pow4": 1.0], gates: nil, samples: samples)
        return BenchmarkRunArtifact(manifest: manifest, provenance: provenance, scorecard: card, samples: samples)
    }

    @Test("Full 544-prompt (136x4: 228 text + 316 image) x 6-draw artifact passes kaggle-hfe validation and exports all verified bundle files with matching SHA-256 digests")
    func exportsOfficialFullKaggleBundle() throws {
        let artifact = Self.makeSyntheticHFEArtifact(textFamilies: 57, imageFamilies: 79, drawsPerPrompt: 6)
        let plan = SubmissionFormatter.build(target: .kaggleHFE, artifact: artifact, submit: BenchmarkSubmitSpec(target: .kaggleHFE))
        #expect(plan.isValid)
        let paths = Set(plan.files.map(\.relativePath))
        for required in ["submission.csv", "predictions.jsonl", "hfe_scorecard.json", "scorecard.md", "model_index.yaml", "integrity_manifest.json", "basalt_provenance.json"] {
            #expect(paths.contains(required))
        }
        let manifestFile = try #require(plan.files.first(where: { $0.relativePath == "integrity_manifest.json" }))
        let manifestObj = try #require(JSONSerialization.jsonObject(with: manifestFile.data) as? [String: Any])
        #expect(manifestObj["completeness_status"] as? String == "full_official")
        #expect(manifestObj["official_leaderboard_eligible"] as? Bool == true)
        #expect(manifestObj["total_prompts"] as? Int == 544)
        #expect(manifestObj["total_draws"] as? Int == 3264)
        let digests = try #require(manifestObj["file_sha256"] as? [String: String])
        let csvFile = try #require(plan.files.first(where: { $0.relativePath == "submission.csv" }))
        #expect(digests["submission.csv"] == BasaltProvenance.sha256Hex(csvFile.data))
    }

    @Test("Text-only 228-prompt run cannot masquerade as full HFE but succeeds with explicit --subset hfe-text-only")
    func enforcesTextOnlyVsFullIntegrityGuard() {
        let textOnly = Self.makeSyntheticHFEArtifact(textFamilies: 57, imageFamilies: 0, drawsPerPrompt: 6)
        let masqueradeFull = SubmissionFormatter.build(target: .kaggleHFE, artifact: textOnly, submit: BenchmarkSubmitSpec(target: .kaggleHFE))
        #expect(!masqueradeFull.isValid)
        #expect(masqueradeFull.validationErrors.joined().contains("544 prompts"))

        let explicitText = SubmissionFormatter.build(
            target: .kaggleHFE,
            artifact: textOnly,
            submit: BenchmarkSubmitSpec(target: .kaggleHFE, subset: "hfe-text-only")
        )
        #expect(explicitText.isValid)
        let yamlFile = explicitText.files.first(where: { $0.relativePath == "model_index.yaml" })
        let yamlText = yamlFile.map { String(decoding: $0.data, as: UTF8.self) } ?? ""
        #expect(yamlText.contains("hfe-text-only"))
    }

    @Test("Compose v2 YAML, standard registry, and CLI HFEBenchRunCommand validate options and reject invalid flags")
    func validatesComposeRegistryAndCLI() throws {
        #expect(BenchmarkAdapterID.known.contains("hfe"))
        #expect(BenchmarkAdapterID.known.contains("humanitys-first-exam"))
        #expect(BenchmarkAdapterRegistry.standard.adapter(for: "hfe")?.defaultSubmissionTarget == .kaggleHFE)

        let yaml = """
            version: 2
            name: hfe-eval
            models:
              vlm: { source: mlx-community/gemma-4-12B-it-qat-4bit }
            pipeline: { answer: vlm }
            benchmarks:
              hfe_suite:
                - adapter: hfe
                  target: model:vlm
                  params: { draws: 6, temperature: 1.0, modality: text }
                  submit:
                    target: kaggle-hfe
                    subset: hfe-text-only
                    api_key_env: KAGGLE_API_TOKEN
            """
        let spec = try ComposeFile.parse(yaml, file: "hfe.yaml")
        #expect(spec.benchmarks?.suites["hfe_suite"]?.tasks.first?.submit?.target == .kaggleHFE)

        let parsedRun = try HFEBenchRunCommand.parse([
            "hfe", "--model", "gemma-4", "--draws", "6", "--temperature", "1.0", "--modality", "text",
            "--judge", "local", "--output", "/tmp/hfe-out.json",
        ])
        #expect(parsedRun.adapter == "hfe" && parsedRun.draws == 6 && parsedRun.modality == .text)

        let parsedSubmit = try BenchCommand.Submit.parse(["artifact.json", "--target", "kaggle-hfe", "--out", "/tmp/bundle"])
        #expect(parsedSubmit.target == "kaggle-hfe" && parsedSubmit.outputDir == "/tmp/bundle")

        #expect(throws: Error.self) {
            _ = try HFEBenchRunCommand.parse(["hfe", "--draws", "3"])
        }
        #expect(throws: Error.self) {
            _ = try HFEBenchRunCommand.parse(["hfe", "--judge-api-key-env", "sk-secret123"])
        }
        #expect(throws: Error.self) {
            _ = try HFEBenchRunCommand.parse(["unknown-adapter"])
        }
        #expect(throws: Error.self) {
            _ = try HFEBenchRunCommand.parse(["hfe", "--url", "ftp://bad.host"])
        }
        #expect(throws: Error.self) {
            _ = try HFEBenchRunCommand.parse(["hfe", "--temperature", "2.5"])
        }
        #expect(throws: Error.self) {
            _ = try HFEBenchRunCommand.parse(["hfe", "--judge", "ftp://bad.judge"])
        }
    }

    @Test("HFECheckpointStore round-trip, HFEBenchRunCommand artifact/bundle persistence, and groupFamilies cover end-to-end shell paths")
    func coversCheckpointStoreAndCLIShellPersistence() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("hfe-shell-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let families = HFEBenchmarkCore.groupFamilies(HFEDatasetLoader.builtinSmokePrompts)
        #expect(families.count == 2)
        #expect(families.allSatisfy { $0.variants.count == 4 })

        let ckpt = HFECheckpointStore(fileURL: dir.appendingPathComponent("ckpt.jsonl"))
        let initial = try await ckpt.loadExisting()
        #expect(initial.completedCount == 0 && initial.skippedCorruptLines == 0)
        var draw = HFEDrawResult(promptID: "p0", familyID: "f0", modality: .text, drawIndex: 0, seed: 11, passed: true)
        draw.finalAnswer = "42"
        try await ckpt.append(draw)
        #expect(await ckpt.allCompletedDraws().count == 1)
        let stats = await ckpt.stats()
        #expect(stats.completed == 1 && stats.skippedCorrupt == 0)

        let artifactFile = dir.appendingPathComponent("artifact.json")
        let bundleDir = dir.appendingPathComponent("kaggle-bundle", isDirectory: true)
        let cmd = try HFEBenchRunCommand.parse([
            "hfe", "--model", "gemma-4", "--draws", "6", "--temperature", "1.0",
            "--modality", "text", "--subset", "hfe-smoke",
            "--output", artifactFile.path, "--submit-out", bundleDir.path,
        ])
        let ctx = cmd.buildContext(endpoint: BenchmarkEndpoint.mock { _ in BenchmarkHTTPResponse(body: Data()) })
        let opts = try HFERunOptions.from(context: ctx)
        #expect(opts.draws == 6 && opts.modality == .text && opts.explicitSubsetTag == "hfe-smoke")
        let smokeArtifact = Self.makeSyntheticHFEArtifact(textFamilies: 1, imageFamilies: 0, drawsPerPrompt: 6)
        let built = cmd.buildArtifact(
            output: BenchmarkAdapterOutput(samples: smokeArtifact.samples, metrics: smokeArtifact.scorecard.metrics),
            wallSeconds: 1.25
        )
        let scorecard = HFEBenchmarkCore.score(draws: [draw], k: 4, expectedDrawsPerPrompt: 6, explicitSubsetTag: "hfe-smoke")
        try cmd.persistOutputs(artifact: built, scorecard: scorecard)
        #expect(FileManager.default.fileExists(atPath: artifactFile.path))
        #expect(FileManager.default.fileExists(atPath: bundleDir.appendingPathComponent("submission.csv").path))
        #expect(FileManager.default.fileExists(atPath: bundleDir.appendingPathComponent("integrity_manifest.json").path))
    }
}
