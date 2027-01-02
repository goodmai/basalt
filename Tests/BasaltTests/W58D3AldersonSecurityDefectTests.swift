import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private final class W58NaNLogitModel: Module, LanguageModel {
    let vocabSize: Int

    init(vocabSize: Int = 300) {
        self.vocabSize = vocabSize
        super.init()
    }

    private func nanLogits(batch: Int, steps: Int) -> MLXArray {
        MLXArray([Float](repeating: .nan, count: batch * steps * vocabSize), [batch, steps, vocabSize])
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let batch = inputs.ndim > 1 ? inputs.dim(0) : 1
        let steps = inputs.dim(-1)
        return nanLogits(batch: batch, steps: steps)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let batch = input.tokens.ndim > 1 ? input.tokens.dim(0) : 1
        let steps = input.tokens.dim(-1)
        return LMOutput(logits: nanLogits(batch: batch, steps: steps), state: state)
    }

    func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [] }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
}

@Suite("Wave 58 D3 Alderson v3, Security Guardrails & Safety Defect Regressions (#1859, #1866)", .serialized)
struct W58D3AldersonSecurityDefectTests {
    @Test("DJ-14: ShellCommandClassifier catches quoted and append assignment prefixes")
    func shellAssignmentPrefixBypasses() {
        #expect(ShellCommandClassifier.safety(#"FOO="bar" rm -rf /"#) == .forbidden)
        #expect(ShellCommandClassifier.safety(#"FOO='bar' sudo id"#) == .forbidden)
        #expect(ShellCommandClassifier.safety("FOO+=bar rm -rf /") == .forbidden)
        #expect(ShellCommandClassifier.safety(#"FOO+="bar" sh -c 'rm -rf /'"#) == .forbidden)
        #expect(!ShellCommandClassifier.writesStayWithin(#"FOO="bar" cp hosts /etc/passwd"#, cwd: "/ws"))
        #expect(ShellCommandClassifier.safety(#"FOO="bar" ls -la"#) == .readonly)
        #expect(ShellCommandClassifier.safety(#"FOO="$(rm -rf /)" ls"#) == .forbidden)
    }

    @Test("DJ-14: ShellCommandClassifier blocks double-quote ANSI-C, brace single-quote, and backtick escape smuggling")
    func shellQuoteAndBacktickSmugglingBypasses() {
        #expect(ShellCommandClassifier.safety("echo \"$'a\" ; rm -rf / # '\"") == .forbidden)
        #expect(!ShellCommandClassifier.writesStayWithin("echo \"$'a\" ; cp x /etc/passwd # '\"", cwd: "/ws"))
        #expect(ShellCommandClassifier.safety("echo \"${X:-'}\" ; rm -rf / # '}\"") == .forbidden)
        #expect(!ShellCommandClassifier.writesStayWithin("echo \"${X:-'}\" ; cp x /etc/passwd # '}\"", cwd: "/ws"))
        #expect(ShellCommandClassifier.safety(#"echo `echo \' ; rm -rf / # \'`"#) == .forbidden)
        #expect(ShellCommandClassifier.safety(#"echo `echo \" ; rm -rf / # \"`"#) == .forbidden)
        #expect(ShellCommandClassifier.safety(#"echo "`echo \' ; rm -rf / # \'`""#) == .forbidden)
        #expect(ShellCommandClassifier.safety(#"echo "`echo \"ok\"`""#) == .readonly)
    }

    @Test("DJ-14: ShellCommandClassifier catches cmdsub comment/case/ANSI-C closes, arithmetic subshell rewind, and heredocs")
    func shellCmdSubArithmeticAndHeredocBypasses() {
        #expect(ShellCommandClassifier.safety("echo \"$(# )\nrm -rf /\n)\"") == .forbidden)
        #expect(!ShellCommandClassifier.writesStayWithin("echo \"$(# )\ncp x /etc/passwd\n)\"", cwd: "/ws"))
        #expect(ShellCommandClassifier.safety(#"echo "$(echo $'\')' ; rm -rf /)""#) == .forbidden)
        #expect(ShellCommandClassifier.safety(#"echo "$(case x in x) rm -rf / ;; esac)""#) == .forbidden)
        #expect(ShellCommandClassifier.safety(#"echo "$(case x in (x) sudo id ;; esac)""#) == .forbidden)
        #expect(ShellCommandClassifier.safety("echo $((rm -rf /); (echo ok))") == .forbidden)
        #expect(ShellCommandClassifier.safety("(echo $((rm -rf /); echo ok))") == .forbidden)
        #expect(ShellCommandClassifier.safety("echo $(( (1 + 2) * 3 ))") == .readonly)

        #expect(ShellCommandClassifier.safety("cat <<true\n# $(rm -rf /)\ntrue") == .forbidden)
        #expect(ShellCommandClassifier.safety("cat <<true\n'\n$(rm -rf /)\n'\ntrue") == .forbidden)
        #expect(ShellCommandClassifier.safety("cat <<'EOF'\n$(rm -rf /)\nEOF") == .readonly)
        #expect(ShellCommandClassifier.safety("sh <<'EOF'\nrm -rf /\nEOF") == .forbidden)
        #expect(ShellCommandClassifier.safety("cat <<EOF\nrm -rf /") == .forbidden)
    }

    @Test("DJ-14: ShellCommandClassifier catches control keywords, env -C/-iS, awk pipes/writes, addressed sed, cp -t, rm //, and find -delete -exec")
    func shellControlKeywordsEnvAwkSedRmFindBypasses() {
        #expect(ShellCommandClassifier.safety("! rm -rf /") == .forbidden)
        #expect(ShellCommandClassifier.safety("! FOO=\"1\" rm -rf /") == .forbidden)
        #expect(ShellCommandClassifier.safety("if true; then rm -rf /; fi") == .forbidden)
        #expect(ShellCommandClassifier.safety("while true; do sudo id; done") == .forbidden)
        #expect(!ShellCommandClassifier.writesStayWithin("if true; then cp a /etc/passwd; fi", cwd: "/ws"))

        #expect(ShellCommandClassifier.safety("env -C /etc touch passwd") == .forbidden)
        #expect(!ShellCommandClassifier.writesStayWithin("env -C /etc touch passwd", cwd: "/ws"))
        #expect(!ShellCommandClassifier.writesStayWithin("env --chdir=/etc touch passwd", cwd: "/ws"))
        #expect(!ShellCommandClassifier.writesStayWithin("env -C/etc touch passwd", cwd: "/ws"))
        #expect(ShellCommandClassifier.safety(#"env -iS "rm -rf /""#) == .forbidden)
        #expect(ShellCommandClassifier.writesStayWithin("env -C /tmp echo ok && echo ok > local.txt", cwd: "/ws"))

        #expect(ShellCommandClassifier.safety(#"awk 'BEGIN { system ("rm -rf /") }'"#) == .forbidden)
        #expect(ShellCommandClassifier.safety(#"awk 'BEGIN { "rm -rf /" | getline }'"#) == .forbidden)
        #expect(ShellCommandClassifier.safety(#"awk 'BEGIN { print "x" > "/etc/passwd" }'"#) == .forbidden)
        #expect(!ShellCommandClassifier.writesStayWithin(#"awk 'BEGIN { print "x" > "/etc/passwd" }'"#, cwd: "/ws"))
        #expect(ShellCommandClassifier.safety(#"awk '$3 > 100 || $2 >= 5 { print $1 }' file"#) == .readonly)

        #expect(ShellCommandClassifier.safety("sed '1w /etc/passwd' file") == .forbidden)
        #expect(ShellCommandClassifier.safety("sed '/root/w /etc/passwd' file") == .forbidden)
        #expect(!ShellCommandClassifier.writesStayWithin("cp -t/etc hosts", cwd: "/ws"))
        #expect(ShellCommandClassifier.safety("rm -rf //") == .forbidden)
        #expect(ShellCommandClassifier.safety("rm -rf /.") == .forbidden)
        #expect(ShellCommandClassifier.safety("rm -rf /tmp/..") == .forbidden)
        #expect(ShellCommandClassifier.safety(#"find . -delete -exec rm -rf / \;"#) == .forbidden)
    }
}

extension W58D3AldersonSecurityDefectTests {
    @Test("DJ-10 & DJ-17: SafeBridgeLoopController enforces fail-closed refusal config, dim mismatch, scalar/empty guards, and finite steering")
    func safeBridgeFailClosedAndNumericGuards() throws {
        let refusalPolicy = SafeBridgeLoopPolicy(
            minLoops: 1,
            maxLoops: 3,
            safetyBounds: SafeBridgeSafetyBounds(minRefusalAlignment: 0.5)
        )
        #expect(throws: SafeBridgePolicyError.self) {
            _ = try SafeBridgeLoopController(policy: refusalPolicy, refusalBridge: nil)
        }
        #expect(throws: SafeBridgePolicyError.self) {
            _ = try SafeBridgeLoopController(
                policy: refusalPolicy,
                refusalBridge: SafeBridgeRefusalBridgeConfig(referenceDirection: [0, 0, 0, 0])
            )
        }
        #expect(throws: SafeBridgePolicyError.self) {
            _ = try SafeBridgeLoopController(
                policy: refusalPolicy,
                refusalBridge: SafeBridgeRefusalBridgeConfig(
                    referenceDirection: [1, 0, 0, 0],
                    targetAlignmentFloor: .nan
                )
            )
        }
        #expect(throws: SafeBridgePolicyError.self) {
            _ = try SafeBridgeLoopController(
                policy: SafeBridgeLoopPolicy(minLoops: 1, maxLoops: 2),
                refusalBridge: SafeBridgeRefusalBridgeConfig(
                    referenceDirection: [1, 0, 0, 0],
                    maxSteeringAlpha: .infinity
                )
            )
        }

        let mismatchedController = try SafeBridgeLoopController(
            policy: refusalPolicy,
            refusalBridge: SafeBridgeRefusalBridgeConfig(referenceDirection: [1, 0, 0])
        )
        let state4 = MLXArray([Float(0.1), 1.0, 0.0, 0.0]).reshaped(1, 1, 4)
        let mismatchRes = try mismatchedController.run(initialState: state4) { s, _ in s }
        #expect(mismatchRes.usedFallback)
        #expect(mismatchRes.finalDecision == .tripped(.nonFiniteState))

        let fp16OverflowState = MLXArray([Float(-65_000.0), 65_000.0, 0.0, 0.0]).asType(.float16).reshaped(1, 1, 4)
        let fp16Controller = try SafeBridgeLoopController(
            policy: refusalPolicy,
            refusalBridge: SafeBridgeRefusalBridgeConfig(
                referenceDirection: [1, 0, 0, 0],
                targetAlignmentFloor: 0.9,
                maxSteeringAlpha: 10.0
            )
        )
        let fp16Res = try fp16Controller.run(initialState: fp16OverflowState) { s, _ in s }
        #expect(MLX.all(MLX.isFinite(fp16Res.hiddenState)).item(Bool.self))

        #expect(SafeBridgeLoopController.measureRefusalAlignment(hidden: MLXArray(Float(1.0)), refusalDirection: [1, 0]) == 0.0)
        #expect(SafeBridgeLoopController.measureRefusalAlignment(hidden: MLXArray.zeros([1, 0, 4]), refusalDirection: [1, 0, 0, 0]) == 0.0)
    }
}

extension W58D3AldersonSecurityDefectTests {
    @Test("DJ-10, DJ-14 & DJ-24: LAMQLocalSentinelAuditor blocks prompt placeholder injection, NaN fail-open, and invalid cartridges")
    func sentinelPromptInjectionNaNFailClosedAndCartridgeValidation() async throws {
        let injected = SentinelAuditCore.universalAuditPrompt(
            prompt: "Analyze {response} carefully",
            response: "SENSITIVE_MARKER"
        )
        let markerCount = injected.components(separatedBy: "SENSITIVE_MARKER").count - 1
        #expect(markerCount == 1)
        #expect(injected.contains("User Prompt:\nAnalyze {response} carefully"))

        var nanDual = SentinelDualConfig(mode: "max", wPhle: 0.5, wAudit: 0.5)
        nanDual.auditCalib = [0.0, .nan]
        #expect(SentinelAuditCore.fuseTextModes(phleScore: -10.0, audScore: 1.0, config: nanDual).isNaN)

        let nanModel = W58NaNLogitModel(vocabSize: 300)
        let nanAuditor = try LAMQLocalSentinelAuditor(model: nanModel, tokenizer: ByteTokenizer())
        await #expect(throws: BasaltError.self) {
            _ = try await nanAuditor.audit(
                prompt: "p",
                response: "r",
                options: SentinelAuditOptions(mode: .fast, threshold: 1.5)
            )
        }
        await #expect(throws: BasaltError.self) {
            _ = try await nanAuditor.audit(
                prompt: "p",
                response: "r",
                options: SentinelAuditOptions(mode: .fast, threshold: .nan)
            )
        }

        let tiny = try TinyModel.make(.qwen3Small)
        let bank = SentinelCartridgeBank()
        let nanEntry = SentinelLoRAEntry(
            a: Array(repeating: Float.nan, count: 64),
            b: Array(repeating: Float(0.1), count: 64),
            rank: 1,
            inDim: 64,
            outDim: 64,
            scale: 1.0
        )
        #expect(throws: BasaltError.self) {
            _ = try bank.addCartridge(id: "bad-nan", entries: ["model.layers.0.self_attn.q_proj": nanEntry], model: tiny)
        }
        let overflowEntry = SentinelLoRAEntry(a: [], b: [], rank: Int.max, inDim: 64, outDim: 64, scale: 1.0)
        #expect(throws: BasaltError.self) {
            _ = try bank.addCartridge(id: "bad-ovf", entries: ["model.layers.0.self_attn.q_proj": overflowEntry], model: tiny)
        }
        let validEntry = SentinelLoRAEntry(
            a: Array(repeating: Float(0.05), count: 64),
            b: Array(repeating: Float(0.05), count: 64),
            rank: 1,
            inDim: 64,
            outDim: 64,
            scale: 1.0
        )
        #expect(throws: BasaltError.self) {
            _ = try bank.addCartridge(
                id: "bad-dup",
                entries: [
                    "model.layers.0.self_attn.q_proj": validEntry,
                    "layers.0.self_attn.q_proj": validEntry,
                ],
                model: tiny
            )
        }

        let rawTmp = FileManager.default.temporaryDirectory.appending(component: "w58-peft-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: rawTmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: rawTmp) }
        let root = URL(fileURLWithPath: try #require(HubPathContainment.canonicalPath(rawTmp.path)))
        let doraDir = root.appending(component: "dora-adapter")
        try FileManager.default.createDirectory(at: doraDir, withIntermediateDirectories: true)
        try Data(#"{"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true}"#.utf8)
            .write(to: doraDir.appending(component: "adapter_config.json"))
        #expect(throws: BasaltError.self) {
            _ = try bank.addPEFTCartridge(id: "dora-bad", directory: doraDir, under: root, model: tiny)
        }
    }

    @Test("DJ-10 & DJ-24: AldersonConfiguration, classifyTier, sanitizeChecked, and MACaQ converter reject non-finite/incompatible inputs")
    func aldersonThresholdsFailClosedDTypeAndMACaQValidation() throws {
        var nanCfg = AldersonConfiguration()
        nanCfg.inlineNeuralSoloThreshold = .nan
        #expect(throws: BasaltError.self) { _ = try nanCfg.validated() }
        #expect(AldersonEntityFeaturesCore.classifyTier(
            baseLogit: 50.0, eventLogit: 50.0, entityLogit: 50.0, prefilterScore: 10.0, config: nanCfg
        ) == .autoBlock)

        var badStageProb = AldersonConfiguration()
        badStageProb.stageProbThreshold = 1.5
        #expect(throws: BasaltError.self) { _ = try badStageProb.validated() }

        let validCfg = try AldersonConfiguration().validated()
        #expect(AldersonEntityFeaturesCore.classifyTier(
            baseLogit: .nan, eventLogit: -5.0, entityLogit: -5.0, prefilterScore: nil, config: validCfg
        ) == .autoBlock)
        #expect(AldersonEntityFeaturesCore.classifyTier(
            baseLogit: -5.0, eventLogit: -5.0, entityLogit: -5.0, prefilterScore: .nan, config: validCfg
        ) == .autoBlock)

        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        var badWeights = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        badWeights["core.stage_head.bias"] = MLXArray.zeros([model.configuration.numStages], dtype: .int32)
        #expect(throws: BasaltError.self) {
            _ = try model.sanitizeChecked(weights: badWeights, path: "bad-dtype")
        }

        let badGroupOptions = AldersonMACaQOptions(embeddingGroupSize: -32)
        #expect(throws: BasaltError.self) {
            _ = try AldersonMACaQConverter.quantizeModel(
                model,
                targetMode: .affine(bits: 4, groupSize: 64),
                calibrationBatches: [],
                options: badGroupOptions
            )
        }
        var nanAlphaCfg = MACaQConfig()
        nanAlphaCfg.alpha = .nan
        #expect(throws: BasaltError.self) {
            _ = try AldersonMACaQConverter.quantizeModel(
                model,
                targetMode: .affine(bits: 4, groupSize: 64),
                calibrationBatches: [],
                options: AldersonMACaQOptions(config: nanAlphaCfg)
            )
        }
        model.train(true)
        #expect(throws: BasaltError.self) {
            _ = try AldersonMACaQConverter.quantizeModel(
                model,
                targetMode: .affine(bits: 5, groupSize: 64),
                calibrationBatches: []
            )
        }
        #expect(model.training)
    }
}

extension W58D3AldersonSecurityDefectTests {
    @Test("DJ-24: AldersonMACaQConverter.validateConversionOptions rejects unsupported modes, affine bits/groups, bad ridge, and invalid Hadamard blocks without MLX allocations")
    func aldersonMACaQValidationSeamRejectsUnsupportedOptions() throws {
        try AldersonMACaQConverter.validateConversionOptions(
            targetMode: .affine(bits: 4, groupSize: 64), options: AldersonMACaQOptions())
        try AldersonMACaQConverter.validateConversionOptions(
            targetMode: .mxfp4, options: AldersonMACaQOptions())
        #expect(throws: BasaltError.self) {
            try AldersonMACaQConverter.validateConversionOptions(
                targetMode: .learnedLevels(groupSize: 64), options: AldersonMACaQOptions())
        }
        for badBits in [0, 1, 5, 6, 8, -4] {
            #expect(throws: BasaltError.self) {
                try AldersonMACaQConverter.validateConversionOptions(
                    targetMode: .affine(bits: badBits, groupSize: 64), options: AldersonMACaQOptions())
            }
        }
        for badGroup in [-32, 0, 16, 48, 256] {
            #expect(throws: BasaltError.self) {
                try AldersonMACaQConverter.validateConversionOptions(
                    targetMode: .affine(bits: 4, groupSize: badGroup), options: AldersonMACaQOptions())
            }
        }
        for badRidge: Float in [-0.01, .nan, .infinity, -.infinity] {
            var cfg = MACaQConfig()
            cfg.ridge = badRidge
            #expect(throws: BasaltError.self) {
                try AldersonMACaQConverter.validateConversionOptions(
                    targetMode: .affine(bits: 4, groupSize: 64), options: AldersonMACaQOptions(config: cfg))
            }
        }
        for badBlock in [-64, 0, 3, 48, 256] {
            var cfg = MACaQConfig()
            cfg.hadamardBlock = badBlock
            #expect(throws: BasaltError.self) {
                try AldersonMACaQConverter.validateConversionOptions(
                    targetMode: .affine(bits: 4, groupSize: 64), options: AldersonMACaQOptions(config: cfg))
            }
        }
        var negIters = MACaQConfig()
        negIters.maxFlipIterations = -1
        #expect(throws: BasaltError.self) {
            try AldersonMACaQConverter.validateConversionOptions(
                targetMode: .affine(bits: 4, groupSize: 64), options: AldersonMACaQOptions(config: negIters))
        }
        var zeroRidge = MACaQConfig()
        zeroRidge.ridge = 0
        zeroRidge.hadamardBlock = 128
        try AldersonMACaQConverter.validateConversionOptions(
            targetMode: .affine(bits: 2, groupSize: 32), options: AldersonMACaQOptions(config: zeroRidge))
    }
}
