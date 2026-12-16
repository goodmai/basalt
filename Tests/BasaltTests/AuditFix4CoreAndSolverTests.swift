@testable import BasaltCore
import BasaltEnvs
@testable import BasaltSolver
import Foundation
import Testing

@Suite("Audit Fix 4 Core Parser, Quantization, and Config Bounds Tests")
struct AuditFix4CoreTests {
    @Test("ShellCommandClassifier handles trailing git global flags without out-of-bounds traps")
    func gitTrailingGlobalFlagsDoNotTrap() {
        #expect(ShellCommandClassifier.isGitAllowed(["-C"]) == .readonly)
        #expect(ShellCommandClassifier.isGitAllowed(["--git-dir"]) == .readonly)
        #expect(ShellCommandClassifier.isGitAllowed(["-C", "/tmp", "--work-tree"]) == .readonly)
        #expect(ShellCommandClassifier.isGitAllowed(["-C", "/tmp", "status"]) == .readonly)
        #expect(ShellCommandClassifier.isGitAllowed(["-C", "/tmp", "push", "--force"]) == .massDestructive)
        #expect(ShellCommandClassifier.safety("git -C") == .readonly)
        #expect(ShellCommandClassifier.safety("git --git-dir") == .readonly)
    }

    @Test("GRPOConfig and CodeSandboxRLVRVerifier reject empty and leading-at sandbox images without trapping")
    func sandboxImageRejectsEmptyAndLeadingAt() throws {
        let validDigest = "python@sha256:" + String(repeating: "a", count: 64)
        let badInputs = ["", "   ", "@", "@sha256:" + String(repeating: "a", count: 64)]

        for bad in badInputs {
            var cfg = GRPOConfig()
            cfg.sandboxImage = bad
            #expect(throws: BasaltError.self) {
                try cfg.validate()
            }
            #expect(throws: BasaltError.self) {
                _ = try CodeSandboxRLVRVerifier.validateImage(bad)
            }
        }

        var okCfg = GRPOConfig()
        okCfg.sandboxImage = validDigest
        try okCfg.validate()
        let parsed = try CodeSandboxRLVRVerifier.validateImage(validDigest)
        #expect(parsed.isPinnedDigest)
    }

    @Test("AgentCapabilityAnalyzer.parameter rejects reversed parentheses without trapping")
    func parameterReversedParensReturnsNil() throws {
        #expect(AgentCapabilityAnalyzer.parameter(fromListItem: "- foo )bar(: description") == nil)
        #expect(AgentCapabilityAnalyzer.parameter(fromListItem: "- foo )(: description") == nil)

        let valid = try #require(
            AgentCapabilityAnalyzer.parameter(fromListItem: "- foo )bar(Int, Required): count value")
        )
        #expect(valid.name == "foo )bar")
        #expect(valid.type == "Int")
        #expect(valid.isRequired)
        #expect(valid.description == "count value")
    }

    @Test("HFInt4PackOrder.packWord handles 0..8 element partial blocks for sequential and awqOrder")
    func int4PackWordPartialBlocksRoundTrip() {
        for length in 0 ... 8 {
            let values = (0 ..< length).map { UInt8(($0 + 1) & 0x0F) }
            let expected = values + [UInt8](repeating: 0, count: 8 - length)
            for order in HFInt4PackOrder.allCases {
                let word = HFInt4PackOrder.packWord(values, order: order)
                #expect(HFInt4PackOrder.unpackWord(word, order: order) == expected)
            }
        }

        let extra: [UInt8] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        let word = HFInt4PackOrder.packWord(extra, order: .awqOrder)
        #expect(HFInt4PackOrder.unpackWord(word, order: .awqOrder) == Array(extra.prefix(8)))
    }

    @Test("FastWeightConfigurations and GatedDeltaNet2Configuration fail cleanly on extreme ratios and Int.max dims")
    func extremeRatiosAndMaxDimsFailCleanly() throws {
        let lactOverflowRatio = #"{"vocab_size":32,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"hidden_ratio":1e30}"#
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(LaCTConfiguration.self, from: Data(lactOverflowRatio.utf8))
        }

        let lactExplicitInter = #"{"vocab_size":32,"hidden_size":64,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":2,"hidden_ratio":1e30}"#
        let decodedLact = try JSONDecoder().decode(LaCTConfiguration.self, from: Data(lactExplicitInter.utf8))
        #expect(decodedLact.intermediateSize == 256)

        let lactInterMultiOverflow = #"{"vocab_size":32,"hidden_size":64,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":2,"inter_multi":1e30}"#
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(LaCTConfiguration.self, from: Data(lactInterMultiOverflow.utf8))
        }

        let tttMaxHidden = #"{"vocab_size":32,"hidden_size":\#(Int.max),"num_hidden_layers":1,"num_attention_heads":1}"#
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(TTTConfiguration.self, from: Data(tttMaxHidden.utf8))
        }

        let titansMaxHead = #"{"vocab_size":32,"hidden_size":\#(Int.max),"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":1,"head_dim":\#(Int.max),"memory_hidden_multiplier":2}"#
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(TitansConfiguration.self, from: Data(titansMaxHead.utf8))
        }

        let gdnExpandOverflow = #"{"vocab_size":32,"hidden_size":64,"num_hidden_layers":1,"num_heads":2,"head_dim":32,"expand_v":1e30}"#
        let gdnDecodedExpand = try JSONDecoder().decode(GatedDeltaNet2Configuration.self, from: Data(gdnExpandOverflow.utf8))
        #expect(throws: BasaltError.self) {
            _ = try gdnDecodedExpand.validated()
        }

        let gdnMaxHeadDim = #"{"vocab_size":32,"hidden_size":64,"num_hidden_layers":1,"num_heads":2,"head_dim":\#(Int.max)}"#
        let gdnDecodedHead = try JSONDecoder().decode(GatedDeltaNet2Configuration.self, from: Data(gdnMaxHeadDim.utf8))
        #expect(throws: BasaltError.self) {
            _ = try gdnDecodedHead.validated()
        }

        let gdnMaxHidden = #"{"vocab_size":32,"hidden_size":\#(Int.max),"num_hidden_layers":1,"num_heads":2,"head_dim":32}"#
        let gdnDecodedHidden = try JSONDecoder().decode(GatedDeltaNet2Configuration.self, from: Data(gdnMaxHidden.utf8))
        #expect(throws: BasaltError.self) {
            _ = try gdnDecodedHidden.validated()
        }

        let gdnExplicitVDim = #"{"vocab_size":32,"hidden_size":64,"num_hidden_layers":1,"num_heads":2,"head_dim":32,"head_v_dim":64,"expand_v":1e30}"#
        let gdnValid = try JSONDecoder().decode(GatedDeltaNet2Configuration.self, from: Data(gdnExplicitVDim.utf8)).validated()
        #expect(gdnValid.headVDim == 64)
    }
}

@Suite("Audit Fix 4 Solver Safetensors and ProtocolTree Tests")
struct AuditFix4SolverTests {
    @Test("TrainedChessNNUE rejects overflowing safetensors offsets and shapes with invalidSafetensors")
    func safetensorsOverflowThrowsInvalidSafetensors() throws {
        let cases: [String] = [
            #"{"t":{"dtype":"I16","shape":[1,8],"data_offsets":[0,\#(Int.max)]}}"#,
            #"{"t":{"dtype":"I16","shape":[1,8],"data_offsets":[\#(Int.max),2]}}"#,
            #"{"t":{"dtype":"I16","shape":[1,8],"data_offsets":[\#(Int.max),\#(Int.max)]}}"#,
            #"{"t":{"dtype":"I16","shape":[\#(Int.max),2],"data_offsets":[0,0]}}"#,
            #"{"t":{"dtype":"I16","shape":[-1,8],"data_offsets":[0,0]}}"#,
        ]
        for json in cases {
            let data = Self.makeSafetensorsBlob(headerJSON: json)
            do {
                _ = try TrainedChessNNUE.load(fromSafetensorsData: data)
                Issue.record("Expected invalidSafetensors for \(json)")
            } catch TrainedChessNNUEError.invalidSafetensors {
            } catch {
                Issue.record("Unexpected error \(error) for \(json)")
            }
        }
    }

    @Test("ProtocolTree allocates strictly unique latentSlot values past 255 nodes")
    func protocolTreeUniqueLatentSlotsPastMaxNodes() throws {
        var rng = EnvRNG(seed: 11)
        let (scrambled, _) = RubikCube.scramble(depth: 5, using: &rng)
        var tree = ProtocolTree(rootState: scrambled, config: ProtocolTreeConfig(vPrune: -1.1, maxNodes: 256))
        for _ in 0 ..< 22 {
            let path = tree.selectLeafPath(focus: 0.5)
            tree.stepSelectedPath(
                path: path,
                evaluation: .init(value: 0.1, dWin: 5, dLoss: 10, curiosity: 0.0, priors: [:])
            )
        }
        #expect(tree.nodes.count > 300)
        let allocatedSlots = tree.nodes.map(\.latentSlot).filter { $0 >= 0 }
        #expect(allocatedSlots.count > 300)
        #expect(Set(allocatedSlots).count == allocatedSlots.count)
        #expect((allocatedSlots.max() ?? 0) >= 300)
    }

    @Test("ProtocolTree.bestRootAction handles tiny positive temperatures in log-space without infinity trap")
    func bestRootActionSmallTemperatureLogSpace() throws {
        var rng = EnvRNG(seed: 7)
        let (scrambled, _) = RubikCube.scramble(depth: 4, using: &rng)
        var tree = ProtocolTree(rootState: scrambled, config: ProtocolTreeConfig(vPrune: -1.1))
        tree.stepSelectedPath(
            path: [0],
            evaluation: .init(value: 0.0, dWin: 5, dLoss: 10, curiosity: 0.0, priors: [0: 0.9])
        )
        for _ in 0 ..< 6 {
            let path = tree.selectLeafPath(focus: 0.5)
            tree.stepSelectedPath(
                path: path,
                evaluation: .init(value: 0.2, dWin: 4, dLoss: 10, curiosity: 0.0, priors: [:])
            )
        }
        let rootChildren = tree.nodes[0].childIndices.map { tree.nodes[$0] }
        let maxVisits = try #require(rootChildren.map(\.visits).max())
        #expect(maxVisits > 1)
        _ = try #require(tree.bestRootAction(temperature: 0, using: &rng))

        for _ in 0 ..< 10 {
            let picked = try #require(tree.bestRootAction(temperature: 1e-4, using: &rng))
            let pickedNode = try #require(rootChildren.first { $0.action == picked })
            #expect(pickedNode.visits == maxVisits)
            #expect(scrambled.legalMask.contains(picked))
        }
        for temp in [Float(1e-5), Float(1.0), Float.infinity, Float.nan] {
            let action = try #require(tree.bestRootAction(temperature: temp, using: &rng))
            #expect(scrambled.legalMask.contains(action))
        }
    }

    private static func makeSafetensorsBlob(headerJSON: String) -> Data {
        let headerBytes = Data(headerJSON.utf8)
        var lenLE = UInt64(headerBytes.count).littleEndian
        var blob = Data(bytes: &lenLE, count: 8)
        blob.append(headerBytes)
        return blob
    }
}
