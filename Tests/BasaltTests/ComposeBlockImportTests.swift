import BasaltCore
import Foundation
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI

@Suite("Loss-aware Compose block import (#1674)")
struct ComposeBlockImportTests {
    private func graph() -> ComposeBlockGraph {
        ComposeBlockGraph(nodes: [
            .init(id: "z", kind: .model, label: "Z", modelOrRef: "repo/z"),
            .init(id: "a", kind: .model, label: "A", modelOrRef: " repo/a "),
            .init(id: "out", kind: .output, label: "Output", modelOrRef: "json"),
        ], edges: [.init(from: "z", to: "out"), .init(from: "a", to: "out")])
    }

    @Test(arguments: [false, true])
    func starterRoundTrip(withSettings: Bool) throws {
        let config = DistillationStudioConfig(
            teacherModel: "repo/\"t\"\\folder",
            objective: .init(lossWeights: .init(kl: 0.1, jsd: 0.2, srkl: 0.7), temperature: 1.5, onPolicyFraction: 0),
            features: .init(photonMode: .photon16x, jepaAlignmentEnabled: true, sparseCopyBankEnabled: true),
            colab: .init(accelerator: .g4, dilocoInnerSteps: 16)
        )
        let settings = withSettings ? config : nil
        let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo", distillation: settings)
        let document = try ComposeFile.importBlocks(yaml)
        #expect(document.distillation == settings)
        let result = try document.graph.compileComposeV3YAML(name: document.name, distillation: document.distillation)
        #expect(yaml.utf8.elementsEqual(result.utf8))
        let original = try ComposeFile.parse(yaml, file: "original")
        let reopened = try ComposeFile.parse(result, file: "reopened")
        #expect(original == reopened)
        #expect(document.graph.nodes.map(\.kind) == [.rag, .model, .guardrail, .output])
    }

    @Test func quotedConditionAndLiteralStrings() throws {
        let label = "a=\"#b: 'c', [d]\"\\tail"
        let source = "repo/模型\"\\nested\tline\u{2028}end"
        let input = ComposeBlockGraph(nodes: [
            .init(id: "r", kind: .router, label: "R", modelOrRef: "repo/router"),
            .init(id: "m", kind: .model, label: "M", modelOrRef: source),
            .init(id: "t", kind: .tool, label: "T", modelOrRef: "status"),
            .init(id: "o", kind: .output, label: "O", modelOrRef: "json"),
        ], edges: [
            .init(from: "r", to: "m", condition: "true=" + label),
            .init(from: "m", to: "t"), .init(from: "t", to: "o"),
        ])
        let yaml = try input.compileComposeV3YAML(name: "quoted")
        let spec = try ComposeFile.parse(yaml, file: "quoted")
        let steps = try #require(spec.graphs["default"]?.steps)
        #expect(steps.map(\.id) == ["r", "m", "t", "o"])
        let model = try #require(steps.first { $0.id == "m" })
        #expect(model.when?.decide["true"] == label)
        #expect(spec.models["m"]?.source == .local(source))
        let imported = try ComposeFile.importBlocks(yaml)
        #expect(imported.graph.edges == input.edges)
        #expect(imported.graph.nodes.map(\.kind) == input.nodes.map(\.kind))
        #expect(imported.graph.nodes.map(\.modelOrRef) == input.nodes.map(\.modelOrRef))
    }

    @Test func multiInputConditionHasNoUniqueEdge() throws {
        var first = graph()
        first.edges[0].condition = "route=fast"
        var second = graph()
        second.edges[1].condition = "route=fast"
        let yaml = try first.compileComposeV3YAML(name: "demo")
        let other = try second.compileComposeV3YAML(name: "demo")
        #expect(yaml == other)
        #expect(throws: ComposeBlockImportError.ambiguousCondition(id: "out")) {
            try ComposeFile.importBlocks(yaml)
        }
    }

    @Test func primaryModelAndNeedsUseCompilerOrder() throws {
        let promoted = try graph().promoteToSimple(presetID: "demo", displayName: "Demo")
        #expect(promoted.primaryModel == "repo/a")
        let source = promoted.composeYAML
        let original = try ComposeFile.parse(source, file: "demo")
        #expect(original.graphs["default"]?.steps.last?.model == "a")
        let imported = try ComposeFile.importBlocks(source)
        #expect(imported.graph.nodes.map(\.id) == ["a", "z", "out"])
        let swapped = source.replacingOccurrences(of: #"["a", "z"]"#, with: #"["z", "a"]"#)
        let parsed = try ComposeFile.parse(swapped, file: "reordered")
        #expect(parsed.graphs["default"]?.steps.last?.needs == ["z", "a"])
        #expect(throws: ComposeBlockImportError.wouldChangeSource) { try ComposeFile.importBlocks(swapped) }
    }

    @Test func deepInputIsRejectedBeforeComposition() {
        let start = "version: 3\nmodels:\n"
        for fragment in [
            "  layers: " + String(repeating: "[", count: 40) + "0" + String(repeating: "]", count: 40),
            "  key: [\n    1\n  ]",
            "  " + String(repeating: "- ", count: 64) + "0",
            "          tooDeep: 1",
        ] {
            let input = start + fragment + "\n"
            #expect(throws: ComposeBlockImportError.unsupported) { try ComposeFile.importBlocks(input) }
        }
    }

    @Test func duplicateMappingKeysAreReported() throws {
        let source = try graph().compileComposeV3YAML(name: "demo")
        for (original, changed) in [
            ("version: 3", "version: 3\nversion: 3"),
            ("models:", "models:\n  a:\n    source: \"repo/not-a\""),
            ("source: \"repo/a\"", "source: \"repo/other\"\n    source: \"repo/a\""),
            ("type: model", "type: model\n        type: model"),
        ] {
            let changedSource = source.replacingOccurrences(of: original, with: changed)
            try #require(changedSource != source)
            do {
                _ = try ComposeFile.importBlocks(changedSource)
                Issue.record("Expected duplicate key")
            } catch {
                guard case .duplicateKey(let line) = error, let line, line > 0 else {
                    Issue.record("Unexpected diagnostic \(error)")
                    continue
                }
            }
        }
    }

    @Test func escapedStringsAndAnchors() throws {
        for value in ["repo/a&b", "repo/a*b", "repo/a#b", "repo/a\""] {
            var example = graph()
            example.nodes[1].modelOrRef = value
            let yaml = try example.compileComposeV3YAML(name: "demo")
            let document = try ComposeFile.importBlocks(yaml)
            #expect(document.graph.nodes.first { $0.id == "a" }?.modelOrRef == value)
        }
        let source = try graph().compileComposeV3YAML(name: "demo")
        for value in ["&anchor", "*anchor", "x\u{2028}name: 4"] {
            let input = source.replacingOccurrences(of: "name: \"demo\"", with: "name: " + value)
            #expect(throws: ComposeBlockImportError.unsupported) { try ComposeFile.importBlocks(input) }
        }
        let malformed = source.replacingOccurrences(of: "name: \"demo\"", with: "name: [}")
        do {
            _ = try ComposeFile.importBlocks(malformed)
            Issue.record("Expected invalid YAML")
        } catch {
            guard case .invalid(let line, let column) = error else {
                Issue.record("Unexpected diagnostic \(error)")
                return
            }
            #expect(line == 2 && column != nil)
        }
    }

    @Test func allOutputsSurviveCompilation() throws {
        var example = graph()
        example.nodes.append(.init(id: "out2", kind: .output, label: "Secondary", modelOrRef: "text"))
        example.edges.append(.init(from: "a", to: "out2"))
        let source = try example.compileComposeV3YAML(name: "multi")
        let imported = try ComposeFile.importBlocks(source)
        #expect(imported.graph.nodes.filter { $0.kind == .output }.map(\.id).sorted() == ["out", "out2"])
        #expect(imported.graph.nodes.first { $0.id == "out2" }?.modelOrRef == "text")
        #expect(try imported.graph.compileComposeV3YAML(name: imported.name) == source)
    }

    @Test func rejectNonPortablePathsAndNewlines() throws {
        for path in ["./local", "../other"] {
            var example = graph()
            example.nodes[0].modelOrRef = path
            #expect(throws: ComposeBlockCompileError.self) { try example.compileComposeV3YAML(name: "test") }
        }
        for suffix in ["\r", "\n", "\r\n", "\r\nb", "\u{0085}", "\u{2028}", "\u{2029}"] {
            let invalid = "org/a" + suffix
            #expect(throws: DistillationStudioValidationError.invalidModelReference("teacher")) {
                try DistillationStudioConfig(teacherModel: invalid).validate()
            }
            #expect(throws: DistillationStudioValidationError.invalidModelReference("student")) {
                try DistillationStudioConfig(studentModel: invalid).validate()
            }
        }
        let yaml = try graph().compileComposeV3YAML(name: "settings", distillation: .init(teacherModel: "org/a"))
        for escaped in [#"\r"#, #"\n"#, #"\r\n"#, #"\u2028"#] {
            let invalid = yaml.replacingOccurrences(of: "org/a", with: "org/a" + escaped + "b")
            #expect(throws: ServeConfigError.self) { try ComposeFile.parse(invalid, file: "settings") }
        }
    }

    @Test func unsupportedOrInvalidSourceIsRefused() throws {
        let source = try graph().compileComposeV3YAML(name: "demo")
        for (original, changed) in [
            ("id: \"z\"", "id: \"a\""),
            ("needs: [\"a\", \"z\"]", "needs: [\"out\"]"),
            ("model: \"z\"", "model: \"missing\""),
            ("type: model", "type: model\n        unsupported: true"),
            ("source: \"repo/a\"", "source: ${distillation_teacher}"),
            ("version: 3", "version: 2"),
            ("name: \"demo\"", "name: ["),
        ] {
            let changedSource = source.replacingOccurrences(of: original, with: changed)
            #expect(changedSource != source)
            #expect(throws: ComposeBlockImportError.self) { try ComposeFile.importBlocks(changedSource) }
        }
        let oversized = String(repeating: " ", count: ServeConfigFile.maxBytes + 1)
        #expect(throws: ComposeBlockImportError.tooLarge) { try ComposeFile.importBlocks(oversized) }
    }
}

extension ComposeBlockImportTests {
    @Test func validButLossySourcesNeverBecomeBlocks() throws {
        let yaml = try graph().compileComposeV3YAML(name: "demo")
        let option = yaml.replacingOccurrences(of: "type: model", with: "type: model\n        max_tokens: 17")
        for input in [option, yaml + "# keep this comment\n", yaml + "memory: auto\n"] {
            _ = try ComposeFile.parse(input, file: "valid")
            #expect(throws: ComposeBlockImportError.wouldChangeSource) { try ComposeFile.importBlocks(input) }
        }
    }

    @Test func secretPatternsCannotBeExported() {
        let marker = "sk-" + String(repeating: "x", count: 24)
        var example = graph()
        example.nodes[0].modelOrRef = "repo/" + marker
        #expect(throws: ComposeBlockCompileError.containsSecret) { try example.compileComposeV3YAML(name: "demo") }
        #expect(throws: ComposeBlockCompileError.containsSecret) {
            try graph().promoteToSimple(presetID: "demo", displayName: marker)
        }
    }

    @Test func compilerRejectsUnrepresentableEdits() {
        var example = graph()
        for value in ["route=a\r\nb", "route=${distillation_teacher}"] {
            example.edges[0].condition = value
            #expect(throws: ComposeBlockCompileError.self) { try example.compileComposeV3YAML(name: "bad") }
        }
        example = graph()
        example.nodes[2].modelOrRef = "xml"
        #expect(throws: ComposeBlockCompileError.self) { try example.compileComposeV3YAML(name: "bad") }
        example = .starterTemplate
        example.nodes[2].modelOrRef = "unmapped-policy"
        #expect(throws: ComposeBlockCompileError.self) { try example.compileComposeV3YAML(name: "bad") }
        example = graph()
        example.nodes[0].modelOrRef = "${distillation_teacher}"
        #expect(throws: ComposeBlockCompileError.self) {
            try example.compileComposeV3YAML(name: "bad", distillation: .init())
        }
    }
}

@Suite("Compose source revisions (#1674)")
struct ComposeBlockRevisionTests {
    @Test func explicitAcceptanceDoesNotInventSettings() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let previous = state.graph
        let yaml = try previous.compileComposeV3YAML(name: "plain")
        let verified = try ComposeFile.importBlocks(yaml)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(yaml))
        let revision = state.mutationGeneration
        #expect(state.graph == previous)
        #expect(ComposeBlockBuilderReducer.reduce(&state, .requestExportRawYAML).isEmpty)
        _ = ComposeBlockBuilderReducer.reduce(&state, .acceptYAML(verified, generation: revision))
        #expect(!state.isEditingYAML && !state.includesDistillation)
        #expect(state.graph == previous)
        #expect(state.pipelineName == "plain")
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateRemoteStatus(.init(phase: .completed)))
        _ = ComposeBlockBuilderReducer.reduce(&state, .compileYAML)
        #expect(state.compiledYAML.utf8.elementsEqual(yaml.utf8))
        let effects = ComposeBlockBuilderReducer.reduce(&state, .requestExportRawYAML)
        guard case .exportCompiledYAML(let exported, _) = try #require(effects.first) else {
            Issue.record("Expected an explicit export")
            return
        }
        #expect(exported.utf8.elementsEqual(yaml.utf8))
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateTemperature(2.5))
        #expect(state.includesDistillation && state.compiledYAML.contains("distillation_temperature"))
    }

    @Test func unsupportedAndDeclinedEditsKeepTheSource() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let graph = state.graph
        let original = state.compiledYAML
        let draft = original + "# preserve\n"
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(draft))
        let revision = state.mutationGeneration
        do {
            _ = try ComposeFile.importBlocks(draft)
            Issue.record("Lossy source accepted")
        } catch {
            _ = ComposeBlockBuilderReducer.reduce(&state, .yamlImportFailed(error, generation: revision))
        }
        #expect(state.yamlImportError == .wouldChangeSource)
        #expect(state.isEditingYAML)
        #expect(state.graph == graph && state.compiledYAML == original)
        _ = ComposeBlockBuilderReducer.reduce(&state, .leaveYAML)
        #expect(state.yamlDraft?.utf8.elementsEqual(draft.utf8) == true)
        #expect(!state.isEditingYAML && state.graph == graph && state.compiledYAML == original)
    }

    @Test func staleOrByteDifferentResultCannotRewriteGraph() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        var graph = ComposeBlockGraph.starterTemplate
        graph.nodes[1].modelOrRef = "repo/café"
        let first = try graph.compileComposeV3YAML(name: "demo")
        let second = first.replacingOccurrences(of: "café", with: "cafe\u{301}")
        let earlier = try ComposeFile.importBlocks(first)
        let current = try ComposeFile.importBlocks(second)
        #expect(first == second && !first.utf8.elementsEqual(second.utf8))
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(first))
        let old = state.mutationGeneration
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(second))
        let revision = state.mutationGeneration
        let snapshot = state
        _ = ComposeBlockBuilderReducer.reduce(&state, .acceptYAML(current, generation: old))
        _ = ComposeBlockBuilderReducer.reduce(&state, .acceptYAML(earlier, generation: revision))
        _ = ComposeBlockBuilderReducer.reduce(&state, .yamlImportFailed(.unsupported, generation: old))
        #expect(state == snapshot)
        _ = ComposeBlockBuilderReducer.reduce(&state, .setPipelineName("new-name"))
        let edited = state
        _ = ComposeBlockBuilderReducer.reduce(&state, .acceptYAML(current, generation: revision))
        #expect(state == edited && state.yamlDraft?.utf8.elementsEqual(second.utf8) == true)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(second))
        let pending = state.mutationGeneration
        _ = ComposeBlockBuilderReducer.reduce(&state, .setMode(.simple))
        let simple = state
        _ = ComposeBlockBuilderReducer.reduce(&state, .acceptYAML(current, generation: pending))
        _ = ComposeBlockBuilderReducer.reduce(&state, .yamlImportFailed(.unsupported, generation: pending))
        #expect(state == simple)
    }

    @Test func revisionInvalidatesPromotionAndExport() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let promote = ComposeBlockBuilderAction.requestPromoteToSimple(presetID: "different", displayName: "Preset")
        for action in [
            ComposeBlockBuilderAction.setPipelineName("changed"), .loadStarterTemplate,
            .updateTemperature(2.5), .removeNode(id: "safety_gate"),
        ] {
            let effects = ComposeBlockBuilderReducer.reduce(&state, promote)
            guard case .persistPromotedPreset(let payload, let revision) = try #require(effects.first) else {
                Issue.record("Expected promotion")
                return
            }
            _ = ComposeBlockBuilderReducer.reduce(&state, action)
            let edited = state
            _ = ComposeBlockBuilderReducer.reduce(&state, .promotionSucceeded(payload, generation: revision))
            #expect(edited == state)
        }
        let effects = ComposeBlockBuilderReducer.reduce(&state, .requestExportRawYAML)
        guard case .exportCompiledYAML(_, let generation) = try #require(effects.first) else {
            Issue.record("Expected export")
            return
        }
        _ = ComposeBlockBuilderReducer.reduce(&state, .setPipelineName("later"))
        let later = state
        _ = ComposeBlockBuilderReducer.reduce(&state, .yamlExportSucceeded(generation: generation))
        #expect(later == state)
    }

    @Test(arguments: [true, false])
    func effectsRemainIndependent(exportFirst: Bool) throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let promote = ComposeBlockBuilderAction.requestPromoteToSimple(presetID: "saved", displayName: "Saved")
        let export = ComposeBlockBuilderAction.requestExportRawYAML
        let first = ComposeBlockBuilderReducer.reduce(&state, exportFirst ? export : promote)
        let second = ComposeBlockBuilderReducer.reduce(&state, exportFirst ? promote : export)
        guard case .persistPromotedPreset(let payload, let promotion) = try #require((exportFirst ? second : first).first),
              case .exportCompiledYAML(_, let exported) = try #require((exportFirst ? first : second).first) else {
            Issue.record("Expected promotion and export")
            return
        }
        #expect(state.pendingPromotionGeneration == promotion)
        #expect(state.pendingExportGeneration == exported)
        #expect(exported != promotion)
        _ = ComposeBlockBuilderReducer.reduce(&state, .promotionSucceeded(payload, generation: promotion))
        #expect(state.pendingExportGeneration == exported && state.promotedPreset == payload)
        _ = ComposeBlockBuilderReducer.reduce(&state, .yamlExportSucceeded(generation: exported))
        #expect(state.pendingExportGeneration == nil && state.promotedPreset == payload)
    }

    @Test func failedEditsDoNotInvalidateAcceptedSettings() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let yaml = state.compiledYAML
        _ = ComposeBlockBuilderReducer.reduce(&state, .requestColabSync)
        _ = ComposeBlockBuilderReducer.reduce(&state, .requestExportRawYAML)
        let export = try #require(state.pendingExportGeneration)
        let sync = try #require(state.activeSyncGeneration)
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateTemperature(.nan))
        #expect(state.pendingExportGeneration == export)
        #expect(state.activeSyncGeneration == sync)
        let badStatus = DiLoCoRemoteStatus(usedVRAMGiB: 81, totalVRAMGiB: 80)
        _ = ComposeBlockBuilderReducer.reduce(&state, .colabSyncSucceeded(badStatus, generation: sync))
        #expect(state.distillationError == .invalidDiLoCoStatus("used VRAM exceeds total"))
        let action = ComposeBlockBuilderAction.requestPromoteToSimple(presetID: "saved", displayName: "Saved")
        #expect(ComposeBlockBuilderReducer.reduce(&state, action).count == 1)
        #expect(ComposeBlockBuilderReducer.reduce(&state, .requestExportRawYAML).count == 1)
        #expect(state.compiledYAML == yaml)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(yaml + "# draft"))
        let revision = state.mutationGeneration
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateStudentModel(""))
        #expect(state.isEditingYAML && state.mutationGeneration == revision)
        #expect(state.yamlDraft == yaml + "# draft")
    }

    @Test func importedAcceleratorResetsTheMemoryLimit() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let status = DiLoCoRemoteStatus(usedVRAMGiB: 60, totalVRAMGiB: 80)
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateRemoteStatus(status))
        var config = state.distillation
        config.colab.accelerator = .l4
        let yaml = try state.graph.compileComposeV3YAML(name: "local", distillation: config)
        let doc = try ComposeFile.importBlocks(yaml)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(yaml))
        let revision = state.mutationGeneration
        _ = ComposeBlockBuilderReducer.reduce(&state, .acceptYAML(doc, generation: revision))
        #expect(state.distillation.colab.accelerator == .l4)
        #expect(state.distillation.colab.remoteStatus.usedVRAMGiB == 24)
        #expect(state.distillation.colab.remoteStatus.totalVRAMGiB == 24)
        try state.distillation.validate()
    }

    @Test func confirmedPresetDoesNotRenameTheEditor() throws {
        var state = ComposeBlockBuilderState(mode: .advanced)
        let original = state.compiledYAML
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(original))
        #expect(state.yamlDraft == nil && !state.isEditingYAML)
        let action = ComposeBlockBuilderAction.requestPromoteToSimple(presetID: "other", displayName: "Other")
        let effects = ComposeBlockBuilderReducer.reduce(&state, action)
        guard case .persistPromotedPreset(let payload, let revision) = try #require(effects.first) else {
            Issue.record("Expected promotion")
            return
        }
        _ = ComposeBlockBuilderReducer.reduce(&state, .promotionSucceeded(payload, generation: revision))
        #expect(state.promotedPreset == payload)
        #expect(payload.composeYAML != original && state.compiledYAML == original)
    }
}

extension ComposeBlockImportTests {
    @Test("Keep a model reply policy through layout edits, block import and removal")
    func directReplyThinking() throws {
        var state = ComposeBlockBuilderState(mode: .pro, selectedTab: .composeBuilder)
        let initial = state.compiledYAML
        let revision = state.mutationGeneration
        #expect(!initial.contains("enable_thinking"))
        _ = ComposeBlockBuilderReducer.reduce(&state, .setNodeThinking(id: "rag_lookup", enabled: true))
        #expect(state.mutationGeneration == revision)
        _ = ComposeBlockBuilderReducer.reduce(&state, .setNodeThinking(id: "primary_llm", enabled: false))
        #expect(state.mutationGeneration == revision &+ 1)
        _ = ComposeBlockBuilderReducer.reduce(&state, .setNodeThinking(id: "final_out", enabled: true))
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateNodePosition(id: "primary_llm", x: 25, y: 30))
        let yaml = state.compiledYAML
        #expect(yaml.contains("enable_thinking: false") && yaml.contains("enable_thinking: true"))
        let document = try ComposeFile.importBlocks(yaml)
        #expect(document.graph.nodes.map(\.enableThinking) == [nil, false, nil, true])
        let parsed = try ComposeFile.parse(yaml, file: "blocks")
        #expect(ComposeFile.editableGraph(parsed))
        _ = ComposeBlockBuilderReducer.reduce(&state, .setNodeThinking(id: "primary_llm", enabled: nil))
        _ = ComposeBlockBuilderReducer.reduce(&state, .setNodeThinking(id: "final_out", enabled: nil))
        #expect(state.compiledYAML == initial)
    }

    @Test("A graph edit cannot silently override an open YAML draft")
    func policyAgainstDraft() throws {
        var state = ComposeBlockBuilderState(mode: .pro, selectedTab: .composeBuilder)
        let source = state.compiledYAML
        let document = try ComposeFile.importBlocks(source)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(source))
        let generation = state.mutationGeneration
        _ = ComposeBlockBuilderReducer.reduce(&state, .setNodeThinking(id: "final_out", enabled: true))
        _ = ComposeBlockBuilderReducer.reduce(&state, .acceptYAML(document, generation: generation))
        #expect(state.isEditingYAML && state.yamlDraft == source)
        #expect(state.graph.nodes.allSatisfy { $0.enableThinking == nil })
        var unsupported = state.graph
        unsupported.nodes[0].enableThinking = true
        #expect(throws: ComposeBlockCompileError.self) {
            try unsupported.compileComposeV3YAML(name: "demo")
        }
    }
}
