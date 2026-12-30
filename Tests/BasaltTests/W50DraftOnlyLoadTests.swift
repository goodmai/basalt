import Testing
import BasaltCore
@testable import BasaltInference

@Suite("DFlash2 draft-only checkpoints as primary models")
struct W50DraftOnlyLoadTests {
    @Test
    func draftExplainsHowToSpecifyTarget() throws {
        let config: [String: Any] = ["model_type": "qwen3", "architectures": ["DFlash2DraftModel"]]
        do {
            try ModelCapabilities.refuseStandaloneDFlash2Draft(config, path: "draft")
            Issue.record("Accepted a DFlash2 sidecar as the primary model")
        } catch BasaltError.modelConfigurationInvalid(let path, let reason) {
            #expect(path == "draft")
            #expect(reason.contains("DFlash2DraftModel"))
            #expect(reason.contains("--model"))
            #expect(reason.contains("--mtp --mtp-model"))
        }
    }

    @Test(arguments: [
        [String](), ["Qwen3ForCausalLM"], ["Qwen3ForCausalLM", "DFlash2DraftModel"],
    ])
    func targetMayAlsoDeclareDraftSupport(architectures: [String]) throws {
        let config: [String: Any] = ["model_type": "qwen3", "architectures": architectures, "dflash_config": [:] as [String: Int]]
        try ModelCapabilities.refuseStandaloneDFlash2Draft(config, path: "target")
    }

    @Test
    func undeclaredArchitecturePassesThrough() throws {
        try ModelCapabilities.refuseStandaloneDFlash2Draft(nil, path: "target")
        try ModelCapabilities.refuseStandaloneDFlash2Draft(["model_type": "qwen3"], path: "target")
    }
}
