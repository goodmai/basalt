import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Utility output draining and explicit launch environments (#1647)")
struct UtilityOutputTests {
    @Test func drainsBeyondPipeCapacityIncludingUnusedStderr() throws {
        let program = #"BEGIN { for (i=0;i<8192;i++) { print "0123456789abcdef"; print "0123456789abcdef" > "/dev/stderr" } }"#
        let text = try #require(UtilityOutput.read("/usr/bin/awk", [program]))
        #expect(text.utf8.count == 8192 * 17)
        #expect(text.hasPrefix("0123456789abcdef\n"))
        let oversized = #"BEGIN { for (i=0;i<65536;i++) print "0123456789abcdef" }"#
        let rejected = UtilityOutput.read("/usr/bin/awk", [oversized])
        #expect(rejected == nil)
    }

    @Test func distinguishesEmptySuccessAndExecutionFailure() {
        #expect(UtilityOutput.read("/usr/bin/true", []) == "")
        #expect(UtilityOutput.read("/usr/bin/false", []) == nil)
        #expect(UtilityOutput.read("/nonexistent-basalt-utility", []) == nil)
        #expect(UtilityOutput.read("/usr/bin/printenv", ["LC_ALL"]) == "C\n")
        #expect(UtilityOutput.read("/usr/bin/printenv", ["HOME"]) == nil)
    }

    @Test func appLaunchPreservesHelperAndOfflinePolicyOnlyFromAllowedSettings() throws {
        let executable = URL(fileURLWithPath: "/sample/BasaltMac")
        let helper = URL(fileURLWithPath: "/sample/Basalt")
        let supplied = [
            "BASALT_NO_ACQUIRE": "1", "BASALT_STRICT_AUTH": "1", "HOME": "/sample",
            "BASALT_API_KEY": "synthetic", "HF_TOKEN": "synthetic", "UNRELATED_SECRET": "synthetic",
            "GITHUB_TOKEN": "synthetic", "DYLD_INSERT_LIBRARIES": "/ignored"
        ]
        let target = AppCommand.LaunchTarget.binary(executable: executable, helper: helper)
        let binary = AppCommand.makeProcess(target: target, model: nil, compose: nil, wait: false, environment: supplied)
        let app = AppCommand.makeProcess(
            target: .appBundle(executable), model: nil, compose: nil, wait: false, environment: supplied
        )
        let expected = ["HOME": "/sample", "BASALT_NO_ACQUIRE": "1", "BASALT_STRICT_AUTH": "1"]
        #expect(app.environment == expected)
        #expect(binary.environment == expected.merging(["BASALT_HELPER": helper.path]) { _, rhs in rhs })
        let override = AppCommand.makeProcess(
            target: target, model: nil, compose: nil, wait: false, environment: ["BASALT_HELPER": "/configured"]
        )
        #expect(override.environment?["BASALT_HELPER"] == "/configured")
    }
}
