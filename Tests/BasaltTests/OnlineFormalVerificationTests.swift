import Darwin
import Foundation
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltServer

private func makeTempDirectoryURL(prefix: String) throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func makeFakeExecutable(in directory: URL, name: String) throws -> URL {
    let url = directory.appendingPathComponent(name)
    try Data("#!/bin/sh\nexit 0\n".utf8).write(to: url)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    return url
}

private func decodeToolPayload(_ result: ToolResult) throws -> [String: Any] {
    let text = try #require(result.content.first?["text"])
    let object = try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]
    return try #require(object)
}

private final class CancelableExecutorBox: Sendable {
    private struct State: Sendable {
        var started = false
        var cancelled = false
        var startedCont: CheckedContinuation<Void, Never>?
        var execCont: CheckedContinuation<SandboxedSubprocessOutput, any Error>?
    }

    private let state = Mutex(State())

    func waitUntilStarted() async {
        await withCheckedContinuation { cont in
            let ready = state.withLock { s -> Bool in
                if s.started { return true }
                s.startedCont = cont
                return false
            }
            if ready { cont.resume() }
        }
    }

    func parkUntilCancelled() async throws -> SandboxedSubprocessOutput {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                let (startedCont, shouldCancel) = state.withLock { s -> (CheckedContinuation<Void, Never>?, Bool) in
                    s.started = true
                    let sc = s.startedCont
                    s.startedCont = nil
                    if s.cancelled || Task.isCancelled {
                        return (sc, true)
                    }
                    s.execCont = cont
                    return (sc, false)
                }
                startedCont?.resume()
                if shouldCancel { cont.resume(throwing: CancellationError()) }
            }
        } onCancel: {
            let cont = state.withLock { s -> CheckedContinuation<SandboxedSubprocessOutput, any Error>? in
                s.cancelled = true
                let pending = s.execCont
                s.execCont = nil
                return pending
            }
            cont?.resume(throwing: CancellationError())
        }
    }
}

@Suite("OnlineFormalVerifierCore cheat guard, Seatbelt profile, and counterexample tests")
struct OnlineFormalVerifierCoreTests {
    @Test("Cheat guard rejects cheat tokens across backends")
    func rejectsCheatTokensInCode() {
        let cases: [(FormalVerifierBackend, String, String)] = [
            (.lean4, "theorem t : True := by sorry", "sorry"),
            (.coq, "Lemma l : True. Proof. admit. Qed.", "admit"),
            (.coq, "Lemma l : True. Proof. Admitted.", "admit"),
            (.lean4, "axiom bogus : False", "axiom"),
            (.rustcClippy, "pub fn f() { unsafe { } }", "unsafe"),
            (.rustcClippy, "#[allow(unsafe_code)]\npub fn f() {}", "allow_unsafe_code"),
            (.verus, "fn f() { assume(false); }", "assume_false"),
            (.rustcClippy, "#![allow(unsafe_code)]\npub fn f() {}", "allow_unsafe_code"),
            (.rustcClippy, "pub fn f() {\n    let _c = '\"';\n    unsafe {}\n    let _d = '\"';\n}", "unsafe"),
            (.rustcClippy, "pub fn f() {\n    let _b = br#\"\\\"#;\n    unsafe {}\n    let _tail = \"\";\n}", "unsafe"),
            (.verus, "fn f() { assume(\n    false\n); }", "assume_false"),
            (.coq, "Axiom bad : False.", "axiom"),
            (.stainless, "def f() = Assume(false)", "assume_false"),
        ]
        for (backend, source, expectedRule) in cases {
            let hits = FormalProofCheatGuard.inspect(source: source, backend: backend)
            #expect(hits.contains(where: { $0.rule == expectedRule }))
        }
    }

    @Test("Cheat guard ignores cheat tokens inside comments and strings")
    func ignoresCommentsAndStrings() {
        let rust = """
        // unsafe sorry admit axiom #[allow(unsafe_code)] assume(false)
        /* outer /* unsafe sorry */ still comment */
        pub fn safe_fn() -> &'static str {
            let _a = "unsafe sorry assume(false)
            multiline string";
            r#"#[allow(unsafe_code)] unsafe"#
        }
        """
        #expect(FormalProofCheatGuard.inspect(source: rust, backend: .rustcClippy).isEmpty)

        let lean = """
        -- sorry axiom bogus
        /- nested /- sorry axiom -/ comment -/
        def ok : String := "sorry axiom"
        """
        #expect(FormalProofCheatGuard.inspect(source: lean, backend: .lean4).isEmpty)

        let coq = """
        (* nested (* admit Admitted *) comment *)
        Definition msg := "say ""admit"" safely".
        """
        #expect(FormalProofCheatGuard.inspect(source: coq, backend: .coq).isEmpty)
    }

    @Test("Cheat guard fails closed on unterminated comments or strings")
    func failsClosedOnUnterminatedLexemes() {
        let unclosedComment = "/* unclosed\npub fn ok() {}"
        let commentHits = FormalProofCheatGuard.inspect(source: unclosedComment, backend: .rustcClippy)
        #expect(commentHits.first?.rule == "unterminated_lexical_construct")

        let unclosedString = "def s := \"unterminated"
        let stringHits = FormalProofCheatGuard.inspect(source: unclosedString, backend: .lean4)
        #expect(stringHits.first?.rule == "unterminated_lexical_construct")
    }

    @Test("Seatbelt profile builder bans network and outside writes and rejects invalid paths")
    func seatbeltProfileBuilder() throws {
        let dir = try makeTempDirectoryURL(prefix: "seatbelt-unit")
        defer { try? FileManager.default.removeItem(at: dir) }
        let profile = try SeatbeltProfileBuilder.build(sandboxDirectory: dir)
        #expect(profile.contains("(deny default)"))
        #expect(!profile.contains("(allow default)"))
        #expect(profile.contains("(deny network*)"))
        #expect(!profile.contains("(subpath \"/tmp\")"))
        #expect(!profile.contains("(subpath \"/private/tmp\")"))
        #expect(profile.contains("(allow file-write* (subpath \""))
        #expect(profile.contains("(allow file-write* (literal \"/dev/null\"))"))
        #expect(throws: FormalVerificationError.self) {
            try SeatbeltProfileBuilder.build(sandboxDirectory: URL(fileURLWithPath: "relative/dir"))
        }
        #expect(throws: FormalVerificationError.self) {
            try SeatbeltProfileBuilder.build(sandboxDirectory: URL(fileURLWithPath: "/tmp/bad\npath"))
        }
    }

    @Test("Request validation blocks path traversal and unsafe extra arguments")
    func requestValidationBlocksTraversal() {
        let traversal = VerificationRequest(
            backend: .rustcClippy,
            source: "pub fn ok() {}",
            additionalFiles: ["../escape.rs": "pub fn bad() {}"]
        )
        #expect(throws: FormalVerificationError.self) { try traversal.validated() }

        let badArg = VerificationRequest(
            backend: .rustcClippy,
            source: "pub fn ok() {}",
            options: VerificationExecutionOptions(extraArguments: ["@/etc/passwd"])
        )
        #expect(throws: FormalVerificationError.self) { try badArg.validated() }

        let dangerousLinker = VerificationRequest(
            backend: .rustcClippy,
            source: "pub fn ok() {}",
            options: VerificationExecutionOptions(extraArguments: ["-C", "linker=/bin/sh"])
        )
        #expect(throws: FormalVerificationError.self) { try dangerousLinker.validated() }

        let dashEntry = VerificationRequest(
            backend: .rustcClippy,
            source: "pub fn ok() {}",
            options: VerificationExecutionOptions(entryFileName: "--emit=link")
        )
        #expect(throws: FormalVerificationError.self) { try dashEntry.validated() }
    }

    @Test("Counterexample extractor parses Kani, Verus, Lean4, Stainless, Quint, and Foundry output")
    func counterexampleExtraction() {
        let kaniOut = "src/main.rs:4:5\nVERIFICATION:- FAILED\nFailed Checks: attempt to add with overflow\nConcrete playback: x = 255"
        let kani = FormalCounterexampleExtractor.extract(backend: .kani, stdout: kaniOut, stderr: "")
        #expect(!kani.isEmpty)
        #expect(kani[0].location?.contains("main.rs:") == true)

        let leanErr = "Main.lean:2:2: error: unsolved goals\n⊢ False"
        #expect(!FormalCounterexampleExtractor.extract(backend: .lean4, stdout: "", stderr: leanErr).isEmpty)

        let stainlessOut = "Main.scala:10: Invalid\nCounter-example: x -> -1"
        #expect(!FormalCounterexampleExtractor.extract(backend: .stainless, stdout: stainlessOut, stderr: "").isEmpty)

        let quintOut = "[violation] Invariant nonNegative violated\nState 0: balance = -1"
        #expect(!FormalCounterexampleExtractor.extract(backend: .quint, stdout: quintOut, stderr: "").isEmpty)

        let foundryOut = "[FAIL. Reason: assertion failed] testOverflow()\nCounterexample: calldata=0xdeadbeef"
        #expect(!FormalCounterexampleExtractor.extract(backend: .foundry, stdout: foundryOut, stderr: "").isEmpty)

        let verusErr = "main.rs:5:9: error: postcondition not satisfied"
        #expect(!FormalCounterexampleExtractor.extract(backend: .verus, stdout: "", stderr: verusErr).isEmpty)
    }
}

@Suite("SandboxedFormalVerifierActor isolation, fail-closed, cancellation, and repair loop tests")
struct SandboxedFormalVerifierActorTests {
    @Test("Unavailable toolchain fails closed without executing")
    func unavailableToolchainFailsClosed() async throws {
        let root = try makeTempDirectoryURL(prefix: "fv-unavail")
        defer { try? FileManager.default.removeItem(at: root) }
        let verifier = SandboxedFormalVerifierActor(
            sandboxRoot: root,
            toolSearchPaths: [root.appendingPathComponent("missing-bin").path]
        )
        let result = try await verifier.verify(VerificationRequest(backend: .verus, source: "fn ok() {}"))
        guard case .unavailable(let diag) = result else {
            Issue.record("Expected .unavailable, got \(result)")
            return
        }
        #expect(!result.isVerified)
        #expect(diag.message.contains("unavailable"))
    }

    @Test("O_NOFOLLOW rejects symlinked sandbox root")
    func oNoFollowRejectsSymlinkSandboxRoot() async throws {
        let container = try makeTempDirectoryURL(prefix: "fv-symlink")
        defer { try? FileManager.default.removeItem(at: container) }
        let realTarget = container.appendingPathComponent("real", isDirectory: true)
        let linkRoot = container.appendingPathComponent("link", isDirectory: true)
        let binDir = container.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: realTarget, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: binDir, withIntermediateDirectories: true)
        let fakeSandbox = try makeFakeExecutable(in: binDir, name: "sandbox-exec")
        _ = try makeFakeExecutable(in: binDir, name: "rustc")
        try FileManager.default.createSymbolicLink(at: linkRoot, withDestinationURL: realTarget)

        let verifier = SandboxedFormalVerifierActor(
            sandboxRoot: linkRoot,
            toolSearchPaths: [binDir.path],
            sandboxExecutablePath: fakeSandbox.path,
            executor: { _ in SandboxedSubprocessOutput(exitCode: 0, stdout: "", stderr: "") }
        )
        await #expect(throws: FormalVerificationError.self) {
            try await verifier.verify(VerificationRequest(backend: .rustcClippy, source: "pub fn ok() {}"))
        }
    }

    @Test("Scrubbed environment strips secrets and pins TMPDIR to sandbox directory")
    func scrubbedEnvironmentStripsSecrets() throws {
        let dir = try makeTempDirectoryURL(prefix: "fv-env")
        defer { try? FileManager.default.removeItem(at: dir) }
        let env = SandboxedFormalVerifierActor.scrubbedEnvironment(
            base: [
                "HOME": "/Users/tester",
                "BASALT_API_KEY": "secret-key",
                "HF_TOKEN": "hf-secret",
                "PATH": "/usr/bin:/bin",
            ],
            sandboxDir: dir
        )
        #expect(env["BASALT_API_KEY"] == nil)
        #expect(env["HF_TOKEN"] == nil)
        #expect(env["TMPDIR"] == dir.path)
        #expect(env["HOME"] == "/Users/tester")
    }

    @Test("Timeout and cancellation behave deterministically and clean up sandbox run directories")
    func timeoutAndCancellation() async throws {
        let container = try makeTempDirectoryURL(prefix: "fv-cancel")
        defer { try? FileManager.default.removeItem(at: container) }
        let binDir = container.appendingPathComponent("bin", isDirectory: true)
        let rootDir = container.appendingPathComponent("runs", isDirectory: true)
        try FileManager.default.createDirectory(at: binDir, withIntermediateDirectories: true)
        let fakeSandbox = try makeFakeExecutable(in: binDir, name: "sandbox-exec")
        _ = try makeFakeExecutable(in: binDir, name: "lean")

        let timeoutVerifier = SandboxedFormalVerifierActor(
            sandboxRoot: rootDir,
            toolSearchPaths: [binDir.path],
            sandboxExecutablePath: fakeSandbox.path,
            executor: { _ in SandboxedSubprocessOutput(exitCode: nil, stdout: "", stderr: "timed out", timedOut: true) }
        )
        let timedOut = try await timeoutVerifier.verify(VerificationRequest(
            backend: .lean4,
            source: "theorem t : True := trivial",
            options: VerificationExecutionOptions(timeoutSeconds: 1.0)
        ))
        if case .timeout = timedOut { } else { Issue.record("Expected .timeout, got \(timedOut)") }

        let cancelBox = CancelableExecutorBox()
        let cancelVerifier = SandboxedFormalVerifierActor(
            sandboxRoot: rootDir,
            toolSearchPaths: [binDir.path],
            sandboxExecutablePath: fakeSandbox.path,
            executor: { _ in try await cancelBox.parkUntilCancelled() }
        )
        let task = Task {
            try await cancelVerifier.verify(VerificationRequest(backend: .lean4, source: "theorem t : True := trivial"))
        }
        await cancelBox.waitUntilStarted()
        task.cancel()
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
        let leftover = (try? FileManager.default.contentsOfDirectory(atPath: rootDir.path)) ?? []
        #expect(leftover.isEmpty)
    }

    @Test("OnlineVerificationRepairLoop repairs counterexample to verified")
    func repairLoopRecoversInRoundTwo() async throws {
        let container = try makeTempDirectoryURL(prefix: "fv-repair")
        defer { try? FileManager.default.removeItem(at: container) }
        let binDir = container.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: binDir, withIntermediateDirectories: true)
        let fakeSandbox = try makeFakeExecutable(in: binDir, name: "sandbox-exec")
        _ = try makeFakeExecutable(in: binDir, name: "kani")

        let counter = Mutex(0)
        let verifier = SandboxedFormalVerifierActor(
            sandboxRoot: container.appendingPathComponent("runs"),
            toolSearchPaths: [binDir.path],
            sandboxExecutablePath: fakeSandbox.path,
            executor: { _ in
                let call = counter.withLock { c -> Int in c += 1; return c }
                if call == 1 {
                    return SandboxedSubprocessOutput(exitCode: 1, stdout: "VERIFICATION:- FAILED\nFailed Checks: overflow", stderr: "")
                }
                return SandboxedSubprocessOutput(exitCode: 0, stdout: "VERIFICATION:- SUCCESSFUL", stderr: "")
            }
        )
        let trace = try await OnlineVerificationRepairLoop.run(
            initialRequest: VerificationRequest(backend: .kani, source: "pub fn add(a: u8) -> u8 { a + 1 }"),
            config: VerificationRepairConfig(maxRounds: 3),
            verifier: verifier,
            reviser: VerificationSourceReviser { _, _, _ in "pub fn add(a: u8) -> u8 { a.saturating_add(1) }" }
        )
        #expect(trace.verified)
        #expect(trace.verifiedAtRound == 2)
        #expect(!trace.passAt1)
        #expect(trace.totalSteps == 2)
        #expect(trace.terminatedEarly)
    }
}

@Suite("MCPFormalVerificationTools schema, dispatch, and optional live rustc sandbox tests")
struct MCPFormalVerificationToolsTests {
    @Test("Catalog descriptors and tool definitions expose all 4 formal verification tools")
    func catalogDefinitions() {
        let names = Set(MCPFormalVerificationTools.definitions.map(\.name))
        #expect(names == ["rust_verify_online", "formal_verify_lean", "formal_verify_stainless", "audit_verify_contract"])
        #expect(MCPToolCatalog.formalVerificationDescriptors.count == 4)
        #expect(MCPToolCatalog.formalVerificationToolDefinitions.count == 4)
        #expect(MCPFormalVerificationTools.isTool("rust_verify_online"))
        #expect(!MCPFormalVerificationTools.isTool("unknown_tool"))
    }

    @Test("Dispatcher validates parameters and enforces cheat guard fail-closed")
    func dispatcherValidationAndCheatGuard() async throws {
        await #expect(throws: MCPFailure.self) {
            _ = try await MCPFormalVerificationTools.handle(name: "not_a_tool", arguments: [:])
        }
        await #expect(throws: MCPFailure.self) {
            _ = try await MCPFormalVerificationTools.handle(name: "rust_verify_online", arguments: [:])
        }
        await #expect(throws: MCPFailure.self) {
            _ = try await MCPFormalVerificationTools.handle(
                name: "rust_verify_online",
                arguments: ["source": "pub fn ok() {}", "backend": "lean4"]
            )
        }

        let called = Mutex(false)
        let verifier = SandboxedFormalVerifierActor(executor: { _ in
            called.withLock { $0 = true }
            return SandboxedSubprocessOutput(exitCode: 0, stdout: "", stderr: "")
        })
        let cheatResult = try await MCPFormalVerificationTools.handle(
            name: "rust_verify_online",
            arguments: ["source": "pub fn bad() { unsafe {} }"],
            verifier: verifier
        )
        #expect(cheatResult.isError == true)
        #expect(!called.withLock { $0 })
        let payload = try decodeToolPayload(cheatResult)
        #expect(payload["verified"] as? Bool == false)
        #expect((payload["cheatViolations"] as? [[String: Any]])?.isEmpty == false)
    }

    @Test("Dispatcher runs Lean4, Stainless, and audit_verify_contract tools end-to-end")
    func dispatchesLeanStainlessAndAudit() async throws {
        let container = try makeTempDirectoryURL(prefix: "fv-mcp")
        defer { try? FileManager.default.removeItem(at: container) }
        let binDir = container.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: binDir, withIntermediateDirectories: true)
        let fakeSandbox = try makeFakeExecutable(in: binDir, name: "sandbox-exec")
        _ = try makeFakeExecutable(in: binDir, name: "lean")
        _ = try makeFakeExecutable(in: binDir, name: "stainless")

        let verifier = SandboxedFormalVerifierActor(
            sandboxRoot: container.appendingPathComponent("runs"),
            toolSearchPaths: [binDir.path],
            sandboxExecutablePath: fakeSandbox.path,
            executor: { cmd in
                if cmd.arguments.contains("Main.scala") {
                    return SandboxedSubprocessOutput(exitCode: 1, stdout: "Main.scala:3: Invalid\nCounter-example: x -> 0", stderr: "")
                }
                return SandboxedSubprocessOutput(exitCode: 0, stdout: "ok", stderr: "")
            }
        )

        let leanResult = try await MCPFormalVerificationTools.handle(
            name: "formal_verify_lean",
            arguments: ["source": "theorem id_ok (n : Nat) : n = n := rfl"],
            verifier: verifier
        )
        #expect(leanResult.isError == nil)
        let leanJSON = try decodeToolPayload(leanResult)
        #expect(leanJSON["verified"] as? Bool == true)
        #expect(leanJSON["status"] as? String == "verified")

        let leanUnsafe = try await MCPFormalVerificationTools.handle(
            name: "formal_verify_lean",
            arguments: ["allowUnsafeCode": true, "source": "unsafe def bad : Nat := 0"],
            verifier: verifier
        )
        #expect(leanUnsafe.isError == true)

        let stainlessResult = try await MCPFormalVerificationTools.handle(
            name: "formal_verify_stainless",
            arguments: ["source": "object Spec { def f(x: BigInt): BigInt = x }"],
            verifier: verifier
        )
        #expect(stainlessResult.isError == true)
        let stainlessJSON = try decodeToolPayload(stainlessResult)
        #expect(stainlessJSON["status"] as? String == "counterexample")
        #expect((stainlessJSON["counterexamples"] as? [[String: Any]])?.isEmpty == false)

        let auditResult = try await MCPFormalVerificationTools.handle(
            name: "audit_verify_contract",
            arguments: [
                "backend": "lean4",
                "contractName": "nat_refl",
                "cheatGuardOnly": true,
                "source": "theorem ok : True := trivial",
            ],
            verifier: verifier
        )
        let auditJSON = try decodeToolPayload(auditResult)
        #expect(auditJSON["verified"] as? Bool == true)
        #expect(auditJSON["contractName"] as? String == "nat_refl")
    }

    @Test("Optional live rustc Tier-0 verification runs inside Seatbelt sandbox when rustc exists")
    func optionalLiveRustcTier0() async throws {
        let liveVerifier = SandboxedFormalVerifierActor()
        guard await liveVerifier.resolveExecutable(for: .rustcClippy) != nil,
              FileManager.default.isExecutableFile(atPath: SandboxedFormalVerifierActor.sandboxExecPath) else {
            return
        }
        let ok = try await liveVerifier.verify(
            VerificationRequest(
                backend: .rustcClippy,
                tier: .tier0FastGate,
                source: "pub fn checked_inc(x: u32) -> Option<u32> { x.checked_add(1) }"
            )
        )
        #expect(ok.isVerified)

        let bad = try await liveVerifier.verify(
            VerificationRequest(
                backend: .rustcClippy,
                tier: .tier0FastGate,
                source: "pub fn broken() -> i32 { \"not_an_int\" }"
            )
        )
        if case .compileError = bad { } else { Issue.record("Expected .compileError, got \(bad)") }
    }
}
