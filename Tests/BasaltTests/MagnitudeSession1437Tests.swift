import BasaltCore
import BasaltHarness
import Darwin
import Foundation
import Synchronization
import Testing

@Suite("Magnitude 1437 Session, Shadow Checkpoints, Memory, and Detachable Shell")
struct MagnitudeSession1437Tests {
    private func makeTempDirectory() throws -> URL {
        let base = FileManager.default.temporaryDirectory
            .appending(component: "basalt-mag-1437-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        return base
    }

    @Test("SessionScratchpadResolver expands $M and ${M} URIs, normalizes dot segments, and extracts #section headings")
    func scratchpadExpansionAndSectionRead() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let scratchRoot = root.appending(component: "scratch", directoryHint: .isDirectory)
        let workspaceRoot = root.appending(component: "workspace", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: workspaceRoot, withIntermediateDirectories: true)

        let resolver = try SessionScratchpadResolver(scratchpadRoot: scratchRoot, workspaceRoot: workspaceRoot)
        let markdown = """
        # Overview
        Intro line.

        ## Errors
        First error line.
        ```markdown
        ## Not a real heading
        ```
        Second error line.

        ## Next Section
        After errors.
        """
        try resolver.writeText(markdown, to: "$M/logs/../trace.md")

        let resolved = try resolver.resolve("${M}/trace.md#errors")
        #expect(resolved.scope == .scratchpad)
        #expect(resolved.relativePath == "trace.md")
        #expect(resolved.section == "errors")

        let sectionText = try resolver.readText(at: "$M/trace.md#errors")
        #expect(sectionText.contains("First error line."))
        #expect(sectionText.contains("Second error line."))
        #expect(!sectionText.contains("After errors."))
        #expect(!sectionText.contains("Intro line."))

        let rootOnly = try resolver.resolve("$M")
        #expect(rootOnly.isRootDirectory)
    }

    @Test("SessionScratchpadResolver rejects traversal escapes, unanchored macros, and symlinks via O_NOFOLLOW")
    func scratchpadRejectsTraversalAndSymlinks() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let scratchRoot = root.appending(component: "scratch", directoryHint: .isDirectory)
        let workspaceRoot = root.appending(component: "workspace", directoryHint: .isDirectory)
        let outsideFile = root.appending(component: "secret.txt")
        try FileManager.default.createDirectory(at: scratchRoot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: workspaceRoot, withIntermediateDirectories: true)
        try Data("top-secret".utf8).write(to: outsideFile)

        let resolver = try SessionScratchpadResolver(scratchpadRoot: scratchRoot, workspaceRoot: workspaceRoot)

        #expect(throws: SessionFileError.self) {
            _ = try resolver.resolve("$M/../secret.txt")
        }
        #expect(throws: SessionFileError.self) {
            _ = try resolver.resolve("${M}/a/../../secret.txt")
        }
        #expect(throws: SessionFileError.self) {
            _ = try resolver.resolve("sub/$M/file.txt")
        }
        #expect(throws: SessionFileError.self) {
            _ = try resolver.resolve("/etc/passwd")
        }

        let symlinkInScratch = resolver.scratchpadRoot.appending(component: "escape.txt")
        try FileManager.default.createSymbolicLink(at: symlinkInScratch, withDestinationURL: outsideFile)

        #expect(throws: SessionFileError.self) {
            _ = try resolver.readText(at: "$M/escape.txt")
        }
    }

    @Test("MarkdownFileRefScanner ignores fenced and inline code spans and rejects .. or absolute escapes")
    func markdownFileRefScannerBehavior() {
        let markdown = """
        See [trace log]($M/logs/run.md#errors) and [source](Sources/App.swift#init).
        Ignore inline `[fake]($M/ignored.md)` and ``[also fake](foo/../bar.md)``.
        Ignore [web](https://example.com) and [anchor](#local).
        Bad [escape](../../etc/passwd) and [abs](/var/log/system.log).

        ```swift
        let note = "[fenced]($M/fenced.md)"
        ```

        ~~~markdown
        [tilde fenced](Sources/Ignored.swift)
        ~~~

        Final [normalized]($M/sub/../keep.md#summary).
        """

        let result = MarkdownFileRefScanner.scan(markdown)
        #expect(result.references.count == 3)
        #expect(result.references[0].path == "$M/logs/run.md")
        #expect(result.references[0].section == "errors")
        #expect(result.references[0].isScratchpadURI)
        #expect(result.references[1].path == "Sources/App.swift")
        #expect(result.references[1].section == "init")
        #expect(!result.references[1].isScratchpadURI)
        #expect(result.references[2].path == "$M/sub/../keep.md")
        #expect(result.references[2].section == "summary")

        #expect(result.rejected.count == 2)
        #expect(result.rejected[0].reason == "parent_escape")
        #expect(result.rejected[1].reason == "absolute_path")
    }
}

extension MagnitudeSession1437Tests {
    @Test("ShadowCheckpointStore rejects protected .git/.jj paths and symlinks via O_NOFOLLOW")
    func shadowCheckpointProtectedVCSAndSymlinkRejection() async throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let workspace = root.appending(component: "repo", directoryHint: .isDirectory)
        let checkpoints = root.appending(component: "checkpoints", directoryHint: .isDirectory)
        let gitDir = workspace.appending(component: ".git", directoryHint: .isDirectory)
        let outside = root.appending(component: "outside.txt")
        try FileManager.default.createDirectory(at: gitDir, withIntermediateDirectories: true)
        try Data("secret".utf8).write(to: outside)
        try FileManager.default.createSymbolicLink(
            at: workspace.appending(component: "link.swift"),
            withDestinationURL: outside
        )

        let store = try ShadowCheckpointStore(
            sessionID: "session-sec",
            workspaceRoot: workspace,
            checkpointsRoot: checkpoints
        )

        let blockedPathError: ShadowCheckpointError?
        do {
            _ = try await store.snapshotPreTurn(turnID: "bad", relativePaths: [".git/HEAD"])
            blockedPathError = nil
        } catch let err {
            blockedPathError = err
        }
        #expect(blockedPathError == .protectedVCSPath(".git/HEAD"))

        await #expect(throws: ShadowCheckpointError.self) {
            _ = try await store.snapshotPreTurn(turnID: "sym", relativePaths: ["link.swift"])
        }
    }

    @Test("ShadowCheckpointStore captures per-turn snapshots in isolated root and rolls back selectively by time marker and glob")
    func shadowCheckpointTurnRollbackAndGlob() async throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let workspace = root.appending(component: "repo", directoryHint: .isDirectory)
        let checkpoints = root.appending(component: "checkpoints", directoryHint: .isDirectory)
        let sourcesDir = workspace.appending(component: "Sources", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: sourcesDir, withIntermediateDirectories: true)

        let swiftFile = sourcesDir.appending(component: "Core.swift")
        let newSwiftFile = sourcesDir.appending(component: "Added.swift")
        let docFile = workspace.appending(component: "Notes.md")
        try Data("v0".utf8).write(to: swiftFile)
        try Data("doc-v0".utf8).write(to: docFile)

        let store = try ShadowCheckpointStore(
            sessionID: "session-1",
            workspaceRoot: workspace,
            checkpointsRoot: checkpoints
        )

        _ = try await store.snapshotPreTurn(
            turnID: "turn-1",
            relativePaths: ["Sources/Core.swift", "Sources/Added.swift"],
            timestamp: Date(timeIntervalSince1970: 1_000),
            markerHMS: "10:00:00"
        )
        try Data("v1".utf8).write(to: swiftFile)
        try Data("added-v1".utf8).write(to: newSwiftFile)

        _ = try await store.snapshotPreTurn(
            turnID: "turn-2",
            relativePaths: ["Sources/Core.swift", "Notes.md"],
            timestamp: Date(timeIntervalSince1970: 2_000),
            markerHMS: "10:05:00"
        )
        try Data("v2".utf8).write(to: swiftFile)
        try Data("doc-v1".utf8).write(to: docFile)

        let swiftReport = try await store.rollback(since: .hmsMarker("10:00:00"), glob: "**/*.swift")
        #expect(swiftReport.restoredPaths == ["Sources/Core.swift"])
        #expect(swiftReport.deletedPaths == ["Sources/Added.swift"])
        #expect(try String(contentsOf: swiftFile, encoding: .utf8) == "v0")
        #expect(!FileManager.default.fileExists(atPath: newSwiftFile.path))
        #expect(try String(contentsOf: docFile, encoding: .utf8) == "doc-v1")

        let docReport = try await store.rollback(since: .turnIndex(0), glob: "*.md")
        #expect(docReport.restoredPaths == ["Notes.md"])
        #expect(try String(contentsOf: docFile, encoding: .utf8) == "doc-v0")
        #expect(try await store.loadManifest().turns.isEmpty)
    }

    @Test("ShadowGlobMatcher supports recursive **, single *, and ? wildcards")
    func shadowGlobMatcherPatterns() {
        #expect(ShadowGlobMatcher.matches(pattern: "**/*.swift", path: "Main.swift"))
        #expect(ShadowGlobMatcher.matches(pattern: "**/*.swift", path: "Sources/A/B.swift"))
        #expect(!ShadowGlobMatcher.matches(pattern: "**/*.swift", path: "Sources/A/B.md"))
        #expect(ShadowGlobMatcher.matches(pattern: "Sources/*/File?.swift", path: "Sources/Core/File1.swift"))
        #expect(!ShadowGlobMatcher.matches(pattern: "Sources/*/File?.swift", path: "Sources/Core/File10.swift"))
    }

    @Test("ProjectMemoryStore applies structured diffs, emits miss warnings, enforces <= 150 line budget, and caps transcripts")
    func projectMemoryDiffAndLineBudget() async throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let store = try ProjectMemoryStore(rootDirectory: root, maxLines: 150)
        #expect(try await store.load() == "")

        let initialDiff = ProjectMemoryDiff(
            additions: [
                ProjectMemoryAddition(section: .codebase, bullet: "BasaltCore owns Session helpers"),
                ProjectMemoryAddition(section: .workflow, bullet: "Run swift test --parallel before PR"),
            ]
        )
        let first = try await store.apply(initialDiff)
        #expect(first.addedCount == 2)
        #expect(first.lineCount <= 150)

        let updateDiff = ProjectMemoryDiff(
            additions: [
                ProjectMemoryAddition(section: .codebase, bullet: "BasaltCore owns Session helpers"),
            ],
            updates: [
                ProjectMemoryUpdate(
                    oldBullet: "Run swift test --parallel before PR",
                    newBullet: "Run swift test --parallel -Xswiftc -warnings-as-errors"
                ),
                ProjectMemoryUpdate(oldBullet: "nonexistent bullet", newBullet: "replacement"),
            ],
            deletions: ["missing deletion"]
        )
        let second = try await store.apply(updateDiff)
        #expect(second.updatedCount == 1)
        #expect(second.addedCount == 0)
        #expect(second.warnings.count == 3)
        #expect(second.markdown.contains("warnings-as-errors"))

        let manyAdditions = (1 ... 200).map {
            ProjectMemoryAddition(section: $0.isMultiple(of: 2) ? .codebase : .workflow, bullet: "Fact \($0)")
        }
        let capped = try await store.apply(ProjectMemoryDiff(additions: manyAdditions))
        #expect(capped.lineCount <= 150)
        #expect(capped.trimmedCount > 0)
        #expect(!capped.markdown.contains("- Fact 1\n"))
        #expect(capped.markdown.contains("- Fact 200"))

        let turns = (1 ... 10).map {
            ProjectMemoryTranscriptTurn(role: "user", content: String(repeating: "x", count: 800), toolSummary: "turn-\($0)")
        }
        let transcript = ProjectMemoryLedger.buildExtractionTranscript(turns: turns, maxChars: 2000)
        #expect(transcript.count <= 2000)
        #expect(transcript.contains("turn-10"))
    }
}

extension MagnitudeSession1437Tests {
    @Test("DetachableShellRunner caps foreground output, scrubs environment, and detaches/terminates background processes")
    func detachableShellRunnerLifecycle() async throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let runner = try DetachableShellRunner(logRoot: root)
        let capOutcome = try await runner.run(ShellLaunchRequest(
            command: .shell("printf '0123456789abcdef'; echo err >&2"),
            environmentOverrides: ["BASALT_TEST_TAG": "mag1437"],
            detachAfter: .seconds(5),
            maxOutputBytes: 8
        ))
        guard case .completed(let completed) = capOutcome else {
            Issue.record("Expected foreground completion")
            return
        }
        #expect(completed.exitCode == 0)
        #expect(completed.stdout == "01234567")
        #expect(completed.stdoutTruncated)
        #expect(completed.stderr.contains("err"))
        #expect(!completed.stderrTruncated)

        let envOutcome = try await runner.run(ShellLaunchRequest(
            command: .shell("printf '%s' \"$BASALT_TEST_TAG\""),
            environmentOverrides: ["BASALT_TEST_TAG": "ok-env"],
            detachAfter: .seconds(5)
        ))
        guard case .completed(let envResult) = envOutcome else {
            Issue.record("Expected env check completion")
            return
        }
        #expect(envResult.stdout == "ok-env")

        let detachedOutcome = try await runner.run(ShellLaunchRequest(
            command: .shell("sleep 30"),
            detachAfter: .milliseconds(40),
            maxOutputBytes: 4096
        ))
        guard case .detached(let detached) = detachedOutcome else {
            Issue.record("Expected background detachment")
            return
        }
        #expect(detached.pid > 0)
        let activeList = await runner.listDetached()
        #expect(activeList.count == 1)
        #expect(activeList[0].id == detached.id)
        #expect(activeList[0].isRunning)

        let detachedOutput = try await runner.readDetachedOutput(id: detached.id)
        #expect(detachedOutput.isRunning)

        let terminated = await runner.terminateDetached(id: detached.id)
        #expect(terminated)
        #expect(await runner.listDetached().isEmpty)
        #expect(Darwin.kill(detached.pid, 0) != 0)
    }

    @Test("IdempotentToolOutcomeLedger replays cached outcomes by toolCallId while firing afterExecute hooks and persists to disk")
    func idempotentToolOutcomeLedgerReplayAndPersistence() async throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let executions = Mutex(0)
        let hookCalls = Mutex(0)

        let ledger = try IdempotentToolOutcomeLedger(maxEntries: 2, persistenceRoot: root)
        let first = try await ledger.executeOnce(
            toolCallId: "call-1",
            toolName: "read_file",
            operation: {
                executions.withLock { $0 += 1 }
                return ("contents-1", false)
            },
            afterExecute: { _ in
                hookCalls.withLock { $0 += 1 }
            }
        )
        #expect(!first.wasReplayed)
        #expect(first.outcome.output == "contents-1")

        let second = try await ledger.executeOnce(
            toolCallId: "call-1",
            toolName: "read_file",
            operation: {
                executions.withLock { $0 += 1 }
                return ("should-not-run", false)
            },
            afterExecute: { resolution in
                #expect(resolution.wasReplayed)
                hookCalls.withLock { $0 += 1 }
            }
        )
        #expect(second.wasReplayed)
        #expect(second.outcome.output == "contents-1")
        #expect(executions.withLock { $0 } == 1)
        #expect(hookCalls.withLock { $0 } == 2)

        let reloaded = try IdempotentToolOutcomeLedger(maxEntries: 2, persistenceRoot: root)
        try await reloaded.loadFromDisk()
        let third = try await reloaded.executeOnce(
            toolCallId: "call-1",
            toolName: "read_file",
            operation: {
                executions.withLock { $0 += 1 }
                return ("should-not-run-after-reload", false)
            }
        )
        #expect(third.wasReplayed)
        #expect(third.outcome.output == "contents-1")
        #expect(executions.withLock { $0 } == 1)

        _ = try await reloaded.executeOnce(toolCallId: "call-2", toolName: "t", operation: { ("2", false) })
        _ = try await reloaded.executeOnce(toolCallId: "call-3", toolName: "t", operation: { ("3", false) })
        #expect(await reloaded.count() == 2)
        #expect(await reloaded.lookup("call-1") == nil)
        #expect(await reloaded.lookup("call-3")?.output == "3")
    }
}

extension MagnitudeSession1437Tests {
    @Test("ShadowGlobMatcher handles empty segments without crashing and DetachableShellRunner owns PGID")
    func globEmptySegmentsAndPosixSpawnGroup() async throws {
        #expect(!ShadowGlobMatcher.matches(pattern: "", path: "a.swift"))
        #expect(!ShadowGlobMatcher.matches(pattern: "src/", path: "src/a.swift"))
        #expect(!ShadowGlobMatcher.matches(pattern: "src//a.swift", path: "src/a.swift"))

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("pgid-r2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let runner = try DetachableShellRunner(logRoot: root)
        let outcome = try await runner.run(ShellLaunchRequest(
            command: .shell("sleep 10"),
            detachAfter: .milliseconds(50)
        ))
        guard case .detached(let info) = outcome else {
            Issue.record("expected detached outcome")
            return
        }
        #expect(info.pgid == info.pid)
        #expect(await runner.terminateDetached(id: info.id))
    }

    @Test("Round 3 regression: DetachableShellRunner reaps rapid-exit processes without ECHILD -1 races")
    func rapidProcessExitStatusDeterminism() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("rapid-exit-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let runner = try DetachableShellRunner(logRoot: root)
        for idx in 0 ..< 10 {
            let outcome = try await runner.run(ShellLaunchRequest(
                command: .shell(idx.isMultiple(of: 2) ? "exit 7" : "true"),
                detachAfter: .seconds(5)
            ))
            guard case .completed(let res) = outcome else {
                Issue.record("expected completed outcome for rapid exit \(idx)")
                return
            }
            #expect(res.exitCode == (idx.isMultiple(of: 2) ? 7 : 0))
        }
    }
}
