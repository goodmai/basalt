import Foundation
import Testing
@testable import BasaltCore

private actor AsyncGate {
    private var enteredContinuation: CheckedContinuation<Void, Never>?
    private var releaseContinuation: CheckedContinuation<Void, Never>?
    private var didEnter = false
    private var isReleased = false

    func waitInside() async {
        didEnter = true
        enteredContinuation?.resume()
        enteredContinuation = nil
        guard !isReleased else { return }
        await withCheckedContinuation { continuation in
            releaseContinuation = continuation
        }
    }

    func waitUntilEntered() async {
        guard !didEnter else { return }
        await withCheckedContinuation { continuation in
            enteredContinuation = continuation
        }
    }

    func release() {
        isReleased = true
        releaseContinuation?.resume()
        releaseContinuation = nil
    }
}

private actor CounterBox {
    var value = 0

    func increment() -> Int {
        value += 1
        return value
    }
}

@Suite("Magnitude #13-#16 context compaction, turn observer, prefix-stable window, and tree/JSON pruning")
struct MagnitudeContext1436Tests {
    private static func makeConversation(pairs: Int, includeSystem: Bool = true) -> [ChatMessageInput] {
        var messages: [ChatMessageInput] = []
        if includeSystem {
            messages.append(ChatMessageInput(role: .system, text: "System prompt invariant anchor."))
        }
        messages.append(ChatMessageInput(role: .user, text: "Initial session goal anchor message[0]."))
        for idx in 0..<pairs {
            messages.append(ChatMessageInput(role: .assistant, text: "Assistant turn \(idx): " + String(repeating: "a", count: 160)))
            messages.append(ChatMessageInput(role: .user, text: "User turn \(idx): " + String(repeating: "u", count: 160)))
        }
        return messages
    }

    @Test("AgenticCompactionCoordinator skips compaction below 90% soft cap")
    func skipsCompactionBelowSoftCap() async throws {
        let coordinator = AgenticCompactionCoordinator(config: CompactionConfig(contextLimitTokens: TokenCount(10_000)))
        let messages = Self.makeConversation(pairs: 3)
        let invocations = CounterBox()
        let outcome = try await coordinator.compactIfNeeded(messages: messages, modelId: "qwen3-4b") { _ in
            _ = await invocations.increment()
            return CompactionSummaryPayload(summary: "unused")
        }
        #expect(outcome == nil)
        #expect(await invocations.value == 0)
    }

    @Test("AgenticCompactionCoordinator preserves system + message[0] KV prefix hash byte-for-byte across compaction turn")
    func preservesSystemAndFirstMessagePrefixAcrossCompaction() async throws {
        let messages = Self.makeConversation(pairs: 12, includeSystem: true)
        let coordinator = AgenticCompactionCoordinator(config: CompactionConfig(contextLimitTokens: TokenCount(600)))
        let target = CompactionCacheTarget(modelId: "qwen3-4b", adapterSHA: "adapter-1")
        let expectedPrefixHash = CompactionCore.prefixHash(messages, prefixCount: 2, target: target)
        let capturedTurnHash = CounterBox()
        let outcome = try await coordinator.compactIfNeeded(
            messages: messages,
            modelId: target.modelId,
            adapterSHA: target.adapterSHA
        ) { request in
            let turnHash = CompactionCore.prefixHash(request.messages, prefixCount: request.preservedPrefixCount, target: target)
            if turnHash == expectedPrefixHash {
                _ = await capturedTurnHash.increment()
            }
            #expect(request.compactTool.name == "compact")
            #expect(Array(request.messages.prefix(messages.count)) == messages)
            return CompactionSummaryPayload(
                summary: "Implemented compaction core",
                reflection: "Tests pending",
                files: ["Sources/BasaltCore/Context/AgenticCompactionCore.swift"]
            )
        }
        let result = try #require(outcome)
        #expect(await capturedTurnHash.value == 1)
        #expect(result.preservedPrefixInvariant)
        #expect(result.prefixHashBefore == expectedPrefixHash)
        #expect(result.prefixHashAfter == expectedPrefixHash)
        #expect(result.messages.prefix(2).elementsEqual(messages.prefix(2)))
        #expect(result.messages[2].text.contains("<compaction_summary>"))
        #expect(!result.usedFallbackTail)
        #expect(result.tokensAfter < result.tokensBefore)
    }

    @Test("AgenticCompactionCoordinator preserves message[0] when no system message exists")
    func preservesFirstMessageWithoutSystemPrompt() async throws {
        let messages = Self.makeConversation(pairs: 10, includeSystem: false)
        let coordinator = AgenticCompactionCoordinator(config: CompactionConfig(contextLimitTokens: TokenCount(500)))
        let target = CompactionCacheTarget(modelId: "gemma4")
        let beforeHash = CompactionCore.prefixHash(messages, prefixCount: 1, target: target)
        let result = try #require(try await coordinator.compactIfNeeded(messages: messages, modelId: "gemma4") { _ in
            CompactionSummaryPayload(summary: "Compacted user-first session")
        })
        #expect(result.preservedPrefixInvariant)
        #expect(result.prefixHashAfter == beforeHash)
        #expect(result.messages.first == messages.first)
    }

    @Test("AgenticCompactionCoordinator retries up to 3 attempts and falls back to 25% raw tail")
    func retriesAndFallsBackToRawTail() async throws {
        let messages = Self.makeConversation(pairs: 12)
        let config = CompactionConfig(contextLimitTokens: TokenCount(600), maxCompactionAttempts: 3)
        let coordinator = AgenticCompactionCoordinator(config: config)
        let attempts = CounterBox()
        let retrySuccess = try #require(try await coordinator.compactIfNeeded(messages: messages, modelId: "m1") { _ in
            let attempt = await attempts.increment()
            if attempt < 3 {
                return CompactionSummaryPayload(summary: "   ")
            }
            return CompactionSummaryPayload(summary: "Recovered on attempt 3")
        })
        #expect(retrySuccess.attempts == 3)
        #expect(!retrySuccess.usedFallbackTail)

        let failAttempts = CounterBox()
        let fallback = try #require(try await coordinator.compactIfNeeded(messages: messages, modelId: "m1") { _ in
            _ = await failAttempts.increment()
            throw BasaltError.invalidRequestStructure(details: "transient failure")
        })
        #expect(await failAttempts.value == 3)
        #expect(fallback.attempts == 3)
        #expect(fallback.usedFallbackTail)
        #expect(fallback.preservedPrefixInvariant)
        #expect(fallback.messages.prefix(2).elementsEqual(messages.prefix(2)))
    }

    @Test("AgenticCompactionCoordinator defers swap until active turn finishes and guards reset epoch")
    func defersSwapWhileTurnActiveAndGuardsEpoch() async throws {
        let messages = Self.makeConversation(pairs: 12)
        let coordinator = AgenticCompactionCoordinator(config: CompactionConfig(contextLimitTokens: TokenCount(600)))
        let gate = AsyncGate()
        let task = Task {
            try await coordinator.compactIfNeeded(messages: messages, modelId: "m1") { _ in
                await gate.waitInside()
                return CompactionSummaryPayload(summary: "Deferred summary")
            }
        }
        await gate.waitUntilEntered()
        await coordinator.turnStarted()
        await gate.release()
        let immediate = try await task.value
        #expect(immediate == nil)
        let flushed = await coordinator.turnFinished()
        #expect(flushed != nil)
        #expect(flushed?.preservedPrefixInvariant == true)

        let staleGate = AsyncGate()
        let staleTask = Task {
            try await coordinator.compactIfNeeded(messages: messages, modelId: "m1") { _ in
                await staleGate.waitInside()
                return CompactionSummaryPayload(summary: "Stale summary")
            }
        }
        await staleGate.waitUntilEntered()
        await coordinator.reset()
        await staleGate.release()
        let staleResult = try await staleTask.value
        #expect(staleResult == nil)
    }
}

extension MagnitudeContext1436Tests {
    @Test("TurnObserverAnalyzer deterministically detects stuck loops, tool churn, difficulty spikes, and frustration")
    func detectsDeterministicChurnSignals() {
        let nominal = TurnObserverAnalyzer.analyze([
            TurnOutcomeRecord(turnIndex: 1, toolCalls: [TurnToolInvocation(name: "read", argumentsDigest: "a", succeeded: true)], tokensGenerated: TokenCount(200)),
            TurnOutcomeRecord(turnIndex: 2, toolCalls: [TurnToolInvocation(name: "edit", argumentsDigest: "b", succeeded: true)], tokensGenerated: TokenCount(240))
        ])
        #expect(nominal.severity == .nominal)
        #expect(!nominal.requiresAdvisor)

        let stuck = TurnObserverAnalyzer.analyze([
            TurnOutcomeRecord(turnIndex: 1, toolCalls: [TurnToolInvocation(name: "edit", argumentsDigest: "same", succeeded: false, targetPath: "a.swift")]),
            TurnOutcomeRecord(turnIndex: 2, toolCalls: [TurnToolInvocation(name: "edit", argumentsDigest: "same", succeeded: false, targetPath: "a.swift")]),
            TurnOutcomeRecord(turnIndex: 3, toolCalls: [TurnToolInvocation(name: "edit", argumentsDigest: "same", succeeded: false, targetPath: "a.swift")])
        ])
        #expect(stuck.signals.contains(.stuckLoop))
        #expect(stuck.signals.contains(.toolChurn))
        #expect(stuck.severity == .escalate)
        #expect(stuck.requiresAdvisor)
        #expect(stuck.recommendedPrompt != nil)

        let alternating = TurnObserverAnalyzer.analyze([
            TurnOutcomeRecord(turnIndex: 1, toolCalls: [
                TurnToolInvocation(name: "read", argumentsDigest: "x", succeeded: true),
                TurnToolInvocation(name: "test", argumentsDigest: "y", succeeded: false)
            ]),
            TurnOutcomeRecord(turnIndex: 2, toolCalls: [
                TurnToolInvocation(name: "read", argumentsDigest: "x", succeeded: true),
                TurnToolInvocation(name: "test", argumentsDigest: "y", succeeded: false)
            ])
        ])
        #expect(alternating.signals.contains(.stuckLoop))

        let spike = TurnObserverAnalyzer.analyze([
            TurnOutcomeRecord(turnIndex: 1, tokensGenerated: TokenCount(400)),
            TurnOutcomeRecord(turnIndex: 2, tokensGenerated: TokenCount(500)),
            TurnOutcomeRecord(turnIndex: 3, tokensGenerated: TokenCount(3200), userFeedback: "This is still broken")
        ])
        #expect(spike.signals.contains(.difficultySpike))
        #expect(spike.signals.contains(.frustration))
        #expect(spike.severity == .escalate)
    }

    @Test("TurnObserverCoordinator atomically claims advisor on turnStarted and defers overlapping runs")
    func coordinatorClaimsAtomicallyAndDefersOverlaps() async {
        let gate = AsyncGate()
        let classifierCalls = CounterBox()
        let coordinator = TurnObserverCoordinator { history in
            let callIndex = await classifierCalls.increment()
            if callIndex == 1 {
                await gate.waitInside()
            }
            return TurnObservationAssessment(
                signals: [.toolChurn],
                severity: .escalate,
                requiresAdvisor: history.last?.hasFailures == true,
                reason: "classifier turn \(history.count)",
                recommendedPrompt: "Change strategy"
            )
        }
        let failingTurn1 = TurnOutcomeRecord(turnIndex: 1, toolCalls: [TurnToolInvocation(name: "run", argumentsDigest: "1", succeeded: false)])
        let failingTurn2 = TurnOutcomeRecord(turnIndex: 2, toolCalls: [TurnToolInvocation(name: "run", argumentsDigest: "2", succeeded: false)])
        let firstTask = Task {
            await coordinator.observeTurnOutcome(failingTurn1)
        }
        await gate.waitUntilEntered()
        let overlapped = await coordinator.observeTurnOutcome(failingTurn2)
        #expect(overlapped == nil)
        #expect(await coordinator.deferredEvaluations == 1)
        await gate.release()
        let finalAssessment = await firstTask.value
        #expect(finalAssessment?.requiresAdvisor == true)
        #expect(await classifierCalls.value == 2)

        let claimed = await coordinator.turnStarted()
        #expect(claimed?.requiresAdvisor == true)
        let secondClaim = await coordinator.turnStarted()
        #expect(secondClaim == nil)
    }
}

extension MagnitudeContext1436Tests {
    @Test("PrefixStableWindowRenderer aligns boundaries to minutes, coalesces adjacent user turns, and keeps KV prefixes invariant")
    func windowRendererPreservesMinuteAlignedPrefixes() {
        let minuteBase = Date(timeIntervalSince1970: 1_700_000_040)
        let t1 = minuteBase.addingTimeInterval(5)
        let t1SameMinute = minuteBase.addingTimeInterval(50)
        let t2NextMinute = minuteBase.addingTimeInterval(75)
        let t3NextDay = minuteBase.addingTimeInterval(86_425)

        let turn1Entries = [
            WindowMessageEntry(role: .system, text: "Static system prompt", timestamp: t1),
            WindowMessageEntry(role: .user, text: "First question", timestamp: t1),
            WindowMessageEntry(role: .assistant, text: "First answer", timestamp: t1SameMinute)
        ]
        let turn1SameMinVariant = [
            WindowMessageEntry(role: .system, text: "Static system prompt", timestamp: t1),
            WindowMessageEntry(role: .user, text: "First question", timestamp: t1SameMinute),
            WindowMessageEntry(role: .assistant, text: "First answer", timestamp: t1SameMinute)
        ]
        let rendered1 = PrefixStableWindowRenderer.render(turn1Entries)
        let rendered1Variant = PrefixStableWindowRenderer.render(turn1SameMinVariant)
        #expect(rendered1 == rendered1Variant)
        #expect(PrefixStableWindowRenderer.prefixCacheHash(turn1Entries, modelId: "m1") == PrefixStableWindowRenderer.prefixCacheHash(turn1SameMinVariant, modelId: "m1"))
        #expect(rendered1[0].text == "Static system prompt")
        #expect(rendered1[1].text.hasPrefix("--- "))
        #expect(rendered1[1].text.hasSuffix(":00 ---\nFirst question"))

        let turn2Entries = turn1Entries + [
            WindowMessageEntry(role: .user, text: "Follow-up inside same minute", timestamp: t1SameMinute),
            WindowMessageEntry(role: .user, text: "Coalesced context note", timestamp: t1SameMinute)
        ]
        let rendered2 = PrefixStableWindowRenderer.render(turn2Entries)
        #expect(PrefixStableWindowRenderer.sharedPrefixMessageCount(previous: rendered1, current: rendered2) == 3)
        #expect(rendered2.count == 4)
        #expect(rendered2[3].text == "Follow-up inside same minute\n\nCoalesced context note")

        let turn3Entries = turn2Entries + [
            WindowMessageEntry(role: .assistant, text: "Second answer", timestamp: t2NextMinute),
            WindowMessageEntry(role: .user, text: "Next minute question", timestamp: t2NextMinute),
            WindowMessageEntry(role: .assistant, text: "Third answer", timestamp: t3NextDay),
            WindowMessageEntry(role: .user, text: "Next day question", timestamp: t3NextDay)
        ]
        let rendered3 = PrefixStableWindowRenderer.render(turn3Entries)
        #expect(PrefixStableWindowRenderer.sharedPrefixMessageCount(previous: rendered2, current: rendered3) == 4)
        #expect(rendered3[5].text.hasPrefix("--- "))
        #expect(!rendered3[5].text.contains("2023-"))
        #expect(rendered3[7].text.contains("2023-11-15 "))
    }

    @Test("TreeKnapsackPruner maximizes git recency utility within strict token budget and accounts for omitted siblings")
    func treeKnapsackPrunerRespectsBudgetAndPrioritizesRecency() {
        let root = TreeKnapsackPruner.buildTree(entries: [
            ("Sources/Hot/RecentKernel.swift", 120.0),
            ("Sources/Hot/Helper.swift", 25.0),
            ("Sources/Cold/LegacyOne.swift", 0.1),
            ("Sources/Cold/LegacyTwo.swift", 0.1),
            ("Sources/Cold/LegacyThree.swift", 0.1),
            ("Docs/OldGuide.md", 0.0)
        ])
        let fullResult = TreeKnapsackPruner.prune(root: root, budget: TokenCount(500))
        #expect(fullResult.omittedCount == 0)
        #expect(fullResult.tokensUsed <= TokenCount(500))
        #expect(fullResult.includedPaths.contains("Sources/Hot/RecentKernel.swift"))

        let tightBudget = TokenCount(22)
        let tightResult = TreeKnapsackPruner.prune(root: root, budget: tightBudget)
        #expect(tightResult.tokensUsed > .zero)
        #expect(tightResult.tokensUsed <= tightBudget)
        #expect(tightResult.includedPaths.contains("Sources/Hot/RecentKernel.swift"))
        #expect(!tightResult.includedPaths.contains("Docs/OldGuide.md"))
        #expect(tightResult.omittedCount > 0)
        #expect(tightResult.rendered.contains("... ("))

        let tinyBudget = TokenCount(16)
        let tinyResult = TreeKnapsackPruner.prune(root: root, budget: tinyBudget)
        #expect(tinyResult.tokensUsed > .zero)
        #expect(tinyResult.tokensUsed <= tinyBudget)

        let zeroResult = TreeKnapsackPruner.prune(root: root, budget: .zero)
        #expect(zeroResult.rendered.isEmpty)
        #expect(zeroResult.tokensUsed == .zero)
    }

    @Test("ShapeAwareJSONTruncator preserves valid JSON and object schema keys while collapsing oversized leaves and arrays")
    func shapeAwareJSONTruncatorPreservesSchemaAndValidJSON() throws {
        let largeLog = String(repeating: "x", count: 2_000)
        let items = (0..<25).map { idx in #"{"idx":\#(idx),"payload":"\#(String(repeating: "p", count: 120))"}"# }.joined(separator: ",")
        let payload = #"{"id":"job-42","ok":true,"count":25,"log":"\#(largeLog)","items":[\#(items)]}"#
        let config = ShapeTruncationConfig(maxTokens: TokenCount(90), charsPerToken: 4, verbatimScalarLimit: 32, maxArrayPreviewItems: 2)
        let truncated = ShapeAwareJSONTruncator.truncate(payload, config: config)

        #expect(truncated.count <= config.maxChars + 32)
        let parsed = try #require(OrderedJSON.parse(Data(truncated.utf8)))
        #expect(parsed["id"] == .scalar("\"job-42\""))
        #expect(parsed["ok"] == .scalar("true"))
        #expect(parsed["count"] == .scalar("25"))
        let logText = parsed["log"]?.text ?? ""
        #expect(logText.contains("<string, 2000 chars, ~500 tokens>") || logText.contains("<str:2000c>"))
        if case .array(let truncatedItems) = parsed["items"] {
            #expect(truncatedItems.count <= 3)
            #expect(truncatedItems.last?.text.contains("more items") == true || truncatedItems.last?.text.contains("25 items") == true)
        } else {
            Issue.record("Expected items to remain a JSON array")
        }

        let manyKeys = (0..<40).map { "\"field_\($0)\":\"value_\($0)\"" }.joined(separator: ",")
        let wideJSON = "{\(manyKeys)}"
        let tightWide = ShapeAwareJSONTruncator.truncate(wideJSON, config: ShapeTruncationConfig(maxTokens: TokenCount(30), charsPerToken: 4))
        #expect(tightWide.count <= 120)
        let wideParsed = try #require(OrderedJSON.parse(Data(tightWide.utf8)))
        #expect(wideParsed["_truncatedKeys"] != nil)

        let plain = String(repeating: "z", count: 400)
        let truncatedPlain = ShapeAwareJSONTruncator.truncate(plain, config: ShapeTruncationConfig(maxTokens: TokenCount(25), charsPerToken: 4))
        #expect(truncatedPlain.count <= 100)
        #expect(truncatedPlain.contains("<string, 400 chars"))
    }
}

extension MagnitudeContext1436Tests {
    @Test("TurnObserverCoordinator disable mid-evaluation resets isEvaluating so re-enable works")
    func turnObserverDisableResetsEvaluation() async {
        let gate = AsyncGate()
        let coordinator = TurnObserverCoordinator { history in
            if history.count == 1 {
                await gate.waitInside()
            }
            return TurnObservationAssessment(
                signals: [.toolChurn],
                severity: .escalate,
                requiresAdvisor: true,
                reason: "turn \(history.count)",
                recommendedPrompt: "retry"
            )
        }
        let fail1 = TurnOutcomeRecord(turnIndex: 1, toolCalls: [TurnToolInvocation(name: "run", argumentsDigest: "1", succeeded: false)])
        let fail2 = TurnOutcomeRecord(turnIndex: 2, toolCalls: [TurnToolInvocation(name: "run", argumentsDigest: "2", succeeded: false)])
        let inflight = Task { await coordinator.observeTurnOutcome(fail1) }
        await gate.waitUntilEntered()
        await coordinator.setEnabled(false)
        await gate.release()
        _ = await inflight.value
        await coordinator.setEnabled(true)
        let afterReenable = await coordinator.observeTurnOutcome(fail2)
        #expect(afterReenable?.requiresAdvisor == true)
    }

    @Test("CompactionCore plan walks backward to prefixCount so no orphaned tool turn remains")
    func compactionPlanNoOrphanToolTurn() {
        let msgs = [
            ChatMessageInput(role: .system, text: "sys"),
            ChatMessageInput(role: .user, text: "initial prompt"),
            ChatMessageInput(role: .assistant, text: String(repeating: "call ", count: 200)),
            ChatMessageInput(role: .tool, text: String(repeating: "result ", count: 200)),
        ]
        let config = CompactionConfig(contextLimitTokens: TokenCount(100), softCapRatio: 0.5, retainedTailRatio: 0.5)
        let plan = CompactionCore.plan(messages: msgs, config: config)
        #expect(plan.preservedPrefixCount == 2)
        #expect(plan.retainedTailRange.lowerBound == 2)
    }

    @Test("Round 3 regression: ShapeAwareJSONTruncator respects tight maxChars with extreme size skew")
    func shapeAwareTightBudgetRespectsMaxChars() {
        let json = #"{"huge":"\#(String(repeating: "x", count: 120))","small":"abcdef"}"#
        let cfg = ShapeTruncationConfig(maxTokens: TokenCount(10), charsPerToken: 4)
        let truncated = ShapeAwareJSONTruncator.truncate(json, config: cfg)
        #expect(truncated.count <= cfg.maxChars)
    }
}
