import Testing
@testable import BasaltInference

private enum CursorTestFixture {
    static func multiRoundEditPrompt() -> [Int] {
        let header = [100, 101, 102, 103]
        let anchor1 = [200, 201, 202, 203]
        let anchor2 = [204, 205, 206, 207]
        let tail = [208, 209, 210, 211]
        let repeated = [300, 301, 302, 303, 304, 305, 306]
        return header + anchor1 + anchor2 + tail
            + [500] + anchor1 + [904, 905, 906]
            + [501] + anchor2 + [908, 909, 910]
            + [502] + repeated + [503] + repeated
            + [504] + header
    }

    static func wideCopyPrompt() -> (prompt: [Int], sourceSpan: [Int]) {
        let header = [10, 11, 12, 13]
        let sourceSpan = Array(1000 ..< 1042)
        let ambiguousBridge = Array(sourceSpan[12 ..< 16])
        let distractor1 = [8881, 8882, 8883, 8884, 8885, 8886, 8887, 8888, 8889, 8890, 8891, 8892, 8893, 8894, 8895]
        let secondBridge = Array(sourceSpan[28 ..< 32])
        let distractor2 = [7771, 7772, 7773, 7774, 7775, 7776, 7777]
        let prompt = header + sourceSpan
            + [700] + ambiguousBridge + distractor1
            + [701] + secondBridge + distractor2
            + [702] + header
        return (prompt, sourceSpan)
    }

    static func cursorFallbackPrompt() -> [Int] {
        let header = [1, 2, 3, 4]
        let bridge = [10, 11, 12, 13]
        return header + bridge + [14, 15, 16, 17, 98] + bridge + [91, 92, 93, 99] + header
    }
}

@Suite("VerifiedSourceSpanCursor speculative prompt span continuation (#1401)")
struct VerifiedSourceSpanCursorTests {
    @Test("Ordinary suffix lookup falls back to verified cursor across multi-round contiguous copy")
    func multiRoundCursorFallback() throws {
        let prompt = CursorTestFixture.multiRoundEditPrompt()
        var engine = VerifiedSourceSpanCursor(history: prompt, suffix: 4, continuation: 3, wideContinuation: 15)

        let rawFirst = engine.proposals()
        let firstDraft = try #require(rawFirst)
        #expect(firstDraft == [200, 201, 202])
        #expect(!engine.usedCursor)
        #expect(engine.proposedLength == 3)

        engine.observe(emitted: [200, 201, 202, 203], roundIndex: 0, firstRejected: false, finished: false)
        #expect(engine.cursor != nil)
        #expect(engine.hitRounds == [0])
        #expect(engine.cursorRounds == 0)

        let rawSecond = engine.proposals()
        let secondDraft = try #require(rawSecond)
        #expect(secondDraft == [204, 205, 206])
        #expect(engine.usedCursor)
        engine.observe(emitted: [204, 205, 206, 207], roundIndex: 1, firstRejected: false, finished: false)

        let rawThird = engine.proposals()
        let thirdDraft = try #require(rawThird)
        #expect(thirdDraft == [208, 209, 210])
        #expect(engine.usedCursor)
        engine.observe(emitted: [208, 209, 210, 211], roundIndex: 2, firstRejected: false, finished: false)

        #expect(engine.hitRounds == [0, 1, 2])
        #expect(engine.cursorRounds == 2)
        #expect(engine.cursorRoundIndices == [1, 2])
        #expect(engine.cursorKept == 8)
        #expect(engine.cursorFullAccepts == 2)
        #expect(engine.cursorFirstRejections == 0)
        #expect(engine.cursorWideRounds == 0)
    }

    @Test("Wide 16-slot mode upgrades both ordinary suffix hits and cursor continuations")
    func wideSixteenSlotContinuation() throws {
        let fixture = CursorTestFixture.wideCopyPrompt()
        var engine = VerifiedSourceSpanCursor(history: fixture.prompt, suffix: 4, continuation: 7, wideContinuation: 15)

        let rawFirstWide = engine.proposals(wide: true)
        let firstWide = try #require(rawFirstWide)
        #expect(firstWide == Array(fixture.sourceSpan[0 ..< 15]))
        #expect(!engine.usedCursor)
        #expect(engine.proposedLength == 15)

        engine.observe(emitted: Array(fixture.sourceSpan[0 ..< 16]), roundIndex: 0, firstRejected: false, finished: false)
        #expect(engine.wideRounds == [0])
        #expect(engine.cursorRounds == 0)
        #expect(engine.cursor != nil)

        let rawSecondWide = engine.proposals(wide: true)
        let secondWide = try #require(rawSecondWide)
        #expect(secondWide == Array(fixture.sourceSpan[16 ..< 31]))
        #expect(engine.usedCursor)
        #expect(engine.proposedLength == 15)

        engine.observe(emitted: Array(fixture.sourceSpan[16 ..< 32]), roundIndex: 1, firstRejected: false, finished: false)
        #expect(engine.wideRounds == [0, 1])
        #expect(engine.cursorRounds == 1)
        #expect(engine.cursorWideRounds == 1)
        #expect(engine.cursorWideRoundIndices == [1])
        #expect(engine.cursorKept == 16)
        #expect(engine.cursorFullAccepts == 1)
        #expect(engine.cursor != nil)

        let rawThirdStandard = engine.proposals(wide: false)
        let thirdStandard = try #require(rawThirdStandard)
        #expect(thirdStandard == Array(fixture.sourceSpan[32 ..< 39]))
        #expect(engine.usedCursor)

        let shortWideTail = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 1, 2, 3, 4]
        var shortWide = VerifiedSourceSpanCursor(history: shortWideTail, suffix: 4, continuation: 7, wideContinuation: 15)
        let rawStandardOnly = shortWide.proposals(wide: true)
        let standardOnly = try #require(rawStandardOnly)
        #expect(standardOnly == [10, 11, 12, 13, 14, 15, 16])
        #expect(shortWide.proposedLength == 7)
        #expect(shortWide.wideProposals(prefix: standardOnly) == nil)
    }

    @Test("Anchor mismatch, partial accept, and completion invalidate the cursor")
    func cursorInvalidationPaths() throws {
        let basePrompt = CursorTestFixture.cursorFallbackPrompt()
        var anchorMismatch = VerifiedSourceSpanCursor(history: basePrompt, suffix: 4, continuation: 3)
        _ = try #require({ anchorMismatch.proposals() }())
        anchorMismatch.observe(emitted: [10, 11, 12, 999], roundIndex: 0, firstRejected: false, finished: false)
        #expect(anchorMismatch.cursor == nil)

        var partialAccept = VerifiedSourceSpanCursor(history: basePrompt, suffix: 4, continuation: 3)
        _ = try #require({ partialAccept.proposals() }())
        partialAccept.observe(emitted: [10, 11, 12, 13], roundIndex: 0, firstRejected: false, finished: false)
        #expect(partialAccept.cursor != nil)
        let rawCursorDraft = partialAccept.proposals()
        let cursorDraft = try #require(rawCursorDraft)
        #expect(cursorDraft == [14, 15, 16])
        #expect(partialAccept.usedCursor)
        partialAccept.observe(emitted: [14, 888], roundIndex: 1, firstRejected: false, finished: false)
        #expect(partialAccept.cursor == nil)
        #expect(partialAccept.cursorRounds == 1)
        #expect(partialAccept.cursorKept == 2)
        #expect(partialAccept.cursorFullAccepts == 0)
        #expect(partialAccept.cursorFirstRejections == 0)

        var completed = VerifiedSourceSpanCursor(history: basePrompt, suffix: 4, continuation: 3)
        _ = try #require({ completed.proposals() }())
        let countBeforeFinish = completed.history.count
        completed.observe(emitted: [10, 11, 12, 13], roundIndex: 0, firstRejected: false, finished: true)
        #expect(completed.cursor == nil)
        #expect(completed.history.count == countBeforeFinish)
    }

    @Test("Configurable rejectBackoff invalidates rejected suffix keys when enabled", arguments: [true, false])
    func rejectBackoffBehavior(rejectBackoff: Bool) throws {
        let prompt = [1, 2, 3, 4, 20, 21, 22, 23, 24, 25, 26, 99, 1, 2, 3, 4]
        var engine = VerifiedSourceSpanCursor(history: prompt, suffix: 4, continuation: 6, rejectBackoff: rejectBackoff)

        let rawFirst = engine.proposals()
        let first = try #require(rawFirst)
        #expect(first == [20, 21, 22, 23, 24, 25])
        engine.observe(emitted: [777], roundIndex: 0, firstRejected: true, finished: false)
        #expect(engine.cursor == nil)
        #expect(engine.firstRejections == 1)

        engine.extend([1, 2, 3, 4])
        let retry = engine.proposals()
        if rejectBackoff {
            #expect(retry == nil)
        } else {
            #expect(retry == [20, 21, 22, 23, 24, 25])
        }
    }

    @Test("Cursor first-rejection telemetry increments deterministically and resets cursor")
    func cursorFirstRejectionTelemetry() throws {
        let prompt = CursorTestFixture.cursorFallbackPrompt()
        var engine = VerifiedSourceSpanCursor(history: prompt, suffix: 4, continuation: 3)
        _ = try #require({ engine.proposals() }())
        engine.observe(emitted: [10, 11, 12, 13], roundIndex: 0, firstRejected: false, finished: false)

        let rawCursorProposal = engine.proposals()
        let cursorProposal = try #require(rawCursorProposal)
        #expect(cursorProposal == [14, 15, 16])
        #expect(engine.usedCursor)

        engine.observe(emitted: [999], roundIndex: 1, firstRejected: true, finished: false)
        #expect(engine.cursor == nil)
        #expect(engine.cursorRounds == 1)
        #expect(engine.cursorKept == 1)
        #expect(engine.cursorFullAccepts == 0)
        #expect(engine.cursorFirstRejections == 1)
        #expect(engine.firstRejections == 1)
        #expect(engine.proposals() == nil)
    }

    @Test("Short histories, invalid parameters, and identical duplicates remain bounds-safe")
    func boundsSafetyAndValueSemantics() throws {
        var empty = VerifiedSourceSpanCursor(history: [], suffix: 4, continuation: 3)
        #expect(empty.proposals() == nil)
        #expect(empty.wideProposals(prefix: [1, 2, 3]) == nil)
        empty.extend([])
        empty.observe(emitted: [5], roundIndex: 0, firstRejected: nil, finished: false)
        #expect(empty.history == [5])
        #expect(empty.hitRounds.isEmpty)

        var short = VerifiedSourceSpanCursor(history: [1, 2, 3, 4, 5], suffix: 4, continuation: 3)
        #expect(short.proposals() == nil)

        var zeroParams = VerifiedSourceSpanCursor(history: [1, 2, 3, 4, 5, 6], suffix: 0, continuation: 0)
        #expect(zeroParams.proposals() == nil)
        #expect(zeroParams.wideProposals(prefix: []) == nil)

        let identicalPrompt = [1, 2, 3, 4, 10, 11, 12, 99, 1, 2, 3, 4, 10, 11, 12, 88, 1, 2, 3, 4]
        var identical = VerifiedSourceSpanCursor(history: identicalPrompt, suffix: 4, continuation: 3)
        let copy = identical
        #expect(identical == copy)
        let rawIdentical = identical.proposals()
        #expect(try #require(rawIdentical) == [10, 11, 12])
        #expect(identical != copy)
        #expect(copy.proposedFrom == nil)
    }
}
