import Foundation

extension SessionLogRecord {
    public struct Pipeline: Codable, Sendable {
        public let v: Int
        public let type: String
        public let ts: String
        public let session: String
        public let source: String
        public let endpoint: String
        public let receipt: PipelineReceipt
    }
}

extension SessionLogWriter {
    public func logPipeline(origin: RequestOrigin, sessionId: String?, receipt: PipelineReceipt) {
        guard isEnabled else { return }
        let stamped = stamp(Self.sanitized(sessionId, redacts: redacts) ?? defaultSession)
        append(SessionLogRecord.Pipeline(
            v: SessionLogRecord.schemaVersion, type: "pipeline", ts: stamped.ts, session: stamped.session,
            source: format.scrub(origin.source), endpoint: format.scrub(origin.endpoint),
            receipt: redacts ? receipt.redacted() : receipt), session: stamped.session)
    }
}

private extension PipelineReceipt {
    func redacted() -> PipelineReceipt {
        let answers = answeredBy.reduce(into: [String: PipelineStage]()) { result, entry in
            result[SecretRedactor.identifier(entry.key)] = entry.value
        }
        var copy = PipelineReceipt(
            stages: stages.map(PipelineStageReceipt.init(redacting:)), answeredBy: answers,
            escalated: escalated, system2Calls: system2Calls, ms: ms, swapMs: swapMs)
        copy.epistemic = epistemic
        copy.epistemic?.message = epistemic?.message.map(SecretRedactor.redact)
        if var speech = speak {
            speech.model = SecretRedactor.redact(speech.model)
            speech.fallbackFrom = speech.fallbackFrom.map(SecretRedactor.redact)
            speech.reason = speech.reason.map(SecretRedactor.redact)
            copy.speak = speech
        }
        return copy
    }
}

private extension PipelineStageReceipt {
    init(redacting input: Self) {
        stage = input.stage
        model = SecretRedactor.redact(input.model)
        ms = input.ms
        tokens = input.tokens
        confidence = input.confidence
        escalated = input.escalated
        question = input.question.map(SecretRedactor.identifier)
        route = input.route
        rule = input.rule.map(SecretRedactor.redact)
        cost = input.cost
        skipped = input.skipped?.map(SecretRedactor.redact)
    }
}
