import BasaltCore
import Testing

@Suite("Quantization matrix evidence")
struct QuantMatrixEvidenceTests {
    private func row(_ status: QuantMatrixStatus, fallback: Int = 0) -> QuantMatrixRow {
        QuantMatrixRow(
            formatID: "q4_k", category: .gguf, status: status,
            provenance: QuantMatrixProvenance(
                modelRepo: "org/model", commitSHA: "12345678", runDateISO8601: "2026-12-27", logPath: "log.json"
            ),
            measurements: QuantMatrixMeasurements(decodeTPS: 10, probeStatus: .pass, fallbackCount: fallback)
        )
    }

    private func ledger(_ rows: [QuantMatrixRow]) -> QuantMatrixLedger {
        QuantMatrixLedger(title: "Gate C", updatedAtISO8601: "2026-12-27", hardware: "M4 Pro", rows: rows)
    }

    @Test func contradictoryVerifiedRowFailsInSummaryMarkdownAndDiff() {
        let invalid = row(.verified, fallback: 1)
        let candidate = ledger([invalid])
        let summary = candidate.summary()
        #expect(summary.verified == 0)
        #expect(summary.failed == 1)
        #expect(summary.stats(for: .gguf).failed == 1)
        #expect(!candidate.renderMarkdown().contains("[x]"))
        #expect(candidate.renderMarkdown().contains("| failed |"))
        for base in [ledger([]), ledger([row(.pending)]), ledger([row(.verified)])] {
            let diff = candidate.diff(from: base)
            #expect(diff.regressions.map(\.kind) == [.invalidEvidence])
            #expect(diff.newlyVerified.isEmpty)
        }
        #expect(candidate.rows == [invalid])
    }

    @Test func duplicatesAreRejectedInEitherOrderAndOnEitherSide() {
        let good = row(.verified)
        let bad = row(.failed)
        let control = ledger([good])
        #expect(control.diff(from: ledger([])).newlyVerified == [good.key])
        for pair in [[good, bad], [bad, good], [good, good]] {
            let ambiguous = ledger(pair)
            #expect(ambiguous.summary().failed == 2)
            #expect(!ambiguous.renderMarkdown().contains("[x]"))
            for diff in [control.diff(from: ambiguous), ambiguous.diff(from: control)] {
                #expect(diff.regressions.map(\.key) == [good.key])
                #expect(diff.newlyVerified.isEmpty)
            }
        }
    }
}
