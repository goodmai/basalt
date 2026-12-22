import BasaltCore
import Foundation

extension PostizClientActor {
    func persistMergedPublishReceipts(
        _ postReceipts: [PostizIntegrationReceipt],
        initial: PostizReservationRecord
    ) async throws(PostizError) -> PostizPublishResult {
        var base = initial
        for _ in 0 ..< 3 {
            let merged = Self.mergeChannelReceipts(existing: base.receipts, incoming: postReceipts)
            let nextUpdatedAt = try Self.nextUpdatedAtMs(after: base.updatedAtMs, now: clock())
            let updated = base.updating(receipts: merged, updatedAtMs: nextUpdatedAt)
            let outcome: Result<PostizReservationRecord?, PostizError> = withTaskCancellationShield {
                do throws(PostizError) {
                    return .success(try ledgerStore.appendIfUnchanged(updated, expectedUpdatedAtMs: base.updatedAtMs))
                } catch {
                    return .failure(error)
                }
            }
            switch outcome {
            case .success(nil):
                reservationsByID[updated.reservationID] = updated
                reservationIDByScopeKey[updated.scopeKey] = updated.reservationID
                return PostizPublishResult(dryRun: false, replayed: false, reservation: updated, preview: nil)
            case .success(let newer?):
                reservationsByID[newer.reservationID] = newer
                reservationIDByScopeKey[newer.scopeKey] = newer.reservationID
                base = newer
            case .failure:
                throw .storageFailure(redactedCode: "receipt_persist_failed")
            }
        }
        throw .storageFailure(redactedCode: "receipt_persist_failed")
    }

    static func mergeChannelReceipts(
        existing: [PostizIntegrationReceipt],
        incoming: [PostizIntegrationReceipt]
    ) -> [PostizIntegrationReceipt] {
        var byID: [String: PostizIntegrationReceiptStatus] = [:]
        for item in incoming { byID[item.integrationID] = item.status }
        return existing.map { current in
            guard let next = byID[current.integrationID] else { return current }
            switch (current.status, next) {
            case (.reserved, _), (.unresolved, .sent): return PostizIntegrationReceipt(integrationID: current.integrationID, status: next)
            case (.sent(let lhs), .sent(let rhs)):
                return PostizIntegrationReceipt(integrationID: current.integrationID, status: lhs == rhs ? .sent(postID: lhs) : .unresolved)
            default: return current
            }
        }
    }
}
