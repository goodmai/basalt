public struct DFlashVerificationBin: Codable, Equatable, Sendable {
    public let targetWidth: Int
    public private(set) var rounds: Int
    public private(set) var requestedDraftTokens: Int
    public private(set) var verifiedDraftTokens: Int
    public private(set) var acceptedDraftTokens: Int
    public private(set) var fullyAcceptedRounds: Int

    fileprivate init(requested: Int, verified: Int, accepted: Int) {
        targetWidth = verified + 1
        rounds = 1
        requestedDraftTokens = requested
        verifiedDraftTokens = verified
        acceptedDraftTokens = accepted
        fullyAcceptedRounds = verified > 0 && verified == accepted ? 1 : 0
    }

    fileprivate mutating func add(_ other: Self) {
        rounds = Int(clamping: Int128(rounds) + Int128(other.rounds))
        requestedDraftTokens = Int(clamping: Int128(requestedDraftTokens) + Int128(other.requestedDraftTokens))
        verifiedDraftTokens = Int(clamping: Int128(verifiedDraftTokens) + Int128(other.verifiedDraftTokens))
        acceptedDraftTokens = Int(clamping: Int128(acceptedDraftTokens) + Int128(other.acceptedDraftTokens))
        fullyAcceptedRounds = Int(clamping: Int128(fullyAcceptedRounds) + Int128(other.fullyAcceptedRounds))
    }
}

package struct DFlashVerificationHistogram: Equatable, Sendable {
    private var counts: [Int: DFlashVerificationBin] = [:]

    package init() {}

    package var bins: [DFlashVerificationBin]? {
        counts.isEmpty ? nil : counts.values.sorted { $0.targetWidth < $1.targetWidth }
    }

    package mutating func record(requested: Int, verified: Int, accepted: Int) {
        guard requested > 0, requested < Int.max, verified >= 0, verified <= requested,
              accepted >= 0, accepted <= verified else { return }
        add(DFlashVerificationBin(requested: requested, verified: verified, accepted: accepted))
    }

    mutating func merge(_ other: Self) {
        for bin in other.counts.values { add(bin) }
    }

    private mutating func add(_ bin: DFlashVerificationBin) {
        if counts[bin.targetWidth] == nil {
            counts[bin.targetWidth] = bin
        } else {
            counts[bin.targetWidth]?.add(bin)
        }
    }
}
