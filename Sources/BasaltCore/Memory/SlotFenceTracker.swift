import Foundation

public struct SlotFenceTracker: Sendable, Equatable {
    public enum IOState: UInt8, Sendable, Equatable {
        case idle = 0
        case queued = 1
        case reading = 2
        case heldForPrefill = 3
    }

    public private(set) var stamp: UInt64 = 1
    public var fenceLag: UInt64
    private var pinStamp: [UInt64]
    private var ioStates: [IOState]

    public init(slotCount: Int, fenceLag: UInt64 = 0) {
        let count = max(0, slotCount)
        self.fenceLag = fenceLag
        self.pinStamp = [UInt64](repeating: 0, count: count)
        self.ioStates = [IOState](repeating: .idle, count: count)
    }

    public var slotCount: Int { ioStates.count }

    public mutating func advanceHandshake() {
        stamp &+= 1
    }

    public mutating func pin(slot: Int) {
        guard slot >= 0, slot < pinStamp.count else { return }
        pinStamp[slot] = stamp
    }

    public mutating func setIOState(slot: Int, state: IOState) {
        guard slot >= 0, slot < ioStates.count else { return }
        ioStates[slot] = state
    }

    public func ioState(of slot: Int) -> IOState {
        guard slot >= 0, slot < ioStates.count else { return .idle }
        return ioStates[slot]
    }

    public func pinValue(of slot: Int) -> UInt64 {
        guard slot >= 0, slot < pinStamp.count else { return 0 }
        return pinStamp[slot]
    }

    public func isEvictable(slot: Int) -> Bool {
        guard slot >= 0, slot < ioStates.count else { return false }
        guard ioStates[slot] == .idle else { return false }
        let pinned = pinStamp[slot]
        if pinned == 0 { return true }
        let (guardedUntil, overflow) = pinned.addingReportingOverflow(fenceLag)
        if overflow { return false }
        return guardedUntil < stamp
    }
}
