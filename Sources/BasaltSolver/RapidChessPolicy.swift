import BasaltEnvs
import Foundation

public enum RapidTimePreset: String, Sendable, CaseIterable, Codable, Identifiable {
    case bullet1p0
    case rapid3p2
    case rapid5p0
    case fastEval

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .bullet1p0: "1+0 Bullet"
        case .rapid3p2: "3+2 Rapid"
        case .rapid5p0: "5+0 Blitz"
        case .fastEval: "Fast Eval"
        }
    }

    public var timeControl: RapidTimeControl {
        RapidTimeControl.preset(self)
    }
}

public struct RapidTimeControl: Sendable, Equatable, Codable {
    public let initialMilliseconds: Int
    public let incrementMilliseconds: Int
    public let minReserveMilliseconds: Int
    public let maxMovesHorizon: Int
    public let hardFractionCap: Double

    public init(
        initialMilliseconds: Int,
        incrementMilliseconds: Int,
        minReserveMilliseconds: Int = 50,
        maxMovesHorizon: Int = 60,
        hardFractionCap: Double = 0.15
    ) {
        self.initialMilliseconds = max(1, initialMilliseconds)
        self.incrementMilliseconds = max(0, incrementMilliseconds)
        self.minReserveMilliseconds = max(0, minReserveMilliseconds)
        self.maxMovesHorizon = max(1, maxMovesHorizon)
        self.hardFractionCap = min(1.0, max(0.01, hardFractionCap))
    }

    public static func preset(_ preset: RapidTimePreset) -> RapidTimeControl {
        switch preset {
        case .bullet1p0: RapidTimeControl(initialMilliseconds: 60_000, incrementMilliseconds: 0)
        case .rapid3p2: RapidTimeControl(initialMilliseconds: 180_000, incrementMilliseconds: 2_000)
        case .rapid5p0: RapidTimeControl(initialMilliseconds: 300_000, incrementMilliseconds: 0)
        case .fastEval: RapidTimeControl(initialMilliseconds: 15_000, incrementMilliseconds: 200)
        }
    }
}

public struct RapidClockState: Sendable, Equatable {
    public var whiteRemainingMilliseconds: Int
    public var blackRemainingMilliseconds: Int
    public var incrementMilliseconds: Int
    public var moveCountWhite: Int = 0
    public var moveCountBlack: Int = 0

    public init(control: RapidTimeControl) {
        self.whiteRemainingMilliseconds = control.initialMilliseconds
        self.blackRemainingMilliseconds = control.initialMilliseconds
        self.incrementMilliseconds = control.incrementMilliseconds
    }

    public func remainingMilliseconds(whiteToMove: Bool) -> Int {
        whiteToMove ? whiteRemainingMilliseconds : blackRemainingMilliseconds
    }

    public func isFlagged(whiteToMove: Bool) -> Bool {
        remainingMilliseconds(whiteToMove: whiteToMove) <= 0
    }

    public mutating func recordMove(whiteToMove: Bool, elapsedMilliseconds: Int) -> Bool {
        let spent = max(0, elapsedMilliseconds)
        let current = max(0, whiteToMove ? whiteRemainingMilliseconds : blackRemainingMilliseconds)
        if current <= 0 || spent >= current {
            if whiteToMove {
                whiteRemainingMilliseconds = 0
            } else {
                blackRemainingMilliseconds = 0
            }
            return false
        }
        let afterMove = current - spent
        let inc = max(0, incrementMilliseconds)
        let (rawUpdated, addOverflow) = afterMove.addingReportingOverflow(inc)
        let updated = addOverflow ? Int.max : rawUpdated
        if whiteToMove {
            whiteRemainingMilliseconds = updated
            let count = max(0, moveCountWhite)
            moveCountWhite = count < Int.max ? count + 1 : Int.max
        } else {
            blackRemainingMilliseconds = updated
            let count = max(0, moveCountBlack)
            moveCountBlack = count < Int.max ? count + 1 : Int.max
        }
        return true
    }

    public func formattedClock(whiteToMove: Bool) -> String {
        let ms = max(0, remainingMilliseconds(whiteToMove: whiteToMove))
        let totalSeconds = ms / 1000
        let minutes = totalSeconds / 60
        let seconds = totalSeconds % 60
        if ms < 20_000 {
            let tenths = (ms % 1000) / 100
            return String(format: "%d:%02d.%d", minutes, seconds, tenths)
        }
        return String(format: "%02d:%02d", minutes, seconds)
    }
}

public struct RapidMoveAllocation: Sendable, Equatable {
    public let softMilliseconds: Int
    public let hardMilliseconds: Int
    public let maxDepthBin: Int
    public let maxFlopsForMove: Int

    public init(softMilliseconds: Int, hardMilliseconds: Int, maxDepthBin: Int, maxFlopsForMove: Int) {
        self.softMilliseconds = softMilliseconds
        self.hardMilliseconds = hardMilliseconds
        self.maxDepthBin = maxDepthBin
        self.maxFlopsForMove = maxFlopsForMove
    }

    public func deadline(from start: ContinuousClock.Instant = .now) -> ContinuousClock.Instant {
        start.advanced(by: .milliseconds(hardMilliseconds))
    }
}

public enum RapidTimeControlPolicy {
    public static func allocateMove(
        clock: RapidClockState,
        whiteToMove: Bool,
        ply: Int,
        control: RapidTimeControl,
        budget: SolverResourceBudget
    ) -> RapidMoveAllocation {
        let remaining = max(0, clock.remainingMilliseconds(whiteToMove: whiteToMove))
        let movesPlayed = max(0, whiteToMove ? clock.moveCountWhite : clock.moveCountBlack)
        let movesLeft = max(8, control.maxMovesHorizon - min(movesPlayed, max(0, control.maxMovesHorizon - 8)))
        let usable = remaining > control.minReserveMilliseconds ? remaining - control.minReserveMilliseconds : 0
        let incBonus = (control.incrementMilliseconds / 4) * 3 + ((control.incrementMilliseconds % 4) * 3) / 4
        let (rawSoftBase, softOverflow) = (usable / movesLeft).addingReportingOverflow(incBonus)
        let softBase = softOverflow ? Int.max : rawSoftBase
        let soft = usable > 0 ? min(usable, max(1, softBase)) : 0
        let scaledCap = Double(usable) * control.hardFractionCap
        let cap = scaledCap >= Double(usable) ? max(1, usable) : max(1, Int(scaledCap))
        let (rawSoftTriple, tripleOverflow) = soft.multipliedReportingOverflow(by: 3)
        let softTriple = tripleOverflow ? Int.max : rawSoftTriple
        let hard: Int
        if usable > 0 {
            hard = min(usable, max(soft, min(cap, softTriple)))
        } else {
            hard = remaining > 0 ? max(1, remaining / 4) : 0
        }
        let timeBin = depthBinCap(remainingMs: remaining, hardMs: hard)
        let binCap = min(timeBin, budget.activeStepMaxDepthBin)
        let maxFlops = min(budget.remainingFlops, budget.stepCost(forDepthIndex: binCap))
        return RapidMoveAllocation(
            softMilliseconds: soft,
            hardMilliseconds: hard,
            maxDepthBin: binCap,
            maxFlopsForMove: max(0, maxFlops)
        )
    }

    private static func depthBinCap(remainingMs: Int, hardMs: Int) -> Int {
        if remainingMs < 1_000 || hardMs < 20 { return 0 }
        if remainingMs < 5_000 || hardMs < 80 { return 1 }
        if remainingMs < 20_000 || hardMs < 250 { return 2 }
        if remainingMs < 60_000 || hardMs < 750 { return 3 }
        if remainingMs < 150_000 { return 4 }
        return 5
    }
}
