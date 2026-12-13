import BasaltEnvs

private struct Draughts100Masks: Sendable {
    var rowMasks = InlineArray<10, UInt64>(repeating: 0)
    var forwardStep = InlineArray<50, UInt64>(repeating: 0)
    var forwardCone = InlineArray<50, UInt64>(repeating: 0)
    var rowOf = InlineArray<50, Int8>(repeating: 0)
    var colOf = InlineArray<50, Int8>(repeating: 0)
    var edgeScore = InlineArray<50, Int8>(repeating: 0)
    var centerInner: UInt64 = 0
    var centerOuter: UInt64 = 0
    var edgeMask: UInt64 = 0
    var leftWing: UInt64 = 0
    var rightWing: UInt64 = 0
    var mainDiagonal: UInt64 = 0
    let homeRank: UInt64 = 0b11111
    let backDefenders: UInt64 = 0b01110
    let goldenSquare: UInt64 = 1 << 2

    init() {
        for sq in 0 ..< 50 {
            let row = sq / 5
            let col = 2 * (sq % 5) + (row % 2)
            let bit = UInt64(1) << UInt64(sq)
            rowOf[sq] = Int8(row)
            colOf[sq] = Int8(col)
            edgeScore[sq] = Int8(abs(2 * row - 9) + abs(2 * col - 9))
            rowMasks[row] |= bit
            if (4 ... 5).contains(row), (2 ... 7).contains(col) {
                centerInner |= bit
            } else if (3 ... 6).contains(row), (2 ... 7).contains(col) {
                centerOuter |= bit
            }
            if col == 0 || col == 9 { edgeMask |= bit }
            if col < 5 { leftWing |= bit } else { rightWing |= bit }
            if row == col { mainDiagonal |= bit }
            var fwd: UInt64 = 0
            for dir in 0 ..< 2 {
                let target = Int(Draughts100Geometry.raySquare(from: sq, direction: dir, step: 0))
                if target >= 0 { fwd |= UInt64(1) << UInt64(target) }
            }
            forwardStep[sq] = fwd
        }
        for sq in 35 ..< 45 {
            var cone = forwardStep[sq]
            if sq < 40 {
                var mid = cone
                while mid != 0 {
                    let m = mid.trailingZeroBitCount
                    mid &= mid - 1
                    cone |= forwardStep[m]
                }
            }
            forwardCone[sq] = cone
        }
    }
}

public enum Draughts100Evaluator {
    private static let masks = Draughts100Masks()

    public static func kingValue(totalPieces: Int) -> Int {
        let eg = endgameWeight(totalPieces: totalPieces)
        return 320 + (60 * eg) / 256
    }

    public static func evaluate(_ position: Draughts100) -> Int {
        let ownMen = position.ownMen
        let ownKings = position.ownKings
        let oppMen = position.opponentMen & ~position.capturedMask
        let oppKings = position.opponentKings & ~position.capturedMask

        let ownManCount = ownMen.nonzeroBitCount
        let ownKingCount = ownKings.nonzeroBitCount
        let oppManCount = oppMen.nonzeroBitCount
        let oppKingCount = oppKings.nonzeroBitCount
        let totalPieces = ownManCount + ownKingCount + oppManCount + oppKingCount
        guard totalPieces > 0 else { return 0 }

        let eg = endgameWeight(totalPieces: totalPieces)
        let mg = 256 - eg
        let kVal = 320 + (60 * eg) / 256

        let material = (ownManCount - oppManCount) * 100 + (ownKingCount - oppKingCount) * kVal
        let revOppMen = Draughts100Geometry.reversed(oppMen)
        let revOppKings = Draughts100Geometry.reversed(oppKings)
        let occ = ownMen | ownKings | oppMen | oppKings
        let revOcc = Draughts100Geometry.reversed(occ)

        let ownPos = sidePositional(
            men: ownMen, kings: ownKings, oppAll: oppMen | oppKings,
            occupied: occ, mg: mg, eg: eg)
        let oppPos = sidePositional(
            men: revOppMen, kings: revOppKings, oppAll: Draughts100Geometry.reversed(ownMen | ownKings),
            occupied: revOcc, mg: mg, eg: eg)
        let mopUp = endgameMopUp(
            ownAll: ownMen | ownKings, oppAll: oppMen | oppKings,
            material: material, totalPieces: totalPieces)
        return material + ownPos - oppPos + mopUp + 6
    }

    private static func endgameWeight(totalPieces: Int) -> Int {
        let clamped = min(max(40 - totalPieces, 0), 32)
        return (clamped * 256) / 32
    }

    private static func sidePositional(
        men: UInt64, kings: UInt64, oppAll: UInt64, occupied: UInt64, mg: Int, eg: Int
    ) -> Int {
        let m = masks
        var score = 0
        let all = men | kings

        score += (men & m.centerInner).nonzeroBitCount * 14
        score += (men & m.centerOuter).nonzeroBitCount * 7
        score += (kings & m.centerInner).nonzeroBitCount * 22
        score += (kings & m.centerOuter).nonzeroBitCount * 10
        score += (kings & m.mainDiagonal).nonzeroBitCount * 18

        let advScale = 2 + (eg * 5) / 256
        var advSum = 0
        for row in 1 ... 8 {
            advSum += (men & m.rowMasks[row]).nonzeroBitCount * row
        }
        score += (advSum * advScale) / 2

        let backMen = (men & m.backDefenders).nonzeroBitCount
        let golden = (men & m.goldenSquare) != 0 ? 12 : 0
        let homeGuards = (men & m.homeRank).nonzeroBitCount
        let backBonus = backMen * 8 + golden + (homeGuards >= 3 ? 6 : 0)
        score += (backBonus * mg) / 256

        score -= (men & m.edgeMask).nonzeroBitCount * 8
        score -= (kings & m.edgeMask).nonzeroBitCount * 6

        let leftCount = (all & m.leftWing).nonzeroBitCount
        let rightCount = (all & m.rightWing).nonzeroBitCount
        let wingDiff = abs(leftCount - rightCount)
        if wingDiff > 2 {
            score -= ((wingDiff - 2) * 5 * mg) / 256
        }

        score += breakthroughBonus(men: men, oppAll: oppAll, occupied: occupied, eg: eg)
        return score
    }

    private static func breakthroughBonus(men: UInt64, oppAll: UInt64, occupied: UInt64, eg: Int) -> Int {
        let m = masks
        var bonus = 0
        let scale = 128 + eg / 2
        var rank8 = men & m.rowMasks[8]
        while rank8 != 0 {
            let sq = rank8.trailingZeroBitCount
            rank8 &= rank8 - 1
            let step = m.forwardStep[sq]
            if (step & ~occupied) != 0 {
                bonus += (55 * scale) / 256
            }
        }
        var rank7 = men & m.rowMasks[7]
        while rank7 != 0 {
            let sq = rank7.trailingZeroBitCount
            rank7 &= rank7 - 1
            let cone = m.forwardCone[sq]
            if (cone & oppAll) == 0 {
                bonus += (34 * scale) / 256
            }
        }
        return bonus
    }

    private static func endgameMopUp(
        ownAll: UInt64, oppAll: UInt64, material: Int, totalPieces: Int
    ) -> Int {
        guard totalPieces <= 10, abs(material) >= 120 else { return 0 }
        let m = masks
        let winning = material > 0 ? ownAll : oppAll
        let losing = material > 0 ? oppAll : ownAll
        var cornerPush = 0
        var distPenalty = 0
        var lBits = losing
        while lBits != 0 {
            let lSq = lBits.trailingZeroBitCount
            lBits &= lBits - 1
            cornerPush += Int(m.edgeScore[lSq]) * 4
            let lr = Int(m.rowOf[lSq])
            let lc = Int(m.colOf[lSq])
            var bestDist = 20
            var wBits = winning
            while wBits != 0 {
                let wSq = wBits.trailingZeroBitCount
                wBits &= wBits - 1
                let d = abs(Int(m.rowOf[wSq]) - lr) + abs(Int(m.colOf[wSq]) - lc)
                if d < bestDist { bestDist = d }
            }
            distPenalty += (18 - bestDist) * 3
        }
        let total = cornerPush + distPenalty
        return material > 0 ? total : -total
    }
}

private struct CheckersMasks: Sendable {
    var rowMasks = InlineArray<8, UInt32>(repeating: 0)
    var forwardStep = InlineArray<32, UInt32>(repeating: 0)
    var forwardCone = InlineArray<32, UInt32>(repeating: 0)
    var rowOf = InlineArray<32, Int8>(repeating: 0)
    var colOf = InlineArray<32, Int8>(repeating: 0)
    var edgeScore = InlineArray<32, Int8>(repeating: 0)
    var centerInner: UInt32 = 0
    var centerOuter: UInt32 = 0
    var edgeMask: UInt32 = 0
    let doubleCorner: UInt32 = (1 << 3) | (1 << 7) | (1 << 24) | (1 << 28)
    let doubleCornerEntry: UInt32 = (1 << 6) | (1 << 11) | (1 << 20) | (1 << 25)
    let singleCorner: UInt32 = (1 << 0) | (1 << 31)
    let bridgeMask: UInt32 = (1 << 1) | (1 << 3)
    let backDefenders: UInt32 = (1 << 1) | (1 << 2) | (1 << 3)

    init() {
        for sq in 0 ..< 32 {
            let row = sq / 4
            let col = 2 * (sq % 4) + (row % 2)
            let bit: UInt32 = 1 << UInt32(sq)
            rowOf[sq] = Int8(row)
            colOf[sq] = Int8(col)
            edgeScore[sq] = Int8(abs(2 * row - 7) + abs(2 * col - 7))
            rowMasks[row] |= bit
            if (3 ... 4).contains(row), (2 ... 5).contains(col) {
                centerInner |= bit
            } else if (2 ... 5).contains(row), (2 ... 5).contains(col) {
                centerOuter |= bit
            }
            if col == 0 || col == 7 { edgeMask |= bit }
            var fwd: UInt32 = 0
            if row < 7 {
                for dc in [-1, 1] {
                    let nc = col + dc
                    if (0 ..< 8).contains(nc) {
                        fwd |= 1 << UInt32((row + 1) * 4 + nc / 2)
                    }
                }
            }
            forwardStep[sq] = fwd
        }
        for sq in 20 ..< 28 {
            var cone = forwardStep[sq]
            if sq < 24 {
                var mid = cone
                while mid != 0 {
                    let m = mid.trailingZeroBitCount
                    mid &= mid - 1
                    cone |= forwardStep[m]
                }
            }
            forwardCone[sq] = cone
        }
    }
}

public enum CheckersEvaluator {
    private static let masks = CheckersMasks()

    public static func kingValue(totalPieces: Int) -> Int {
        let eg = endgameWeight(totalPieces: totalPieces)
        return 165 + (30 * eg) / 256
    }

    public static func evaluate(_ position: Checkers) -> Int {
        let ownMen = position.ownMen
        let ownKings = position.ownKings
        let oppMen = position.opponentMen
        let oppKings = position.opponentKings

        let ownManCount = ownMen.nonzeroBitCount
        let ownKingCount = ownKings.nonzeroBitCount
        let oppManCount = oppMen.nonzeroBitCount
        let oppKingCount = oppKings.nonzeroBitCount
        let totalPieces = ownManCount + ownKingCount + oppManCount + oppKingCount
        guard totalPieces > 0 else { return 0 }

        let eg = endgameWeight(totalPieces: totalPieces)
        let mg = 256 - eg
        let kVal = 165 + (30 * eg) / 256

        let material = (ownManCount - oppManCount) * 100 + (ownKingCount - oppKingCount) * kVal
        let revOppMen = reversed32(oppMen)
        let revOppKings = reversed32(oppKings)
        let occ = ownMen | ownKings | oppMen | oppKings
        let revOcc = reversed32(occ)

        let ownPos = sidePositional(
            men: ownMen, kings: ownKings, oppAll: oppMen | oppKings,
            occupied: occ, mg: mg, eg: eg)
        let oppPos = sidePositional(
            men: revOppMen, kings: revOppKings, oppAll: reversed32(ownMen | ownKings),
            occupied: revOcc, mg: mg, eg: eg)
        let mopUp = endgameMopUp(
            ownAll: ownMen | ownKings, oppAll: oppMen | oppKings,
            material: material, totalPieces: totalPieces)
        return material + ownPos - oppPos + mopUp + 5
    }

    private static func endgameWeight(totalPieces: Int) -> Int {
        let clamped = min(max(24 - totalPieces, 0), 18)
        return (clamped * 256) / 18
    }

    static func reversed32(_ bits: UInt32) -> UInt32 {
        var v = bits
        v = ((v >> 1) & 0x5555_5555) | ((v & 0x5555_5555) << 1)
        v = ((v >> 2) & 0x3333_3333) | ((v & 0x3333_3333) << 2)
        v = ((v >> 4) & 0x0F0F_0F0F) | ((v & 0x0F0F_0F0F) << 4)
        return v.byteSwapped
    }

    private static func sidePositional(
        men: UInt32, kings: UInt32, oppAll: UInt32, occupied: UInt32, mg: Int, eg: Int
    ) -> Int {
        let m = masks
        var score = 0

        score += (men & m.centerInner).nonzeroBitCount * 14
        score += (men & m.centerOuter).nonzeroBitCount * 7
        score += (kings & m.centerInner).nonzeroBitCount * 18
        score += (kings & m.centerOuter).nonzeroBitCount * 9

        score += (kings & m.doubleCorner).nonzeroBitCount * 12
        score += (kings & m.doubleCornerEntry).nonzeroBitCount * 6
        score -= (kings & m.singleCorner).nonzeroBitCount * 10

        let advScale = 3 + (eg * 5) / 256
        var advSum = 0
        for row in 1 ... 6 {
            advSum += (men & m.rowMasks[row]).nonzeroBitCount * row
        }
        score += (advSum * advScale) / 2

        let hasBridge = (men & m.bridgeMask) == m.bridgeMask ? 16 : 0
        let backCount = (men & m.backDefenders).nonzeroBitCount
        score += ((hasBridge + backCount * 7) * mg) / 256

        score -= (men & m.edgeMask).nonzeroBitCount * 7
        score -= (kings & m.edgeMask).nonzeroBitCount * 5

        let mob = mobilityCount(men: men, kings: kings, occupied: occupied)
        score += mob * 3

        score += breakthroughBonus(men: men, oppAll: oppAll, occupied: occupied, eg: eg)
        return score
    }

    private static func mobilityCount(men: UInt32, kings: UInt32, occupied: UInt32) -> Int {
        let empty = ~occupied
        let all = men | kings
        let fwd1 = ((all & 0x0FFF_FFFF) << 4) & empty
        let fwdEven = ((all & 0x0E0E_0E0E) << 3) & empty
        let fwdOdd = ((all & 0x0070_7070) << 5) & empty
        let bwd1 = ((kings & 0xFFFF_FFF0) >> 4) & empty
        let bwdEven = ((kings & 0x0E0E_0E00) >> 5) & empty
        let bwdOdd = ((kings & 0x7070_7070) >> 3) & empty
        return fwd1.nonzeroBitCount + fwdEven.nonzeroBitCount + fwdOdd.nonzeroBitCount
            + bwd1.nonzeroBitCount + bwdEven.nonzeroBitCount + bwdOdd.nonzeroBitCount
    }

    private static func breakthroughBonus(men: UInt32, oppAll: UInt32, occupied: UInt32, eg: Int) -> Int {
        let m = masks
        var bonus = 0
        let scale = 128 + eg / 2
        var rank6 = men & m.rowMasks[6]
        while rank6 != 0 {
            let sq = rank6.trailingZeroBitCount
            rank6 &= rank6 - 1
            if (m.forwardStep[sq] & ~occupied) != 0 {
                bonus += (45 * scale) / 256
            }
        }
        var rank5 = men & m.rowMasks[5]
        while rank5 != 0 {
            let sq = rank5.trailingZeroBitCount
            rank5 &= rank5 - 1
            if (m.forwardCone[sq] & oppAll) == 0 {
                bonus += (28 * scale) / 256
            }
        }
        return bonus
    }

    private static func endgameMopUp(
        ownAll: UInt32, oppAll: UInt32, material: Int, totalPieces: Int
    ) -> Int {
        guard totalPieces <= 8 else { return 0 }
        let m = masks
        if abs(material) < 60 {
            let ownCenter = (ownAll & (m.centerInner | m.doubleCorner)).nonzeroBitCount
            let oppCenter = (oppAll & (m.centerInner | m.doubleCorner)).nonzeroBitCount
            return (ownCenter - oppCenter) * 8
        }
        let winning = material > 0 ? ownAll : oppAll
        let losing = material > 0 ? oppAll : ownAll
        var cornerPush = 0
        var distBonus = 0
        var lBits = losing
        while lBits != 0 {
            let lSq = lBits.trailingZeroBitCount
            lBits &= lBits - 1
            let isSingle = (losing & m.singleCorner & (1 << UInt32(lSq))) != 0 ? 18 : 0
            cornerPush += Int(m.edgeScore[lSq]) * 4 + isSingle
            let lr = Int(m.rowOf[lSq])
            let lc = Int(m.colOf[lSq])
            var bestDist = 16
            var wBits = winning
            while wBits != 0 {
                let wSq = wBits.trailingZeroBitCount
                wBits &= wBits - 1
                let d = abs(Int(m.rowOf[wSq]) - lr) + abs(Int(m.colOf[wSq]) - lc)
                if d < bestDist { bestDist = d }
            }
            distBonus += (14 - bestDist) * 4
        }
        let total = cornerPush + distBonus
        return material > 0 ? total : -total
    }
}
