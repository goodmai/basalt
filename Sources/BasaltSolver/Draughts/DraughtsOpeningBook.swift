import BasaltEnvs

public struct DraughtsOpeningBookMove: Sendable, Equatable {
    public let action: Int
    public let pdn: String
    public let weight: Int
    public let openingName: String

    public init(action: Int, pdn: String, weight: Int, openingName: String) {
        self.action = action
        self.pdn = pdn
        self.weight = weight
        self.openingName = openingName
    }
}

public struct DraughtsOpeningLine: Sendable, Equatable {
    public let name: String
    public let weight: Int
    public let moves: [String]

    public init(name: String, weight: Int, moves: [String]) {
        self.name = name
        self.weight = weight
        self.moves = moves
    }
}

struct DraughtsBookEntry<Key: Hashable & Sendable>: Sendable, Equatable {
    let key: Key
    let action: Int
    let pdn: String
    let weight: Int
    let openingName: String
}

public struct DraughtsOpeningBook: Sendable {
    public static let defaultMaxBookPly = 16
    public static let standard = DraughtsOpeningBook(
        maxBookPly: defaultMaxBookPly,
        draughts100Lines: DraughtsOpeningCatalog.draughts100Lines,
        checkersLines: DraughtsOpeningCatalog.checkersLines,
        includeCheckersBallots: true
    )

    public let maxBookPly: Int
    let draughts100Table: [UInt64: [DraughtsBookEntry<Draughts100Key>]]
    let checkersTable: [UInt64: [DraughtsBookEntry<CheckersKey>]]

    public init(
        maxBookPly: Int = defaultMaxBookPly,
        draughts100Lines: [DraughtsOpeningLine] = DraughtsOpeningCatalog.draughts100Lines,
        checkersLines: [DraughtsOpeningLine] = DraughtsOpeningCatalog.checkersLines,
        includeCheckersBallots: Bool = true
    ) {
        self.maxBookPly = max(0, maxBookPly)
        self.draughts100Table = Self.buildDraughts100Table(
            lines: draughts100Lines,
            maxPly: self.maxBookPly
        )
        self.checkersTable = Self.buildCheckersTable(
            lines: checkersLines,
            maxPly: self.maxBookPly,
            includeBallots: includeCheckersBallots
        )
    }

    init(
        maxBookPly: Int,
        draughts100Table: [UInt64: [DraughtsBookEntry<Draughts100Key>]],
        checkersTable: [UInt64: [DraughtsBookEntry<CheckersKey>]]
    ) {
        self.maxBookPly = max(0, maxBookPly)
        self.draughts100Table = draughts100Table
        self.checkersTable = checkersTable
    }

    public func positionCount(for variant: DraughtsBoardVariant) -> Int {
        switch variant {
        case .draughts100: draughts100Table.count
        case .checkers: checkersTable.count
        }
    }

    public static func lookup(
        position: Draughts100,
        ply: Int,
        seed: UInt64 = 0
    ) -> DraughtsOpeningBookMove? {
        standard.lookup(position: position, ply: ply, seed: seed)
    }

    public static func lookup(
        position: Checkers,
        ply: Int,
        seed: UInt64 = 0
    ) -> DraughtsOpeningBookMove? {
        standard.lookup(position: position, ply: ply, seed: seed)
    }

    public func lookup(
        position: Draughts100,
        ply: Int,
        seed: UInt64 = 0
    ) -> DraughtsOpeningBookMove? {
        guard ply >= 0, ply < maxBookPly, position.outcome == .ongoing, !position.isMidCaptureChain else {
            return nil
        }
        let hash = DraughtsPositionHash.hash(draughts100: position)
        guard let bucket = draughts100Table[hash], !bucket.isEmpty else { return nil }
        guard let chosen = Self.selectEntry(
            from: bucket,
            key: position.key,
            legalMask: position.legalMask,
            hash: hash,
            seed: seed
        ) else { return nil }
        let notation = position.pdnMove(forAction: chosen.action) ?? chosen.pdn
        return DraughtsOpeningBookMove(
            action: chosen.action,
            pdn: notation,
            weight: chosen.weight,
            openingName: chosen.openingName
        )
    }

    public func lookup(
        position: Checkers,
        ply: Int,
        seed: UInt64 = 0
    ) -> DraughtsOpeningBookMove? {
        guard ply >= 0, ply < maxBookPly, position.outcome == .ongoing, !position.isMidCaptureChain else {
            return nil
        }
        let hash = DraughtsPositionHash.hash(checkers: position)
        guard let bucket = checkersTable[hash], !bucket.isEmpty else { return nil }
        guard let chosen = Self.selectEntry(
            from: bucket,
            key: position.key,
            legalMask: position.legalMask,
            hash: hash,
            seed: seed
        ) else { return nil }
        let notation = position.pdnMove(forAction: chosen.action) ?? chosen.pdn
        return DraughtsOpeningBookMove(
            action: chosen.action,
            pdn: notation,
            weight: chosen.weight,
            openingName: chosen.openingName
        )
    }

    private static func selectEntry<Key: Hashable & Sendable>(
        from bucket: [DraughtsBookEntry<Key>],
        key: Key,
        legalMask: ActionMask,
        hash: UInt64,
        seed: UInt64
    ) -> DraughtsBookEntry<Key>? {
        var valid: [DraughtsBookEntry<Key>] = []
        valid.reserveCapacity(bucket.count)
        for entry in bucket where entry.key == key && legalMask.contains(entry.action) {
            valid.append(entry)
        }
        guard !valid.isEmpty else { return nil }
        valid.sort { $0.action < $1.action }
        if seed == 0 || valid.count == 1 {
            return valid.max { lhs, rhs in
                lhs.weight == rhs.weight ? lhs.action > rhs.action : lhs.weight < rhs.weight
            }
        }
        var totalWeight = 0
        for entry in valid { totalWeight += max(1, entry.weight) }
        var rng = EnvRNG(seed: seed ^ hash)
        let pick = Int(rng.next() % UInt64(max(1, totalWeight)))
        var running = 0
        for entry in valid {
            running += max(1, entry.weight)
            if pick < running { return entry }
        }
        return valid[0]
    }
}

extension DraughtsOpeningBook {
    private static func buildDraughts100Table(
        lines: [DraughtsOpeningLine],
        maxPly: Int
    ) -> [UInt64: [DraughtsBookEntry<Draughts100Key>]] {
        var map: [UInt64: [DraughtsBookEntry<Draughts100Key>]] = [:]
        for line in lines {
            insertDraughts100Line(line, maxPly: maxPly, into: &map)
        }
        return map
    }

    private static func insertDraughts100Line(
        _ line: DraughtsOpeningLine,
        maxPly: Int,
        into map: inout [UInt64: [DraughtsBookEntry<Draughts100Key>]]
    ) {
        var pos = Draughts100()
        var turnPly = 0
        for hop in line.moves where turnPly < maxPly {
            guard let action = try? pos.action(pdnHop: Substring(hop)) else { break }
            if !pos.isMidCaptureChain {
                let entry = DraughtsBookEntry(
                    key: pos.key,
                    action: action,
                    pdn: hop,
                    weight: max(1, line.weight),
                    openingName: line.name
                )
                appendEntry(entry, hash: DraughtsPositionHash.hash(draughts100: pos), addWeight: true, into: &map)
            }
            guard let result = try? pos.step(action) else { break }
            if result.sideToMoveChanged { turnPly += 1 }
        }
    }

    private static func buildCheckersTable(
        lines: [DraughtsOpeningLine],
        maxPly: Int,
        includeBallots: Bool
    ) -> [UInt64: [DraughtsBookEntry<CheckersKey>]] {
        var map: [UInt64: [DraughtsBookEntry<CheckersKey>]] = [:]
        for line in lines {
            insertCheckersLine(line, maxPly: maxPly, into: &map)
        }
        if includeBallots {
            insertStandardCheckersBallots(maxPly: maxPly, into: &map)
        }
        return map
    }

    private static func insertCheckersLine(
        _ line: DraughtsOpeningLine,
        maxPly: Int,
        into map: inout [UInt64: [DraughtsBookEntry<CheckersKey>]]
    ) {
        var pos = Checkers()
        var turnPly = 0
        for hop in line.moves where turnPly < maxPly {
            guard let action = try? pos.action(pdnHop: Substring(hop)) else { break }
            if !pos.isMidCaptureChain {
                let entry = DraughtsBookEntry(
                    key: pos.key,
                    action: action,
                    pdn: hop,
                    weight: max(1, line.weight),
                    openingName: line.name
                )
                appendEntry(entry, hash: DraughtsPositionHash.hash(checkers: pos), addWeight: true, into: &map)
            }
            guard let result = try? pos.step(action) else { break }
            if result.sideToMoveChanged { turnPly += 1 }
        }
    }

    private static func insertStandardCheckersBallots(
        maxPly: Int,
        into map: inout [UInt64: [DraughtsBookEntry<CheckersKey>]]
    ) {
        for ballot in CheckersBallots.standard156() {
            var pos = Checkers()
            var turnPly = 0
            for action in ballot.actions where turnPly < maxPly {
                guard pos.legalMask.contains(action) else { break }
                if !pos.isMidCaptureChain, let notation = pos.pdnMove(forAction: action) {
                    let entry = DraughtsBookEntry(
                        key: pos.key,
                        action: action,
                        pdn: notation,
                        weight: 1,
                        openingName: "3-Move Ballot"
                    )
                    appendEntry(entry, hash: DraughtsPositionHash.hash(checkers: pos), addWeight: false, into: &map)
                }
                guard let result = try? pos.step(action) else { break }
                if result.sideToMoveChanged { turnPly += 1 }
            }
        }
    }

    private static func appendEntry<Key: Hashable & Sendable>(
        _ entry: DraughtsBookEntry<Key>,
        hash: UInt64,
        addWeight: Bool,
        into map: inout [UInt64: [DraughtsBookEntry<Key>]]
    ) {
        var bucket = map[hash] ?? []
        if let idx = bucket.firstIndex(where: { $0.key == entry.key && $0.action == entry.action }) {
            guard addWeight else { return }
            let prev = bucket[idx]
            bucket[idx] = DraughtsBookEntry(
                key: prev.key,
                action: prev.action,
                pdn: prev.pdn,
                weight: prev.weight + entry.weight,
                openingName: prev.weight >= entry.weight ? prev.openingName : entry.openingName
            )
        } else {
            bucket.append(entry)
        }
        map[hash] = bucket
    }
}

public enum DraughtsOpeningCatalog {
    public static let draughts100Lines: [DraughtsOpeningLine] = [
        DraughtsOpeningLine(name: "Roozenburg 32-28", weight: 28, moves: ["32-28", "17-22", "28x17", "11x22", "37-32", "12-17", "31-26", "6-11", "32-27", "22x31", "36x27", "17-21"]),
        DraughtsOpeningLine(name: "Classic 32-28", weight: 24, moves: ["32-28", "18-23", "33-29", "23x32", "37x28", "17-22", "28x17", "11x22", "39-33", "12-18", "31-27"]),
        DraughtsOpeningLine(name: "Main 32-28", weight: 22, moves: ["32-28", "18-22", "37-32", "12-18", "41-37", "7-12", "31-27", "22x31", "36x27", "1-7"]),
        DraughtsOpeningLine(name: "Flank 32-28", weight: 16, moves: ["32-28", "16-21", "31-26", "11-16", "37-32", "7-11", "36-31", "1-7", "41-36", "21-27"]),
        DraughtsOpeningLine(name: "Exchange 32-28", weight: 16, moves: ["32-28", "19-23", "28x19", "14x23", "37-32", "10-14", "34-29", "23x34", "40x29", "14-19"]),
        DraughtsOpeningLine(name: "Tempo 32-28", weight: 14, moves: ["32-28", "20-25", "37-32", "14-20", "41-37", "10-14", "31-27", "5-10", "34-29", "19-23"]),
        DraughtsOpeningLine(name: "Keller 34-30", weight: 24, moves: ["34-30", "20-25", "30-24", "19x30", "35x24", "25-30", "24x35", "14-20", "40-34", "10-14"]),
        DraughtsOpeningLine(name: "Classical 34-30", weight: 18, moves: ["34-30", "19-23", "30-25", "14-19", "25x14", "9x20", "35-30", "10-14", "39-34", "4-9"]),
        DraughtsOpeningLine(name: "Wing 34-30", weight: 14, moves: ["34-30", "17-21", "30-25", "11-17", "35-30", "17-22", "31-26", "6-11", "26x17", "17x28"]),
        DraughtsOpeningLine(name: "Central 33-29", weight: 22, moves: ["33-29", "19-23", "39-33", "14-19", "35-30", "20-25", "44-39", "10-14", "30-24", "19x30"]),
        DraughtsOpeningLine(name: "Main 33-29", weight: 18, moves: ["33-29", "17-22", "39-33", "11-17", "44-39", "6-11", "32-28", "17-21", "28x17", "17x26"]),
        DraughtsOpeningLine(name: "Line 33-29", weight: 16, moves: ["33-29", "18-22", "38-33", "12-18", "32-28", "18-23", "29x18", "18x27", "7-12", "33-29"]),
        DraughtsOpeningLine(name: "Active 31-27", weight: 20, moves: ["31-27", "17-21", "36-31", "11-17", "31-26", "6-11", "37-31", "1-6", "41-37", "17-22"]),
        DraughtsOpeningLine(name: "Exchange 31-27", weight: 16, moves: ["31-27", "19-23", "34-29", "23x34", "40x29", "14-19", "39-34", "10-14", "45-40", "5-10"]),
        DraughtsOpeningLine(name: "Left 31-27", weight: 14, moves: ["31-27", "18-22", "27x18", "12x23", "37-31", "7-12", "32-28", "23x32", "38x27", "1-7"]),
    ]

    public static let checkersLines: [DraughtsOpeningLine] = [
        DraughtsOpeningLine(name: "Old Fourteenth", weight: 30, moves: ["22-18", "10-14", "25-22", "11-16", "29-25", "16-20", "18-15", "9-13", "22-18", "5-9"]),
        DraughtsOpeningLine(name: "Single Corner", weight: 28, moves: ["22-18", "11-15", "18x11", "8x15", "25-22", "4-8", "29-25", "8-11", "21-17", "9-13"]),
        DraughtsOpeningLine(name: "Cross", weight: 24, moves: ["22-18", "10-15", "25-22", "6-10", "29-25", "10-14", "23-19", "14x23", "19x10", "7x14"]),
        DraughtsOpeningLine(name: "Switcher", weight: 22, moves: ["22-18", "12-16", "24-20", "8-12", "25-22", "16-19", "23x16", "12x19", "27-23", "11-16"]),
        DraughtsOpeningLine(name: "Edinburgh", weight: 18, moves: ["24-20", "11-15", "21-17", "9-13", "25-21", "6-9", "23-19", "15x24", "28x19", "9-14"]),
        DraughtsOpeningLine(name: "Laird and Lady", weight: 20, moves: ["22-18", "10-14", "25-22", "11-16", "24-20", "16-19", "23x16", "12x19", "18-15", "9-13"]),
        DraughtsOpeningLine(name: "Double Corner", weight: 18, moves: ["24-19", "11-15", "28-24", "8-11", "22-17", "9-14", "25-22", "4-8", "17-13", "11-16"]),
        DraughtsOpeningLine(name: "Kelso", weight: 18, moves: ["23-18", "11-16", "26-23", "8-11", "22-17", "9-13", "30-26", "13x22", "26x17", "4-8"]),
        DraughtsOpeningLine(name: "Denny", weight: 16, moves: ["23-19", "11-15", "22-18", "15x22", "25x18", "9-13", "27-23", "8-11", "29-25", "4-8"]),
        DraughtsOpeningLine(name: "Bristol", weight: 16, moves: ["22-17", "11-15", "25-22", "8-11", "29-25", "9-13", "23-19", "4-8", "17-14", "10x17"]),
        DraughtsOpeningLine(name: "Glasgow", weight: 20, moves: ["22-18", "10-14", "25-22", "11-16", "22-17", "9-13", "17x10", "6x15", "15x22", "26x17"]),
        DraughtsOpeningLine(name: "Will o' the Wisp", weight: 18, moves: ["22-18", "10-14", "24-20", "11-15", "18x11", "8x15", "28-24", "4-8", "23-19", "6-10"]),
    ]
}
