import BasaltEnvs

public struct ChessOpeningBookMove: Sendable, Equatable {
    public let action: Int
    public let uci: String
    public let weight: Int
}

public enum ChessOpeningBook {
    public static let maxBookPly = 14

    private static let table: [UInt64: [ChessOpeningBookMove]] = buildTable()

    public static var positionCount: Int { table.count }

    public static func lookup(
        position: Chess,
        ply: Int,
        seed: UInt64 = 0
    ) -> ChessOpeningBookMove? {
        guard !position.isChess960, ply < maxBookPly, position.outcome == .ongoing else {
            return nil
        }
        guard let candidates = table[position.zobristHash], !candidates.isEmpty else {
            return nil
        }
        let legal = position.legalMovesUCI
        let legalActions = Set(legal.map(\.action))
        let valid = candidates.filter { legalActions.contains($0.action) }
        guard !valid.isEmpty else { return nil }
        if seed == 0 || valid.count == 1 {
            return valid.max(by: { $0.weight < $1.weight })
        }
        let totalWeight = valid.reduce(0) { $0 + max(1, $1.weight) }
        var rng = EnvRNG(seed: seed ^ position.zobristHash)
        let pick = Int(rng.next() % UInt64(max(1, totalWeight)))
        var running = 0
        for move in valid {
            running += max(1, move.weight)
            if pick < running { return move }
        }
        return valid[0]
    }

    private static func buildTable() -> [UInt64: [ChessOpeningBookMove]] {
        var map: [UInt64: [ChessOpeningBookMove]] = [:]
        for line in canonicalLines {
            insertLine(line.moves, weight: line.weight, into: &map)
        }
        return map
    }

    private static func insertLine(
        _ uciMoves: [String],
        weight: Int,
        into map: inout [UInt64: [ChessOpeningBookMove]]
    ) {
        var pos = Chess()
        for (idx, uci) in uciMoves.enumerated() where idx < maxBookPly {
            guard let action = try? pos.action(uci: Substring(uci)) else { break }
            let hash = pos.zobristHash
            var bucket = map[hash] ?? []
            if let existingIdx = bucket.firstIndex(where: { $0.action == action }) {
                let prev = bucket[existingIdx]
                bucket[existingIdx] = ChessOpeningBookMove(
                    action: prev.action, uci: prev.uci, weight: prev.weight + weight)
            } else {
                bucket.append(ChessOpeningBookMove(action: action, uci: uci, weight: weight))
            }
            map[hash] = bucket
            guard (try? pos.step(action)) != nil else { break }
        }
    }

    private struct OpeningLine {
        let weight: Int
        let moves: [String]
    }

    private static let canonicalLines: [OpeningLine] = [
        OpeningLine(weight: 28, moves: ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5"]),
        OpeningLine(weight: 24, moves: ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6", "d2d3", "d7d6", "e1g1", "e8g8"]),
        OpeningLine(weight: 20, moves: ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5", "c2c3", "d7d6", "e1g1", "a7a6"]),
        OpeningLine(weight: 14, moves: ["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d7d6", "e5f3", "f6e4", "d2d4", "d6d5", "f1d3", "f8e7"]),
        OpeningLine(weight: 10, moves: ["e2e4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "f1b5", "f8b4", "e1g1", "e8g8"]),
        OpeningLine(weight: 10, moves: ["e2e4", "e7e5", "f1c4", "g8f6", "d2d3", "b8c6", "g1f3", "f8c5", "e1g1", "d7d6"]),
        OpeningLine(weight: 8, moves: ["e2e4", "e7e5", "f2f4", "e5f4", "g1f3", "d7d5", "e4d5", "g8f6", "f1b5", "c7c6"]),
        OpeningLine(weight: 26, moves: ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6", "f1e2", "e7e5"]),
        OpeningLine(weight: 20, moves: ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "e7e5", "d4b5", "d7d6"]),
        OpeningLine(weight: 16, moves: ["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "a7a6", "b1c3", "d8c7", "f1d3", "g8f6"]),
        OpeningLine(weight: 12, moves: ["e2e4", "c7c5", "c2c3", "g8f6", "e4e5", "f6d5", "d2d4", "c5d4", "g1f3", "b8c6"]),
        OpeningLine(weight: 10, moves: ["e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2", "f8g7", "d2d3", "d7d6"]),
        OpeningLine(weight: 18, moves: ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g3", "f5g6", "g1f3", "b8d7"]),
        OpeningLine(weight: 14, moves: ["e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5", "g1f3", "e7e6", "f1e2", "c6c5", "e1g1", "b8c6"]),
        OpeningLine(weight: 12, moves: ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6", "e4e5", "f6d7", "f2f4", "c7c5", "g1f3", "b8c6"]),
        OpeningLine(weight: 10, moves: ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5", "d2d4", "g8f6", "g1f3", "c7c6"]),
        OpeningLine(weight: 26, moves: ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3", "e8g8", "g1f3", "h7h6"]),
        OpeningLine(weight: 22, moves: ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "d5c4", "a2a4", "c8f5", "e2e3", "e7e6"]),
        OpeningLine(weight: 18, moves: ["d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "g2g3", "f8e7", "f1g2", "e8g8", "e1g1", "d5c4"]),
        OpeningLine(weight: 14, moves: ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6", "e2e3", "e7e6", "f1c4", "c7c5", "e1g1", "a7a6"]),
        OpeningLine(weight: 14, moves: ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "c7c5", "c2c3", "b8c6", "b1d2", "e7e6"]),
        OpeningLine(weight: 22, moves: ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "d7d5", "b1c3", "f8e7", "c1f4", "e8g8", "e2e3", "b7b6"]),
        OpeningLine(weight: 20, moves: ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8", "f1e2", "e7e5"]),
        OpeningLine(weight: 16, moves: ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5", "g1f3", "c7c5"]),
        OpeningLine(weight: 10, moves: ["d2d4", "g8f6", "c1g5", "f6e4", "g5f4", "d7d5", "e2e3", "c7c5", "f1d3", "b8c6"]),
        OpeningLine(weight: 14, moves: ["g1f3", "d7d5", "d2d4", "g8f6", "c2c4", "e7e6", "g2g3", "f8e7", "f1g2", "e8g8", "e1g1", "b7b6"]),
        OpeningLine(weight: 12, moves: ["g1f3", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "d2d4", "e8g8", "f1e2", "e7e5"]),
        OpeningLine(weight: 14, moves: ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "g2g3", "d7d5", "c4d5", "f6d5", "f1g2", "d5b6"]),
        OpeningLine(weight: 12, moves: ["c2c4", "g8f6", "b1c3", "e7e6", "g1f3", "d7d5", "d2d4", "f8e7", "c1f4", "e8g8", "e2e3", "b7b6"]),
    ]
}
