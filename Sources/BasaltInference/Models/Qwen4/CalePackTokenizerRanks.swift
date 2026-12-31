import BasaltCore
import Foundation

struct CalePackTokenizerRanks: Sendable {
    private let ranks: [Data: Int]
    private let pieces: [Data]
    private let longest: Int

    var count: Int { pieces.count }

    init(data: Data, requiredCount: Int) throws(BasaltError) {
        guard (256 ... 262_144).contains(requiredCount), data.count <= 16 * 1024 * 1024 else { throw Self.invalid }
        var ranks = [Data: Int](), pieces = [Data]()
        ranks.reserveCapacity(requiredCount)
        pieces.reserveCapacity(requiredCount)
        var longest = 1, singles = 0
        for line in data.split(separator: 10) {
            let item = line.last == 13 ? line.dropLast() : line
            guard pieces.count < requiredCount, item.count <= 184,
                  let space = item.firstIndex(of: 32),
                  item[item.index(after: space)...].elementsEqual(String(pieces.count).utf8),
                  let piece = Data(base64Encoded: item[..<space]), !piece.isEmpty, piece.count <= 128,
                  ranks.updateValue(pieces.count, forKey: piece) == nil else { throw Self.invalid }
            if piece.count == 1 { singles += 1 }
            longest = max(longest, piece.count)
            pieces.append(piece)
        }
        guard pieces.count == requiredCount, singles == 256 else { throw Self.invalid }
        self.ranks = ranks
        self.pieces = pieces
        self.longest = longest
    }

    private static var invalid: BasaltError {
        .modelConfigurationInvalid(path: "tiktoken.model", reason: "cale: invalid Qwen4 byte ranks")
    }

    func bytes(_ id: Int) -> Data? {
        pieces.indices.contains(id) ? pieces[id] : nil
    }

    func id(_ bytes: Data) -> Int? { ranks[bytes] }

    func append(_ text: String, to result: inout [Int]) {
        let data = Data(text.utf8)
        if let id = ranks[data] {
            result.append(id)
        } else if data.count > 1 {
            var chain = MergeChain(count: data.count)
            chain.encode(data, ranks: self, result: &result)
        }
    }

    private struct MergeChain {
        struct Link {
            var previous: Int
            var end: Int
            var rank = Int.max
        }

        var links: [Link]
        var winners: [Int]

        init(count: Int) {
            links = (0 ..< count).map { Link(previous: $0 - 1, end: $0 + 1) }
            winners = Array(repeating: 0, count: count) + Array(0 ..< count)
        }

        mutating func encode(_ bytes: Data, ranks: CalePackTokenizerRanks, result: inout [Int]) {
            for i in links.indices { links[i].rank = score(i, bytes, ranks) }
            for i in (1 ..< links.count).reversed() { chooseWinner(i) }
            while links[winners[1]].rank != Int.max {
                merge(winners[1], bytes, ranks)
            }
            var i = 0
            while i < links.count {
                let end = links[i].end
                if let id = ranks.id(bytes[i ..< end]) { result.append(id) }
                i = end
            }
        }

        func score(_ i: Int, _ data: Data, _ ranks: CalePackTokenizerRanks) -> Int {
            let next = links[i].end
            guard next < links.count, links[next].end - i <= ranks.longest else { return .max }
            return ranks.id(data[i ..< links[next].end]) ?? .max
        }

        mutating func chooseWinner(_ i: Int) {
            let a = winners[2 * i], b = winners[2 * i + 1]
            winners[i] = (links[a].rank, a) < (links[b].rank, b) ? a : b
        }

        mutating func update(_ i: Int, rank: Int) {
            links[i].rank = rank
            var parent = (links.count + i) / 2
            while parent > 0 {
                chooseWinner(parent)
                parent /= 2
            }
        }

        mutating func merge(_ i: Int, _ bytes: Data, _ ranks: CalePackTokenizerRanks) {
            let right = links[i].end, before = links[i].previous, after = links[right].end
            links[i].end = after
            if after < links.count { links[after].previous = i }
            update(right, rank: .max)
            update(i, rank: score(i, bytes, ranks))
            if before >= 0 { update(before, rank: score(before, bytes, ranks)) }
        }
    }
}
