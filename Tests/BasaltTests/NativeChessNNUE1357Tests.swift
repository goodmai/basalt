import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Issue #1357 Native Chess SIMD NNUE Loaders and Evaluators")
struct NativeChessNNUE1357Tests {
    static let benchmarkFENs: [String] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 4 5",
        "r2q1rk1/1pp2ppp/p1np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 b - - 6 8",
        "4k3/3p4/8/4P3/8/8/4R3/4K3 w - - 0 40",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
    ]

    @Test("Stockfish SFNNv9 and SFNNv10 LEB128 encode/decode round-trip and evaluator load")
    func stockfishRoundTripAndVersionSupport() throws {
        for version in [StockfishNNUEVersion.sfnnv9, StockfishNNUEVersion.sfnnv10] {
            let weights = try Self.makeSyntheticStockfishWeights(
                version: version, ftDim: 64, l2Dim: 16, l3Dim: 32, seed: 101
            )
            let binary = weights.encodeBinary()
            let decoded = try StockfishNNUEReader.load(fromData: binary)
            #expect(decoded == weights)
            #expect(decoded.architecture.version == version)
            #expect(decoded.ftDim == 64)

            let tempDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("sfnn-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tempDir) }
            let url = tempDir.appendingPathComponent("test.nnue")
            try binary.write(to: url)
            let evaluator = try NativeChessNNUEEvaluator.load(from: url)
            #expect(evaluator.family == .stockfishNNUE)
            #expect(evaluator.evaluateCentipawns(position: Chess()) == StockfishNNUENetwork(weights: weights).evaluateCentipawns(position: Chess()))
        }
    }

    @Test("Stockfish reader rejects bad magic, unsupported version, corrupted arch hash, and truncated payloads")
    func stockfishRejectsCorruptHeaders() throws {
        let weights = try Self.makeSyntheticStockfishWeights(
            version: .sfnnv9, ftDim: 32, l2Dim: 8, l3Dim: 16, seed: 202
        )
        let valid = weights.encodeBinary()

        var badMagic = valid
        badMagic[0] = 0xDE
        badMagic[1] = 0xAD
        #expect(throws: NativeChessModelError.self) {
            try StockfishNNUEReader.load(fromData: badMagic)
        }

        var badSFVersion = valid
        badSFVersion[0] = 0x10
        #expect(throws: NativeChessModelError.self) {
            try StockfishNNUEReader.load(fromData: badSFVersion)
        }

        var badHash = valid
        badHash[4] ^= 0xFF
        #expect(throws: NativeChessModelError.self) {
            try StockfishNNUEReader.load(fromData: badHash)
        }

        let truncated = Data(valid.prefix(valid.count / 2))
        #expect(throws: NativeChessModelError.self) {
            try StockfishNNUEReader.load(fromData: truncated)
        }
    }

    @Test("HalfKAv2_hm horizontal mirroring parity for e1 vs d1 and g1 vs b1")
    func halfKAv2HorizontalMirroringParity() throws {
        let f1 = try #require(
            StockfishNNUENetwork.featureIndex(piece: ChessPiece.queen, square: 13, kingSquare: 4, whitePerspective: true)
        )
        let f2 = try #require(
            StockfishNNUENetwork.featureIndex(piece: ChessPiece.queen, square: 10, kingSquare: 3, whitePerspective: true)
        )
        #expect(f1 == f2)

        let g1Feat = try #require(
            StockfishNNUENetwork.featureIndex(piece: ChessPiece.rook, square: 7, kingSquare: 6, whitePerspective: true)
        )
        let b1Feat = try #require(
            StockfishNNUENetwork.featureIndex(piece: ChessPiece.rook, square: 0, kingSquare: 1, whitePerspective: true)
        )
        #expect(g1Feat == b1Feat)

        let weights = try Self.makeSymmetricMirrorStockfishWeights(ftDim: 32, seed: 303)
        let net = StockfishNNUENetwork(weights: weights)
        let e1Pos = try Chess(fen: "4k3/8/8/8/8/5Q2/8/4K3 w - - 0 1")
        let d1Pos = try Chess(fen: "3k4/8/8/8/8/2Q5/8/3K4 w - - 0 1")
        #expect(net.evaluateCentipawns(position: e1Pos) == net.evaluateCentipawns(position: d1Pos))

        let g1Pos = try Chess(fen: "6k1/8/8/8/8/8/5P2/5RK1 w - - 0 1")
        let b1Pos = try Chess(fen: "1k6/8/8/8/8/8/2P5/1KR5 w - - 0 1")
        #expect(net.evaluateCentipawns(position: g1Pos) == net.evaluateCentipawns(position: b1Pos))
    }

    @Test("Stockfish SIMD evaluation matches scalar reference within 1 cp across FENs")
    func stockfishSIMDMatchesScalarReference() throws {
        let weights = try Self.makeSyntheticStockfishWeights(
            version: .sfnnv10, ftDim: 64, l2Dim: 16, l3Dim: 32, seed: 404
        )
        let net = StockfishNNUENetwork(weights: weights)
        for fen in Self.benchmarkFENs {
            let pos = try Chess(fen: fen)
            let simdCp = net.evaluateCentipawns(position: pos)
            let scalarCp = net.evaluateScalarReference(position: pos)
            #expect(abs(simdCp - scalarCp) <= 1)
        }
    }

    @Test("Stockfish Big/Small net routing respects threshold and matches scalar reference")
    func stockfishBigSmallRouting() throws {
        let weights = try Self.makeDualStockfishWeights(threshold: 40, seed: 505)
        let net = StockfishNNUENetwork(weights: weights)
        let balanced = try Chess(fen: "4k3/8/8/8/8/8/8/4K3 w - - 0 1")
        let imbalanced = try Chess(fen: "4k3/8/8/8/8/8/3QQQQ1/4K3 w - - 0 1")

        let balResult = net.evaluateWithRouting(position: balanced)
        let imbResult = net.evaluateWithRouting(position: imbalanced)
        #expect(!balResult.usedSmallNet)
        #expect(imbResult.usedSmallNet)
        #expect(abs(balResult.centipawns - net.evaluateScalarReference(position: balanced)) <= 1)
        #expect(abs(imbResult.centipawns - net.evaluateScalarReference(position: imbalanced)) <= 1)
    }

    @Test("Stockfish incremental accumulator matches full refresh across quiet, capture, castle, EP, promotion")
    func stockfishIncrementalAccumulatorParity() throws {
        let weights = try Self.makeDualStockfishWeights(threshold: 500, seed: 606)
        let net = StockfishNNUENetwork(weights: weights)
        try Self.verifyIncrementalLines { pos, move, isFirst in
            var acc = StockfishNNUEAccumulator()
            acc.reset(position: pos, network: net)
            acc.applyDelta(before: pos, move: move, network: net)
            let next = pos.applyingSearchMove(move)
            #expect(acc.evaluateCentipawns(position: next, network: net) == net.evaluateCentipawns(position: next))
            if isFirst {
                #expect(abs(net.evaluateCentipawns(position: next) - net.evaluateScalarReference(position: next)) <= 1)
            }
        }
    }
}

extension NativeChessNNUE1357Tests {
    @Test("Berserk, Koivisto, and Clover round-trip, corrupt refusal, SIMD parity, and incremental parity")
    func thirdPartyNNUEFormatsSuite() throws {
        let berserk = try Self.makeBerserk(hiddenSize: 64, seed: 701)
        let berserkDecoded = try BerserkNNUENetwork.load(fromData: berserk.encodeBinary())
        #expect(berserkDecoded == berserk)
        try Self.assertCorruptRefused(valid: berserk.encodeBinary()) { try BerserkNNUENetwork.load(fromData: $0) }
        try Self.assertSIMDScalarParity(
            simd: { berserk.evaluateCentipawns(position: $0) },
            scalar: { berserk.evaluateScalarReference(position: $0) }
        )
        try Self.verifyIncrementalLines { pos, move, _ in
            var acc = BerserkNNUEAccumulator()
            acc.reset(position: pos, network: berserk)
            acc.applyDelta(before: pos, move: move, network: berserk)
            let next = pos.applyingSearchMove(move)
            #expect(acc.evaluateCentipawns(position: next, network: berserk) == berserk.evaluateCentipawns(position: next))
        }

        let koivisto = try Self.makeKoivisto(hiddenSize: 64, seed: 702)
        let koivistoDecoded = try KoivistoNNUENetwork.load(fromData: koivisto.encodeBinary())
        #expect(koivistoDecoded == koivisto)
        try Self.assertCorruptRefused(valid: koivisto.encodeBinary()) { try KoivistoNNUENetwork.load(fromData: $0) }
        try Self.assertSIMDScalarParity(
            simd: { koivisto.evaluateCentipawns(position: $0) },
            scalar: { koivisto.evaluateScalarReference(position: $0) }
        )
        try Self.verifyIncrementalLines { pos, move, _ in
            var acc = KoivistoNNUEAccumulator()
            acc.reset(position: pos, network: koivisto)
            acc.applyDelta(before: pos, move: move, network: koivisto)
            let next = pos.applyingSearchMove(move)
            #expect(acc.evaluateCentipawns(position: next, network: koivisto) == koivisto.evaluateCentipawns(position: next))
        }

        let clover = try Self.makeClover(hiddenSize: 64, seed: 703)
        let cloverDecoded = try CloverNNUENetwork.load(fromData: clover.encodeBinary())
        #expect(cloverDecoded == clover)
        try Self.assertCorruptRefused(valid: clover.encodeBinary()) { try CloverNNUENetwork.load(fromData: $0) }
        try Self.assertSIMDScalarParity(
            simd: { clover.evaluateCentipawns(position: $0) },
            scalar: { clover.evaluateScalarReference(position: $0) }
        )
        try Self.verifyIncrementalLines { pos, move, _ in
            var acc = CloverNNUEAccumulator()
            acc.reset(position: pos, network: clover)
            acc.applyDelta(before: pos, move: move, network: clover)
            let next = pos.applyingSearchMove(move)
            #expect(acc.evaluateCentipawns(position: next, network: clover) == clover.evaluateCentipawns(position: next))
        }
    }

    @Test("NativeChessFormatDetector detects all 8 families and ChessDeepSearch uses nativeNNUE")
    func formatDetectorAndDeepSearchIntegration() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("detect-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let sf = try Self.makeSyntheticStockfishWeights(version: .sfnnv9, ftDim: 32, l2Dim: 8, l3Dim: 16, seed: 801)
        let cl = try Self.makeClover(hiddenSize: 32, seed: 802)
        let br = try Self.makeBerserk(hiddenSize: 32, seed: 803)
        let kv = try Self.makeKoivisto(hiddenSize: 32, seed: 804)

        let files: [(String, Data, NativeChessModelFamily)] = [
            ("stockfish.nnue", sf.encodeBinary(), .stockfishNNUE),
            ("quantised.nnue", cl.encodeBinary(), .cloverNNUE),
            ("berserk.nn", br.encodeBinary(), .berserkNN),
            ("koivisto.net", kv.encodeBinary(), .koivistoNet),
            ("lc0-net.pb.gz", Data([0x1F, 0x8B, 0x08]), .lc0Protobuf),
            ("maia-1500.pb.gz", Data([0x1F, 0x8B, 0x08]), .maia),
            ("maia2.safetensors", Self.makeSafetensorsHeaderData(keys: ["board_embed.weight", "elo_self_embed.weight"]), .maia2),
            ("searchless.safetensors", Self.makeSafetensorsHeaderData(keys: ["token_emb.weight", "return_buckets"]), .searchlessChess),
        ]
        for (name, bytes, expectedFamily) in files {
            let url = tempDir.appendingPathComponent(name)
            try bytes.write(to: url)
            #expect(try NativeChessFormatDetector.detect(at: url) == expectedFamily)
        }

        let wdl = NativeChessWDL(win: 0.7, draw: 0.2, loss: 0.1)
        #expect(abs(wdl.expectedScore - 0.8) < 1e-5)
        #expect(wdl.centipawns > 100)

        let eval = NativeChessNNUEEvaluator.berserk(br)
        let config = ChessDeepSearchConfig(maxDepth: 2, nativeNNUE: eval)
        let result = ChessDeepSearch.search(position: Chess(), timeLimitMilliseconds: 200, config: config)
        #expect(result.completedDepth >= 1)
        #expect(!result.bestUCI.isEmpty)
    }
}

extension NativeChessNNUE1357Tests {
    private static func assertCorruptRefused<T>(
        valid: Data,
        loader: (Data) throws -> T
    ) throws {
        var badMagic = valid
        badMagic[0] = 0x58
        #expect(throws: NativeChessModelError.self) { _ = try loader(badMagic) }
        let truncated = Data(valid.prefix(max(1, valid.count / 2)))
        #expect(throws: NativeChessModelError.self) { _ = try loader(truncated) }
    }

    private static func assertSIMDScalarParity(
        simd: (Chess) -> Int32,
        scalar: (Chess) -> Int32
    ) throws {
        for fen in benchmarkFENs {
            let pos = try Chess(fen: fen)
            #expect(abs(simd(pos) - scalar(pos)) <= 1)
        }
    }

    private static func verifyIncrementalLines(
        check: (Chess, ChessMove, Bool) throws -> Void
    ) throws {
        let scenarios: [(String, [String])] = [
            ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8", ["e1g1", "e8c8", "c4e6", "d7e6"]),
            ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", ["e5d6", "g8f6"]),
            ("3k4/4P3/8/8/8/8/8/4K3 w - - 0 1", ["e7e8q"]),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", ["e1c1", "f6e4", "d5e6"]),
        ]
        for (fen, uciLine) in scenarios {
            var pos = try Chess(fen: fen)
            for (idx, uci) in uciLine.enumerated() {
                let action = try pos.action(uci: Substring(uci))
                let moves = pos.allSearchMoves()
                var chosen: ChessMove?
                for i in 0 ..< moves.count where moves[i].action == action {
                    chosen = moves[i]
                    break
                }
                let move = try #require(chosen)
                try check(pos, move, idx == 0)
                pos = pos.applyingSearchMove(move)
            }
        }
    }

    private static func makeSafetensorsHeaderData(keys: [String]) -> Data {
        var obj: [String: Any] = [:]
        for k in keys {
            obj[k] = ["dtype": "F32", "shape": [1], "data_offsets": [0, 4]]
        }
        let json = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data("{}".utf8)
        var out = Data()
        var lenLE = UInt64(json.count).littleEndian
        withUnsafeBytes(of: &lenLE) { out.append(contentsOf: $0) }
        out.append(json)
        out.append(contentsOf: [0, 0, 0, 0])
        return out
    }
}

extension NativeChessNNUE1357Tests {
    static func makeSyntheticStockfishWeights(
        version: StockfishNNUEVersion,
        ftDim: Int,
        l2Dim: Int,
        l3Dim: Int,
        seed: UInt64
    ) throws -> StockfishNNUEWeights {
        let dims = StockfishNNUEDimensions(
            ftDim: ftDim, l2Dim: l2Dim, l3Dim: l3Dim, psqtBuckets: 8, layerStacks: 8
        )
        let arch = StockfishNNUEArchitecture(version: version, description: "test-\(ftDim)", dimensions: dims)
        let primary = try makeStockfishPart(dims: dims, seed: seed, psqtScale: 16)
        return try StockfishNNUEWeights(architecture: arch, primary: primary)
    }

    private static func makeSymmetricMirrorStockfishWeights(
        ftDim: Int,
        seed: UInt64
    ) throws -> StockfishNNUEWeights {
        let dims = StockfishNNUEDimensions(
            ftDim: ftDim, l2Dim: 8, l3Dim: 16, psqtBuckets: 8, layerStacks: 8
        )
        let arch = StockfishNNUEArchitecture(version: .sfnnv9, description: "sym", dimensions: dims)
        let part = try makeStockfishPart(dims: dims, seed: seed, psqtScale: 24)
        return try StockfishNNUEWeights(architecture: arch, primary: part)
    }

    private static func makeDualStockfishWeights(
        threshold: Int32,
        seed: UInt64
    ) throws -> StockfishNNUEWeights {
        let bigDims = StockfishNNUEDimensions(ftDim: 64, l2Dim: 16, l3Dim: 32, psqtBuckets: 8, layerStacks: 8)
        let smallDims = StockfishNNUEDimensions(ftDim: 32, l2Dim: 8, l3Dim: 16, psqtBuckets: 8, layerStacks: 8)
        let arch = StockfishNNUEArchitecture(
            version: .sfnnv9, description: "dual", dimensions: bigDims, smallNetThreshold: threshold
        )
        let big = try makeStockfishPart(dims: bigDims, seed: seed, psqtScale: 12)
        let small = try makeStockfishPart(dims: smallDims, seed: seed ^ 0x9E37, psqtScale: 200)
        return try StockfishNNUEWeights(architecture: arch, primary: big, smallNet: small)
    }

    private static func makeStockfishPart(
        dims: StockfishNNUEDimensions,
        seed: UInt64,
        psqtScale: Int32
    ) throws -> StockfishNNUETransformerAndStacks {
        var rng = EnvRNG(seed: seed)
        let ftBiases = (0 ..< dims.ftDim).map { _ in Int16(Int(rng.next() % 21) - 5) }
        let ftWeights = (0 ..< (StockfishNNUEWeights.halfKAFeatureCount * dims.ftDim)).map { _ in
            Int16(Int(rng.next() % 19) - 9)
        }
        let ftPsqt = (0 ..< (StockfishNNUEWeights.halfKAFeatureCount * dims.psqtBuckets)).map { idx in
            let plane = (idx / (dims.psqtBuckets * 64)) % 11
            let sign: Int32 = plane < 5 ? 1 : -1
            return sign * psqtScale
        }
        var stacks: [StockfishNNUELayerStack] = []
        let stackDims = StockfishNNUELayerDimensions(l1Dim: dims.ftDim, l2Dim: dims.l2Dim, l3Dim: dims.l3Dim)
        for _ in 0 ..< dims.layerStacks {
            let fc0Out = dims.l2Dim + 1
            let fc0W = (0 ..< (fc0Out * dims.ftDim)).map { _ in Int8(Int(rng.next() % 9) - 4) }
            let fc0B = (0 ..< fc0Out).map { _ in Int32(Int(rng.next() % 200) - 50) }
            let fc1W = (0 ..< (dims.l3Dim * dims.l2Dim)).map { _ in Int8(Int(rng.next() % 9) - 4) }
            let fc1B = (0 ..< dims.l3Dim).map { _ in Int32(Int(rng.next() % 150) - 40) }
            let fc2W = (0 ..< dims.l3Dim).map { _ in Int8(Int(rng.next() % 11) - 5) }
            stacks.append(try StockfishNNUELayerStack(
                dimensions: stackDims, fc0Weights: fc0W, fc0Biases: fc0B,
                fc1Weights: fc1W, fc1Biases: fc1B,
                fc2: StockfishNNUEFinalLayer(weights: fc2W, bias: 25)
            ))
        }
        return try StockfishNNUETransformerAndStacks(
            ftDim: dims.ftDim, psqtBuckets: dims.psqtBuckets, ftBiases: ftBiases,
            ftWeights: ftWeights, ftPsqtWeights: ftPsqt, stacks: stacks
        )
    }

    private static func makeKingBucketWeights(
        hiddenSize: Int,
        kingBuckets: Int,
        outputBuckets: Int,
        seed: UInt64
    ) -> KingBucketNNUEWeights {
        var rng = EnvRNG(seed: seed)
        let ftB = (0 ..< hiddenSize).map { _ in Int16(Int(rng.next() % 21) - 5) }
        let ftW = (0 ..< (kingBuckets * 768 * hiddenSize)).map { _ in Int16(Int(rng.next() % 17) - 8) }
        let outW = (0 ..< (outputBuckets * hiddenSize * 2)).map { _ in Int16(Int(rng.next() % 15) - 7) }
        let outB = (0 ..< outputBuckets).map { _ in Int32(Int(rng.next() % 200) - 100) }
        return KingBucketNNUEWeights(ftBiases: ftB, ftWeights: ftW, outputWeights: outW, outputBiases: outB)
    }

    private static func makeBerserk(hiddenSize: Int, seed: UInt64) throws -> BerserkNNUENetwork {
        try BerserkNNUENetwork(
            hiddenSize: hiddenSize,
            weights: makeKingBucketWeights(hiddenSize: hiddenSize, kingBuckets: 16, outputBuckets: 8, seed: seed)
        )
    }

    private static func makeKoivisto(hiddenSize: Int, seed: UInt64) throws -> KoivistoNNUENetwork {
        try KoivistoNNUENetwork(
            hiddenSize: hiddenSize,
            weights: makeKingBucketWeights(hiddenSize: hiddenSize, kingBuckets: 16, outputBuckets: 8, seed: seed)
        )
    }

    private static func makeClover(hiddenSize: Int, seed: UInt64) throws -> CloverNNUENetwork {
        try CloverNNUENetwork(
            hiddenSize: hiddenSize,
            weights: makeKingBucketWeights(hiddenSize: hiddenSize, kingBuckets: 16, outputBuckets: 8, seed: seed)
        )
    }
}
