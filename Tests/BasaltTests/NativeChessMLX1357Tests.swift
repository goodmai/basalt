import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import Testing
import zlib

@Suite("Native In-Process Lc0/Maia Protobuf+MLX, Maia-2 & Searchless Chess (#1357)")
struct NativeChessMLX1357Tests {
    @Test("Lc0ProtobufDecoder decodes gzipped synthetic Residual and Attention nets and rejects corrupt/oversized payloads")
    func protobufDecodeAndGzipBounds() throws {
        let resPB = Lc0ProtobufDecoder.encodeSyntheticResidualTestNet(channels: 8, blocks: 1)
        let resGZ = try gzipCompress(resPB)
        let decodedRes = try Lc0ProtobufDecoder.decode(data: resGZ)
        #expect(decodedRes.residualChannels == 8 && decodedRes.residual.count == 1 && decodedRes.residual[0].se != nil)
        #expect(decodedRes.valueOut == 3)

        let attPB = Lc0ProtobufDecoder.encodeSyntheticAttentionTestNet(dModel: 16, heads: 2, layers: 1)
        let decodedAtt = try Lc0ProtobufDecoder.decode(data: attPB)
        #expect(decodedAtt.encoder.count == 1 && decodedAtt.residualChannels == 16 && !decodedAtt.ipPolQW.isEmpty)

        var badGZ = Data([0x1f, 0x8b, 0x08, 0x00, 0xde, 0xad, 0xbe, 0xef])
        badGZ.append(contentsOf: [0x01, 0x02, 0x03])
        #expect(throws: NativeChessModelError.self) {
            _ = try Lc0ProtobufDecoder.decode(data: badGZ)
        }
    }

    @Test("Lc0BoardEncoder 112-plane startpos and 1858 move indices match reference Lc0 coordinates")
    func boardEncoderAnd1858Indices() throws {
        let pos = Chess()
        let planes = Lc0BoardEncoder.encodePlanesCHW(position: pos)
        #expect(planes.count == 112 * 64)
        #expect(planes[0 * 64 + 12] == 1.0 && planes[6 * 64 + 52] == 1.0)
        #expect(planes[104 * 64] == 1.0 && planes[107 * 64] == 1.0)
        #expect(planes[108 * 64] == 0.0 && planes[111 * 64] == 1.0)
        #expect(Lc0BoardEncoder.index(forUCI: "e2e4") == 322)
        #expect(Lc0BoardEncoder.index(forUCI: "d2d4") == 293)
        #expect(Lc0BoardEncoder.index(forUCI: "c2c4") == 264)
        #expect(Lc0BoardEncoder.index(forUCI: "g1f3") == 159)
        #expect(Lc0BoardEncoder.index(forUCI: "b1a3") == 34)
        #expect(Lc0BoardEncoder.index(forUCI: "b1c3") == 36)
        #expect(Lc0BoardEncoder.index(forUCI: "g1h3") == 161)
    }

    @Test("Lc0MLXNetwork Residual Conv+SE and BT3/BT4 Attention match CPU reference within 1e-4")
    func lc0ResidualAndAttentionParity() throws {
        let resPB = Lc0ProtobufDecoder.encodeSyntheticResidualTestNet(channels: 8, blocks: 2)
        let resNet = try Lc0MLXNetwork(weights: try Lc0ProtobufDecoder.decode(data: resPB), family: .lc0Protobuf)
        let pos1 = Chess()
        var pos2 = pos1
        _ = try pos2.step(try pos1.action(uci: "e2e4"))
        for pos in [pos1, pos2] {
            let gpu = try resNet.evaluate(position: pos)
            let ref = try resNet.evaluateReference(position: pos)
            try assertEvaluationParity(gpu, ref, tolerance: 1e-4)
        }

        let attPB = Lc0ProtobufDecoder.encodeSyntheticAttentionTestNet(dModel: 16, heads: 2, layers: 1)
        let attNet = try Lc0MLXNetwork(weights: try Lc0ProtobufDecoder.decode(data: attPB), family: .lc0Protobuf)
        let attGPU = try attNet.evaluate(position: pos1)
        let attRef = try attNet.evaluateReference(position: pos1)
        try assertEvaluationParity(attGPU, attRef, tolerance: 1e-4)

        let maiaSampleA = try resNet.evaluate(position: pos1, sampling: MaiaSamplingConfig(temperature: 1.35, eloTag: 1500, seed: 42))
        let maiaSampleB = try resNet.evaluate(position: pos1, sampling: MaiaSamplingConfig(temperature: 1.35, eloTag: 1500, seed: 42))
        #expect(maiaSampleA.bestUCI == maiaSampleB.bestUCI)
    }

    @Test("Maia2MLXNetwork loads safetensors, conditions on Elo buckets, and matches CPU reference within 1e-4")
    func maia2ParityAndEloConditioning() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(component: "basalt-1357-maia2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let fileURL = tmpDir.appending(component: "maia2_tiny.safetensors")
        let cfg = Maia2Config(dModel: 16, numHeads: 2, numLayers: 1, ffnDim: 32, eloBuckets: 11, valueOut: 3)
        try Maia2MLXNetwork.saveSyntheticSafetensors(to: fileURL, config: cfg, seed: 19)
        let loaded = try Maia2MLXNetwork(url: fileURL)
        #expect(try NativeChessFormatDetector.detect(at: fileURL) == .maia2)
        let pos = Chess()
        let gpu1100 = try loaded.evaluate(position: pos, selfElo: 1100, oppElo: 1100)
        let ref1100 = try loaded.evaluateReference(position: pos, selfElo: 1100, oppElo: 1100)
        try assertEvaluationParity(gpu1100, ref1100, tolerance: 1e-4)
        let gpu1900 = try loaded.evaluate(position: pos, selfElo: 1900, oppElo: 1900)
        #expect(gpu1100.policyByAction != gpu1900.policyByAction)
    }

    @Test("SearchlessChessMLXNetwork loads safetensors, tokenizes 77-char FEN + actions, and matches CPU reference within 1e-4")
    func searchlessChessParity() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(component: "basalt-1357-searchless-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let fileURL = tmpDir.appending(component: "searchless_tiny.safetensors")
        let cfg = SearchlessChessConfig(dModel: 16, numHeads: 2, numLayers: 1, ffnDim: 32, returnBuckets: 128, policyTemperature: 0.05)
        try SearchlessChessMLXNetwork.saveSyntheticSafetensors(to: fileURL, config: cfg, seed: 23)
        let loaded = try SearchlessChessMLXNetwork(url: fileURL)
        #expect(try NativeChessFormatDetector.detect(at: fileURL) == .searchlessChess)
        let pos = Chess()
        let fenChars = SearchlessChessTokenizer.fixedFEN77(pos.fen)
        #expect(fenChars.count == 77)
        let gpu = try loaded.evaluate(position: pos)
        let ref = try loaded.evaluateReference(position: pos)
        try assertEvaluationParity(gpu, ref, tolerance: 1e-4)
    }

    @Test(
        "Real maia-1900.pb.gz native MLX GPU forward pass matches reference lc0 startpos policy and WDL",
        .enabled(if: FileManager.default.fileExists(atPath: "/Users/alexeiboklag/.basalt/engines/maia-1900.pb.gz"))
    )
    func realMaia1900ParityAgainstLc0() async throws {
        let url = URL(fileURLWithPath: "/Users/alexeiboklag/.basalt/engines/maia-1900.pb.gz")
        #expect(try NativeChessFormatDetector.detect(at: url) == .maia)
        let actor = try NativeChessModelActor.load(from: url)
        let evalRes = try await actor.evaluate(position: Chess())
        await actor.releaseResources()
        #expect(evalRes.family == .maia)
        #expect(evalRes.bestUCI == "e2e4")
        let wdl = try #require(evalRes.wdl)
        #expect(abs(wdl.winMinusLoss - 0.03373) <= 1e-4)
        let pos = Chess()
        let e2e4Prob = try #require(evalRes.policyByAction[try pos.action(uci: "e2e4")])
        let d2d4Prob = try #require(evalRes.policyByAction[try pos.action(uci: "d2d4")])
        #expect(abs(e2e4Prob - 0.5640) <= 1e-3)
        #expect(abs(d2d4Prob - 0.2890) <= 1e-3)
    }

    @Test("NativeChessMoveSelector runs paired ChessSPRTArena match completely in-process")
    func nativeChessSPRTArenaMatch() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(component: "basalt-1357-arena-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let sfURL = tmpDir.appending(component: "sf_tiny.nnue")
        let maiaURL = tmpDir.appending(component: "maia_tiny.pb.gz")
        let tinySF = try NativeChessNNUE1357Tests.makeSyntheticStockfishWeights(version: .sfnnv9, ftDim: 32, l2Dim: 8, l3Dim: 16, seed: 101)
        try tinySF.encodeBinary().write(to: sfURL)
        let maiaPB = Lc0ProtobufDecoder.encodeSyntheticResidualTestNet(channels: 8, blocks: 1)
        try gzipCompress(maiaPB).write(to: maiaURL)

        let actorA = try NativeChessModelActor.load(from: sfURL, options: NativeChessModelOptions(searchDepth: 2))
        let actorB = try NativeChessModelActor.load(from: maiaURL)
        let selA = NativeChessMoveSelector(actor: actorA, defaultMoveTimeMs: 25)
        let selB = NativeChessMoveSelector(actor: actorB, defaultMoveTimeMs: 25)
        var cfg = ChessArenaMatchConfig(engineAName: "native-sf", engineBName: "native-maia", maxBoards: 1)
        cfg.maxPlies = 12
        let report = try await ChessSPRTArena.runMatch(
            engineA: selA, engineB: selB,
            openings: ChessArenaOpeningSeed.defaultOpenings(count: 1, isChess960: false),
            config: cfg
        )
        await selA.releaseResources()
        await selB.releaseResources()
        #expect(report.scoreboard.games.count == 2)
        #expect(report.scoreboard.illegalMovesA == 0 && report.scoreboard.illegalMovesB == 0)
    }
}

extension NativeChessMLX1357Tests {
    private func assertEvaluationParity(
        _ lhs: NativeChessEvaluation,
        _ rhs: NativeChessEvaluation,
        tolerance: Float
    ) throws {
        #expect(lhs.bestUCI == rhs.bestUCI)
        #expect(abs(Int(lhs.scoreCentipawns) - Int(rhs.scoreCentipawns)) <= 2)
        if let lw = lhs.wdl, let rw = rhs.wdl {
            #expect(abs(lw.win - rw.win) <= tolerance)
            #expect(abs(lw.draw - rw.draw) <= tolerance)
            #expect(abs(lw.loss - rw.loss) <= tolerance)
        }
        #expect(lhs.policyByAction.count == rhs.policyByAction.count)
        for (action, lp) in lhs.policyByAction {
            let rp = try #require(rhs.policyByAction[action])
            #expect(abs(lp - rp) <= tolerance)
        }
    }

    private func gzipCompress(_ raw: Data) throws -> Data {
        var stream = z_stream()
        let initStatus = deflateInit2_(&stream, Z_DEFAULT_COMPRESSION, Z_DEFLATED, 16 + MAX_WBITS, 8, Z_DEFAULT_STRATEGY, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size))
        guard initStatus == Z_OK else { throw NativeChessModelError.decompressionFailed("deflateInit2 failed") }
        defer { deflateEnd(&stream) }
        var out = Data(count: max(64, raw.count + 64))
        let outCount = out.count
        var written = 0
        raw.withUnsafeBytes { inPtr in
            out.withUnsafeMutableBytes { outPtr in
                stream.next_in = UnsafeMutablePointer(mutating: inPtr.bindMemory(to: Bytef.self).baseAddress)
                stream.avail_in = uInt(raw.count)
                stream.next_out = outPtr.bindMemory(to: Bytef.self).baseAddress
                stream.avail_out = uInt(outCount)
                deflate(&stream, Z_FINISH)
                written = outCount - Int(stream.avail_out)
            }
        }
        return out.prefix(written)
    }
}
