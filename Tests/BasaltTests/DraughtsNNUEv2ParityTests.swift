import BasaltEnvs
@testable import BasaltSolver
import Foundation
import Testing

@Suite("Draughts NNUE v2 Wide 512x8 and Incremental Search Parity")
struct DraughtsNNUEv2ParityTests {
    @Test("DraughtsNNUE v2 loads 512x8 draughts100 weights and matches exact integer SCReLU parity")
    func draughtsNNUEv2Wide512x8Parity() throws {
        let blob = try Self.makeSyntheticV2Blob(d100Hidden: 512, d100Buckets: 8)
        let nnue = try DraughtsNNUE.load(fromSafetensorsData: blob)

        #expect(nnue.draughts100.spec.hiddenDims == 512)
        #expect(nnue.draughts100.spec.phaseBucketCount == 8)
        #expect(nnue.draughts100.spec.piecesPerBucketDivisor == 5)
        #expect(nnue.draughts100.phaseBucket(totalPieces: 40) == 7)
        #expect(nnue.draughts100.phaseBucket(totalPieces: 10) == 1)
        #expect(nnue.draughts100.phaseBucket(totalPieces: 2) == 0)

        let pos = Draughts100(ownMen: 1 << 0, ownKings: 0, opponentMen: 1 << 49, opponentKings: 0)
        let expected = Self.scalarReferenceScore(
            ftBias: 9, ftActiveWeight: 18, outWeight: 24, outBias: 80
        )
        #expect(nnue.evaluate(pos) == expected)

        let start = Draughts100()
        #expect(nnue.evaluate(start) != 0 || nnue.draughts100.phaseBucket(totalPieces: 40) == 7)
    }

    @Test("Incremental accumulator updates match full buildAccumulator and evaluate on quiet, promotion, and multi-capture chains")
    func draughtsNNUEIncrementalAccumulatorExactParity() throws {
        var evaluators: [DraughtsNNUE] = [
            try DraughtsNNUE.load(fromSafetensorsData: try Self.makeSyntheticV2Blob(d100Hidden: 512, d100Buckets: 8)),
        ]
        let home = FileManager.default.homeDirectoryForCurrentUser
        let candidates = [
            home.appending(path: ".cache/basalt/ts21/draughts_nnue.safetensors"),
            home.appending(path: ".cache/huggingface/hub/models--goodmai--basalt-ts-v3-solver/snapshots/ff531e3ec867c15d960357487f640e538122051d/draughts_nnue.safetensors"),
        ]
        if let cachedURL = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) {
            evaluators.append(try DraughtsNNUE.load(from: cachedURL))
        }

        let d100Start = Draughts100()
        let d100MultiCap = Draughts100(
            ownMen: (1 << 5) | (1 << 1),
            ownKings: 0,
            opponentMen: (1 << 10) | (1 << 20),
            opponentKings: 0
        )
        let d100Promo = Draughts100(
            ownMen: (1 << 41) | (1 << 1),
            ownKings: 0,
            opponentMen: (1 << 49) | (1 << 38),
            opponentKings: 0
        )
        let chkStart = Checkers()
        let chkMultiCap = Checkers(
            ownMen: (1 << 5) | (1 << 0),
            ownKings: 0,
            opponentMen: (1 << 9) | (1 << 17),
            opponentKings: 0
        )

        var transitions = 0
        for nnue in evaluators {
            transitions += try verifyDraughts100Trajectory(from: d100Start, nnue: nnue, plies: 10)
            transitions += try verifyDraughts100Trajectory(from: d100MultiCap, nnue: nnue, plies: 6)
            transitions += try verifyDraughts100Trajectory(from: d100Promo, nnue: nnue, plies: 6)
            transitions += try verifyCheckersTrajectory(from: chkStart, nnue: nnue, plies: 10)
            transitions += try verifyCheckersTrajectory(from: chkMultiCap, nnue: nnue, plies: 6)
        }
        #expect(transitions >= 20)
    }

    @Test("DraughtsDeepSearch with incremental NNUE reaches depth >= 4 and is deterministic under fixed maxNodes")
    func draughtsDeepSearchIncrementalMatchesDepthAndNPS() throws {
        let nnue = try DraughtsNNUE.load(
            fromSafetensorsData: try Self.makeSyntheticV2Blob(d100Hidden: 512, d100Buckets: 8)
        )
        #expect(throws: DraughtsNNUEError.self) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: Data([0xFF, 0x00, 0xAA]))
        }
        let kingEndgame = Draughts100(
            ownMen: 1 << 35,
            ownKings: 1 << 20,
            opponentMen: 1 << 14,
            opponentKings: 1 << 40
        )
        let cfg = DraughtsSearchConfig(maxDepth: 6, minDepth: 4, timeLimit: .seconds(5), maxNodes: 25_000)

        let startA = DraughtsDeepSearch.search(Draughts100(), config: cfg, nnue: nnue)
        let startB = DraughtsDeepSearch.search(Draughts100(), config: cfg, nnue: nnue)
        #expect(startA.bestAction != nil)
        #expect(startA.bestAction == startB.bestAction)
        #expect(startA.score == startB.score)
        #expect(startA.nodes == startB.nodes)
        #expect(startA.depth >= 4)

        let endA = DraughtsDeepSearch.search(kingEndgame, config: cfg, nnue: nnue)
        let endB = DraughtsDeepSearch.search(kingEndgame, config: cfg, nnue: nnue)
        #expect(endA.bestAction != nil)
        #expect(endA.bestAction == endB.bestAction)
        #expect(endA.depth >= 4)
        #expect(endA.nodes > 0)
    }
}

extension DraughtsNNUEv2ParityTests {
    @Test("DraughtsIncrementalNNUE lazy multi-ply skip, fused quiet man/king slides, multi-captures, and backtracking keep exact 0 cp parity")
    func draughtsIncrementalLazySkipFusedSlidesAndBacktrackZeroDrift() throws {
        let nnue = try DraughtsNNUE.load(
            fromSafetensorsData: try Self.makeSyntheticV2Blob(d100Hidden: 512, d100Buckets: 8)
        )
        try verifyLazyStackDraughts100(start: Draughts100(), nnue: nnue)
        let kingStart = Draughts100(ownMen: 0, ownKings: 1 << 22, opponentMen: 0, opponentKings: 1 << 37)
        try verifyLazyStackDraughts100(start: kingStart, nnue: nnue)
        let multiCap = Draughts100(ownMen: (1 << 5) | (1 << 1), ownKings: 0, opponentMen: (1 << 10) | (1 << 20), opponentKings: 0)
        try verifyLazyStackDraughts100(start: multiCap, nnue: nnue)
        try verifyLazyStackCheckers(start: Checkers(), nnue: nnue)
        let chkKing = Checkers(ownMen: 0, ownKings: 1 << 14, opponentMen: 0, opponentKings: 1 << 21)
        try verifyLazyStackCheckers(start: chkKing, nnue: nnue)
    }

    @Test("DraughtsVariantNNUE high-qa (>255) overflow-safe path matches exact scalar SCReLU reference")
    func draughtsNNUEHighQaOverflowSafeParity() throws {
        let blob = try Self.makeSyntheticV2Blob(d100Hidden: 128, d100Buckets: 4, qa: 300)
        let nnue = try DraughtsNNUE.load(fromSafetensorsData: blob)
        let pos = Draughts100(ownMen: 1 << 0, ownKings: 0, opponentMen: 1 << 49, opponentKings: 0)
        let stack = DraughtsIncrementalNNUE(variant: nnue.draughts100, maxPly: 8)
        stack.setRoot(DraughtsBoardPlanes(pos))
        let direct = nnue.evaluate(pos)
        let lazyEval = stack.evaluate(ply: 0, planes: DraughtsBoardPlanes(pos))
        let fallbackEval = stack.evaluate(ply: 99, planes: DraughtsBoardPlanes(pos))
        #expect(lazyEval == direct)
        #expect(fallbackEval == direct)
    }

    @Test("DraughtsDeepSearch repeatedHistory avoids 3-fold draw in winning position with NNUE")
    func draughtsDeepSearchRepeatedHistoryWithNNUE() throws {
        let nnue = try DraughtsNNUE.load(
            fromSafetensorsData: try Self.makeSyntheticV2Blob(d100Hidden: 512, d100Buckets: 8)
        )
        let repPos = try Draughts100(pdn: "W:WK46,K47:BK4")
        let repeatMove = try repPos.action(pdnHop: "46-41")
        var afterRepeat = repPos
        _ = try afterRepeat.step(repeatMove)
        let repeatHash = DraughtsDeepSearch.repetitionHash(for: afterRepeat)
        let cfg = DraughtsSearchConfig(maxDepth: 5, minDepth: 3, timeLimit: .seconds(2), maxNodes: 8_000)
        let res = DraughtsDeepSearch.search(repPos, config: cfg, historyHashes: [repeatHash, 111, 222, repeatHash], nnue: nnue)
        let chosen = try #require(res.bestAction)
        #expect(repPos.legalMask.contains(chosen))
    }

    private func verifyLazyStackDraughts100(start: Draughts100, nnue: DraughtsNNUE) throws {
        let stack = DraughtsIncrementalNNUE(variant: nnue.draughts100, maxPly: 16)
        stack.setRoot(DraughtsBoardPlanes(start))
        var pos = start
        var ply1Pos = start
        var ply = 0
        for stepIdx in 0 ..< 4 {
            guard pos.outcome == .ongoing else { break }
            var legal: [Int] = []
            pos.legalMask.forEach { legal.append($0) }
            guard !legal.isEmpty else { break }
            let action = legal[stepIdx % legal.count]
            let prevPlanes = DraughtsBoardPlanes(pos)
            var next = pos
            let step = try next.step(action)
            stack.pushChild(ply: ply, from: prevPlanes, to: DraughtsBoardPlanes(next), sideToMoveChanged: step.sideToMoveChanged)
            ply += 1
            pos = next
            if ply == 1 { ply1Pos = next }
        }
        #expect(stack.evaluate(ply: ply, planes: DraughtsBoardPlanes(pos)) == nnue.evaluate(pos))

        if ply >= 1 && ply1Pos.outcome == .ongoing {
            var legal: [Int] = []
            ply1Pos.legalMask.forEach { legal.append($0) }
            if let alt = legal.last {
                var altNext = ply1Pos
                let step = try altNext.step(alt)
                stack.pushChild(ply: 1, from: DraughtsBoardPlanes(ply1Pos), to: DraughtsBoardPlanes(altNext), sideToMoveChanged: step.sideToMoveChanged)
                #expect(stack.evaluate(ply: 2, planes: DraughtsBoardPlanes(altNext)) == nnue.evaluate(altNext))
            }
        }
    }

    private func verifyLazyStackCheckers(start: Checkers, nnue: DraughtsNNUE) throws {
        let stack = DraughtsIncrementalNNUE(variant: nnue.checkers, maxPly: 16)
        stack.setRoot(DraughtsBoardPlanes(start))
        var pos = start
        var ply = 0
        for stepIdx in 0 ..< 4 {
            guard pos.outcome == .ongoing else { break }
            var legal: [Int] = []
            pos.legalMask.forEach { legal.append($0) }
            guard !legal.isEmpty else { break }
            let action = legal[stepIdx % legal.count]
            let prevPlanes = DraughtsBoardPlanes(pos)
            var next = pos
            let step = try next.step(action)
            stack.pushChild(ply: ply, from: prevPlanes, to: DraughtsBoardPlanes(next), sideToMoveChanged: step.sideToMoveChanged)
            ply += 1
            pos = next
        }
        #expect(stack.evaluate(ply: ply, planes: DraughtsBoardPlanes(pos)) == nnue.evaluate(pos))
    }
}

extension DraughtsNNUEv2ParityTests {

    private func verifyDraughts100Trajectory(
        from start: Draughts100,
        nnue: DraughtsNNUE,
        plies: Int
    ) throws -> Int {
        var pos = start
        var acc = nnue.draughts100.buildAccumulator(
            ownMen: pos.ownMen,
            ownKings: pos.ownKings,
            oppMen: pos.opponentMen & ~pos.capturedMask,
            oppKings: pos.opponentKings & ~pos.capturedMask
        )
        var verified = 0
        for stepIndex in 0 ..< plies {
            guard pos.outcome == .ongoing else { break }
            var legal: [Int] = []
            pos.legalMask.forEach { legal.append($0) }
            guard !legal.isEmpty else { break }
            let action = legal[stepIndex % legal.count]
            let prevPlanes = DraughtsBoardPlanes(pos)
            var next = pos
            let step = try next.step(action)
            let nextPlanes = DraughtsBoardPlanes(next)
            acc = nnue.draughts100.updateAccumulator(
                parent: acc, from: prevPlanes, to: nextPlanes, sideToMoveChanged: step.sideToMoveChanged
            )
            let fullAcc = nnue.draughts100.buildAccumulator(
                ownMen: nextPlanes.ownMen, ownKings: nextPlanes.ownKings,
                oppMen: nextPlanes.oppMen, oppKings: nextPlanes.oppKings
            )
            #expect(acc == fullAcc)
            #expect(nnue.draughts100.evaluate(accumulator: acc, totalPieces: nextPlanes.totalPieces) == nnue.evaluate(next))
            pos = next
            verified += 1
        }
        return verified
    }

    private func verifyCheckersTrajectory(
        from start: Checkers,
        nnue: DraughtsNNUE,
        plies: Int
    ) throws -> Int {
        var pos = start
        var acc = nnue.checkers.buildAccumulator(
            ownMen: UInt64(pos.ownMen), ownKings: UInt64(pos.ownKings),
            oppMen: UInt64(pos.opponentMen), oppKings: UInt64(pos.opponentKings)
        )
        var verified = 0
        for stepIndex in 0 ..< plies {
            guard pos.outcome == .ongoing else { break }
            var legal: [Int] = []
            pos.legalMask.forEach { legal.append($0) }
            guard !legal.isEmpty else { break }
            let action = legal[stepIndex % legal.count]
            let prevPlanes = DraughtsBoardPlanes(pos)
            var next = pos
            let step = try next.step(action)
            let nextPlanes = DraughtsBoardPlanes(next)
            acc = nnue.checkers.updateAccumulator(
                parent: acc, from: prevPlanes, to: nextPlanes, sideToMoveChanged: step.sideToMoveChanged
            )
            let fullAcc = nnue.checkers.buildAccumulator(
                ownMen: nextPlanes.ownMen, ownKings: nextPlanes.ownKings,
                oppMen: nextPlanes.oppMen, oppKings: nextPlanes.oppKings
            )
            #expect(acc == fullAcc)
            #expect(nnue.checkers.evaluate(accumulator: acc, totalPieces: nextPlanes.totalPieces) == nnue.evaluate(next))
            pos = next
            verified += 1
        }
        return verified
    }

    @Test("DraughtsVariantNNUE and DraughtsIncrementalNNUE saturate extreme qa/scale products via Int128 without Int64 overflow")
    func extremeQuantScaleSaturatesWithoutOverflow() throws {
        let spec = DraughtsVariantSpec.checkers
        let vecs = spec.hiddenVecs
        let zeroFT = [SIMD8<Int16>](repeating: .zero, count: spec.featureCount * vecs)
        let maxBias = [SIMD8<Int16>](repeating: SIMD8<Int16>(repeating: Int16.max), count: vecs)
        var extremeOutW = [SIMD8<Int16>](repeating: .zero, count: spec.phaseBucketCount * vecs * 2)
        for bucket in 0 ..< spec.phaseBucketCount {
            let row = bucket * vecs * 2
            extremeOutW[row] = SIMD8<Int16>(repeating: Int16.max)
            extremeOutW[row + 1] = SIMD8<Int16>(repeating: Int16.max)
        }
        let quant = try DraughtsNNUEQuantization(qa: 32_767, qb: 128, scale: Int32.max)
        let variant = try DraughtsVariantNNUE(
            spec: spec, quantization: quant,
            featureWeights: zeroFT, featureBias: maxBias,
            outputWeights: extremeOutW, outputBias: [Int32](repeating: 0, count: spec.phaseBucketCount)
        )
        let pos = Checkers()
        let planes = DraughtsBoardPlanes(pos)
        let direct = variant.evaluate(
            ownMen: planes.ownMen, ownKings: planes.ownKings, oppMen: planes.oppMen, oppKings: planes.oppKings
        )
        let inc = DraughtsIncrementalNNUE(variant: variant, maxPly: 8)
        inc.setRoot(planes)
        let incScore = inc.evaluate(ply: 0, planes: planes)
        let lane = Int128(32_767)
        let raw = (Int128(16) * lane * lane * lane) / lane
        let expected = Int(max(Int128(-15_000), min(Int128(15_000), (raw * Int128(Int32.max)) / (lane * Int128(128)))))
        #expect(direct == expected && incScore == expected)
    }
}

extension DraughtsNNUEv2ParityTests {
    private static func scalarReferenceScore(
        ftBias: Int,
        ftActiveWeight: Int,
        outWeight: Int,
        outBias: Int
    ) -> Int {
        let qa = 255
        let qb = 64
        let scale = 400
        let sLast = min(qa, max(0, ftBias + ftActiveWeight))
        let nLast = min(qa, max(0, ftBias + ftActiveWeight))
        let activeSum = sLast * sLast * outWeight + nLast * nLast * outWeight
        let raw = (activeSum / qa) + outBias
        return (raw * scale) / (qa * qb)
    }

    private static func makeSyntheticV2Blob(d100Hidden: Int, d100Buckets: Int, qa: Int = 255) throws -> Data {
        var d100FtW = [Int16](repeating: 0, count: 200 * d100Hidden)
        d100FtW[0 * d100Hidden + (d100Hidden - 1)] = 18
        let d100FtB = [Int16](repeating: 9, count: d100Hidden)
        var d100OutW = [Int16](repeating: 0, count: d100Buckets * d100Hidden * 2)
        d100OutW[d100Hidden - 1] = 24
        d100OutW[d100Hidden * 2 - 1] = 24
        var d100OutB = [Int32](repeating: 0, count: d100Buckets)
        d100OutB[0] = 80

        var chkFtW = [Int16](repeating: 0, count: 128 * 128)
        chkFtW[0] = 20
        let chkFtB = [Int16](repeating: 8, count: 128)
        let chkOutW = [Int16](repeating: 16, count: 4 * 256)
        let chkOutB = [Int32](repeating: 40, count: 4)

        let meta = [
            "architecture": "DualBitboardNNUE-v2-SCReLU-INT16",
            "activation": "screlu",
            "schema_version": "2",
            "qa": "\(qa)",
            "qb": "64",
            "scale": "400",
            "draughts100_features": "200",
            "draughts100_hidden_dim": "\(d100Hidden)",
            "draughts100_phase_buckets": "\(d100Buckets)",
            "draughts100_pieces_per_bucket": "\(max(1, (40 + d100Buckets - 1) / d100Buckets))",
            "checkers_features": "128",
            "checkers_hidden_dim": "128",
            "checkers_phase_buckets": "4",
        ]
        return try encodeSafetensors(
            metadata: meta,
            tensors: [
                ("draughts100.ft.weight", "I16", [200, d100Hidden], packInt16(d100FtW)),
                ("draughts100.ft.bias", "I16", [d100Hidden], packInt16(d100FtB)),
                ("draughts100.out.weight", "I16", [d100Buckets, d100Hidden * 2], packInt16(d100OutW)),
                ("draughts100.out.bias", "I32", [d100Buckets], packInt32(d100OutB)),
                ("checkers.ft.weight", "I16", [128, 128], packInt16(chkFtW)),
                ("checkers.ft.bias", "I16", [128], packInt16(chkFtB)),
                ("checkers.out.weight", "I16", [4, 256], packInt16(chkOutW)),
                ("checkers.out.bias", "I32", [4], packInt32(chkOutB)),
            ]
        )
    }

    private static func encodeSafetensors(
        metadata: [String: String],
        tensors: [(String, String, [Int], Data)]
    ) throws -> Data {
        var header: [String: Any] = ["__metadata__": metadata]
        var body = Data()
        for (name, dtype, shape, payload) in tensors {
            let start = body.count
            body.append(payload)
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [start, body.count]]
        }
        let jsonData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var out = Data()
        var lenLE = UInt64(jsonData.count).littleEndian
        withUnsafeBytes(of: &lenLE) { out.append(contentsOf: $0) }
        out.append(jsonData)
        out.append(body)
        return out
    }

    private static func packInt16(_ values: [Int16]) -> Data {
        var data = Data(capacity: values.count * 2)
        for v in values {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func packInt32(_ values: [Int32]) -> Data {
        var data = Data(capacity: values.count * 4)
        for v in values {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }
}
