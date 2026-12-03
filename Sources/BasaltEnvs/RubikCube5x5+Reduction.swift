struct Cube5x5Tables: Sendable {
    static let shared = Cube5x5Tables.build()

    let tIndices: [[Int]]
    let xIndices: [[Int]]
    let cIndices: [[Int]]
    let edges: [(wn: (Int, Int), mid: (Int, Int), wp: (Int, Int))]
    let map3to5: [Int]
    let outerMoves: [Int]
    let wideMoves: [Int]
    let fastCenterMacros: [[[Int]]]
    let tFallbackMacros: [[[Int]]]
    let xFallbackMacros: [[[Int]]]
    let edgeMacros: [[Int]]
    let yWides: [(move: Int, delta: Int)]
    let yInserts: [[Int]]
    let edgePermOuter: [Int: [Int]]
    let last2Finishers: [[Int]]
    let wingFlipMacro: [Int]
    let frEdgeIndex: Int
    let blEdgeIndex: Int
    let ufEdgeIndex: Int

    static let stages: [(face: Int, preserved: [Int])] = [
        (2, []), (3, [2]), (4, [2, 3]), (0, [2, 3, 4]), (5, [2, 3, 4, 0]),
    ]

    static func apply5(_ state: [UInt8], seq: [Int]) -> [UInt8] {
        var cur = state
        for move in seq {
            let base = move * 150
            var next = cur
            for i in 0 ..< 150 { next[i] = cur[Int(CubeGeometry.moves5x5[base + i])] }
            cur = next
        }
        return cur
    }

    static func countSolved(_ st: [UInt8], face: Int, table: [[Int]]) -> Int {
        let target = UInt8(face)
        var count = 0
        for idx in table[face] where st[idx] == target { count += 1 }
        return count
    }

    private static func build() -> Cube5x5Tables {
        let s5 = CubeGeometry.stickers5x5
        let (tIdx, xIdx, cIdx) = buildCenterIndices(s5)
        let edges = buildEdges(s5)
        let map3 = buildMap3to5(s5)
        let outer = (0 ..< 36).filter { ($0 % 6) < 3 }
        let wide = (0 ..< 36).filter { ($0 % 6) >= 3 }
        let slices = buildInnerSlices()
        let centerInput = Center5x5Input(cIdx: cIdx, tIdx: tIdx, xIdx: xIdx, outer: outer, wide: wide, slices: slices)
        let fastM = stages.map { buildFastCenterMacros(input: centerInput, face: $0.face, preserved: $0.preserved) }
        let tFb = stages.map { buildTFallback(input: centerInput, face: $0.face, preserved: $0.preserved) }
        let xFb = stages.map { buildXFallback(input: centerInput, face: $0.face, preserved: $0.preserved) }
        let eMacros = buildEdgeMacros(cIdx: cIdx)
        let yW = [(CubeGeometry.obtmAction("Uw") ?? 14, 1), (CubeGeometry.obtmAction("Uw2") ?? 13, 2), (CubeGeometry.obtmAction("Uw'") ?? 12, 3)]
        let yIns = buildYInserts()
        let ePerm = buildEdgePermOuter(edges: edges, outer: outer)
        let fins = buildFinishers()
        let fr = edges.firstIndex { s5[$0.mid.0].position.x > 0 && s5[$0.mid.0].position.z > 0 && s5[$0.mid.0].position.y == 0 } ?? 4
        let bl = edges.firstIndex { s5[$0.mid.0].position.x < 0 && s5[$0.mid.0].position.z < 0 && s5[$0.mid.0].position.y == 0 } ?? 7
        let uf = edges.firstIndex { s5[$0.mid.0].position.y > 0 && s5[$0.mid.0].position.z > 0 && s5[$0.mid.0].position.x == 0 } ?? 2
        return Cube5x5Tables(
            tIndices: tIdx, xIndices: xIdx, cIndices: cIdx, edges: edges, map3to5: map3,
            outerMoves: outer, wideMoves: wide, fastCenterMacros: fastM, tFallbackMacros: tFb, xFallbackMacros: xFb,
            edgeMacros: eMacros, yWides: yW, yInserts: yIns, edgePermOuter: ePerm, last2Finishers: fins,
            wingFlipMacro: CubeGeometry.obtmSequence("Rw2 B2 U2 Lw U2 Rw' U2 Rw U2 F2 Rw F2 Lw' B2 Rw2"),
            frEdgeIndex: fr, blEdgeIndex: bl, ufEdgeIndex: uf)
    }

    private static func buildCenterIndices(_ s5: [CubeGeometry.Sticker]) -> ([[Int]], [[Int]], [[Int]]) {
        var t = [[Int]](repeating: [], count: 6)
        var x = [[Int]](repeating: [], count: 6)
        var c = [[Int]](repeating: [], count: 6)
        for (i, st) in s5.enumerated() {
            for face in 0 ..< 6 {
                let axis = face / 2
                let sign = face % 2 == 0 ? 1 : -1
                if st.normal[axis] == sign && st.position[axis] == sign * 5 {
                    let other = (0 ..< 3).filter { $0 != axis }.map { abs(st.position[$0]) }.sorted()
                    if other == [0, 2] { t[face].append(i); c[face].append(i) }
                    else if other == [2, 2] { x[face].append(i); c[face].append(i) }
                }
            }
        }
        return (t, x, c)
    }

    private static func buildEdges(_ s5: [CubeGeometry.Sticker]) -> [(wn: (Int, Int), mid: (Int, Int), wp: (Int, Int))] {
        var byPos: [SIMD3<Int>: Int] = [:]
        for (i, st) in s5.enumerated() { byPos[st.position] = i }
        var out: [(wn: (Int, Int), mid: (Int, Int), wp: (Int, Int))] = []
        for freeAxis in 0 ..< 3 {
            let a1 = (freeAxis + 1) % 3
            let a2 = (freeAxis + 2) % 3
            for s1 in [1, -1] {
                for s2 in [1, -1] {
                    var trip: [(Int, Int)] = []
                    for t in [-2, 0, 2] {
                        var p1 = SIMD3<Int>.zero; p1[a1] = s1 * 5; p1[a2] = s2 * 4; p1[freeAxis] = t
                        var p2 = SIMD3<Int>.zero; p2[a2] = s2 * 5; p2[a1] = s1 * 4; p2[freeAxis] = t
                        trip.append((byPos[p1] ?? 0, byPos[p2] ?? 0))
                    }
                    out.append((trip[0], trip[1], trip[2]))
                }
            }
        }
        return out
    }

    private static func buildMap3to5(_ s5: [CubeGeometry.Sticker]) -> [Int] {
        var byPos: [SIMD3<Int>: Int] = [:]
        for (i, st) in s5.enumerated() { byPos[st.position] = i }
        return CubeGeometry.stickers3x3.map { st in
            let axis = (0 ..< 3).first { st.normal[$0] != 0 } ?? 0
            var p5 = SIMD3<Int>.zero
            for a in 0 ..< 3 {
                p5[a] = a == axis ? st.position[a] * 5 / 3 : st.position[a] * 2
            }
            return byPos[p5] ?? 0
        }
    }

    private static func buildInnerSlices() -> [(face: Int, turn: Int, seq: [Int], inv: [Int])] {
        var out: [(face: Int, turn: Int, seq: [Int], inv: [Int])] = []
        for f in 0 ..< 6 {
            for t in 0 ..< 3 {
                let seq = [f * 6 + 3 + t, f * 6 + (2 - t)]
                let inv = [f * 6 + t, f * 6 + 3 + (2 - t)]
                out.append((f, t, seq, inv))
            }
        }
        return out
    }
}

extension Cube5x5Tables {
    private struct Center5x5Input {
        let cIdx: [[Int]]
        let tIdx: [[Int]]
        let xIdx: [[Int]]
        let outer: [Int]
        let wide: [Int]
        let slices: [(face: Int, turn: Int, seq: [Int], inv: [Int])]
    }

    private static func buildFastCenterMacros(
        input: Center5x5Input,
        face target: Int,
        preserved: [Int]
    ) -> [[Int]] {
        let solved = (0 ..< 150).map { UInt8($0 / 25) }
        let allC = input.cIdx.flatMap { $0 }
        var seen: [[UInt8]: [Int]] = [:]
        func add(_ seq: [Int]) {
            let res = apply5(solved, seq: seq)
            for f in preserved where countSolved(res, face: f, table: input.cIdx) != 8 { return }
            guard countSolved(res, face: target, table: input.cIdx) < 8 else { return }
            let key = allC.map { res[$0] }
            if let old = seen[key], old.count <= seq.count { return }
            seen[key] = seq
        }
        for m in 0 ..< 36 { add([m]) }
        for w in input.wide {
            let wi = RubikCube5x5.inverse(w)
            for o in input.outer where o / 6 == target { add([w, o, wi]) }
        }
        let tOuters = (0 ..< 3).map { target * 6 + $0 }
        for w in input.wide {
            let wi = RubikCube5x5.inverse(w)
            for o1 in input.outer where o1 / 6 != target {
                for o2 in tOuters {
                    add([w, o1, wi, o2, w, RubikCube5x5.inverse(o1), wi, RubikCube5x5.inverse(o2)])
                }
            }
        }
        return Array(seen.values)
    }

    private static func buildTFallback(
        input: Center5x5Input,
        face target: Int,
        preserved: [Int]
    ) -> [[Int]] {
        let solved = (0 ..< 150).map { UInt8($0 / 25) }
        let allT = input.tIdx.flatMap { $0 }
        var seen: [[UInt8]: [Int]] = [:]
        func add(_ seq: [Int]) {
            let res = apply5(solved, seq: seq)
            for f in preserved where countSolved(res, face: f, table: input.cIdx) != 8 { return }
            guard countSolved(res, face: target, table: input.tIdx) < 4 else { return }
            let key = allT.map { res[$0] }
            if let old = seen[key], old.count <= seq.count { return }
            seen[key] = seq
        }
        for w in input.wide {
            let wi = RubikCube5x5.inverse(w)
            for o in input.outer where o / 6 == target { add([w, o, wi]) }
        }
        let tOuters = (0 ..< 3).map { target * 6 + $0 }
        for s in input.slices where s.face / 2 != target / 2 {
            for o1 in input.outer where o1 / 6 != target {
                for o2 in tOuters {
                    add(s.seq + [o1] + s.inv + [o2] + s.seq + [RubikCube5x5.inverse(o1)] + s.inv + [RubikCube5x5.inverse(o2)])
                }
            }
        }
        return Array(seen.values)
    }

    private static func buildXFallback(
        input: Center5x5Input,
        face target: Int,
        preserved: [Int]
    ) -> [[Int]] {
        let solved = (0 ..< 150).map { UInt8($0 / 25) }
        let allX = input.xIdx.flatMap { $0 }
        var seen: [[UInt8]: [Int]] = [:]
        func add(_ seq: [Int]) {
            let res = apply5(solved, seq: seq)
            for f in 0 ..< 6 where countSolved(res, face: f, table: input.tIdx) != 4 { return }
            for f in preserved where countSolved(res, face: f, table: input.xIdx) != 4 { return }
            guard countSolved(res, face: target, table: input.xIdx) < 4 else { return }
            let key = allX.map { res[$0] }
            if let old = seen[key], old.count <= seq.count { return }
            seen[key] = seq
        }
        let tOuters = [target * 6, target * 6 + 2]
        for s1 in input.slices where s1.face / 2 != target / 2 {
            for s2 in input.slices where s2.face / 2 != target / 2 && (s2.face == (s1.face ^ 1) || s1.turn == 1) {
                for o in tOuters {
                    let oi = RubikCube5x5.inverse(o)
                    add(s1.seq + [o] + s2.seq + [oi] + s1.inv + [o] + s2.inv + [oi])
                }
            }
        }
        return Array(seen.values)
    }
}

extension Cube5x5Tables {
    private static func buildEdgeMacros(cIdx: [[Int]]) -> [[Int]] {
        let solved = (0 ..< 150).map { UInt8($0 / 25) }
        var seen: Set<[UInt8]> = []
        var out: [[Int]] = []
        let flip = CubeGeometry.obtmSequence("R U R' F R' F' R")
        for ax in 0 ..< 3 {
            let wides = (0 ..< 3).map { ax * 12 + 3 + $0 }
            let others = (0 ..< 6).filter { $0 / 2 != ax }
            var qs: [[Int]] = []
            for af in others {
                for at in [0, 2] {
                    let a = af * 6 + at
                    let ai = RubikCube5x5.inverse(a)
                    for bf in [ax * 2, ax * 2 + 1] {
                        for bt in 0 ..< 3 { qs.append([a, bf * 6 + bt, ai]) }
                    }
                }
            }
            if ax == 1 { qs.append(flip) }
            for w in wides {
                let wi = RubikCube5x5.inverse(w)
                for q in qs {
                    let seq = [w] + q + [wi]
                    let res = apply5(solved, seq: seq)
                    if (0 ..< 6).allSatisfy({ countSolved(res, face: $0, table: cIdx) == 8 }) {
                        if seen.insert(res).inserted { out.append(seq) }
                    }
                }
            }
        }
        return out
    }

    private static func buildYInserts() -> [[Int]] {
        var out: [[Int]] = []
        for af in [0, 1, 4, 5] {
            for at in [0, 2] {
                let a = af * 6 + at
                let ai = RubikCube5x5.inverse(a)
                for bf in [2, 3] {
                    for bt in 0 ..< 3 { out.append([a, bf * 6 + bt, ai]) }
                }
            }
        }
        return out
    }

    private static func buildEdgePermOuter(
        edges: [(wn: (Int, Int), mid: (Int, Int), wp: (Int, Int))],
        outer: [Int]
    ) -> [Int: [Int]] {
        var map: [Int: [Int]] = [:]
        for o in outer {
            var arr = [UInt8](repeating: 255, count: 150)
            for (ei, e) in edges.enumerated() {
                arr[e.wn.0] = UInt8(ei); arr[e.wn.1] = UInt8(ei)
                arr[e.mid.0] = UInt8(ei); arr[e.mid.1] = UInt8(ei)
                arr[e.wp.0] = UInt8(ei); arr[e.wp.1] = UInt8(ei)
            }
            let nxt = apply5(arr, seq: [o])
            var dstOf = [Int](repeating: 0, count: 12)
            for (dst, e) in edges.enumerated() { dstOf[Int(nxt[e.mid.0])] = dst }
            map[o] = dstOf
        }
        return map
    }

    private static func buildFinishers() -> [[Int]] {
        let m1 = CubeGeometry.obtmSequence("Uw2 R U R' F R' F' R Uw2")
        let m2 = CubeGeometry.obtmSequence("Dw2 R U R' F R' F' R Dw2")
        let m3 = CubeGeometry.obtmSequence("L2 Uw' R U R' F R' F' R Uw L2")
        let m4 = CubeGeometry.obtmSequence("L2 Dw R U R' F R' F' R Dw' L2")
        let ff = CubeGeometry.obtmSequence("R U R' F R' F' R")
        func inv(_ s: [Int]) -> [Int] { s.reversed().map(RubikCube5x5.inverse) }
        let ops = [m1, m2, m3, m4, ff]
        var list: [[Int]] = []
        for a in ops { list.append(inv(a)) }
        for a in ops { for b in ops { list.append(inv(a + b)) } }
        for a in ops.prefix(4) {
            for b in ops.prefix(4) {
                for c in ops.prefix(4) { list.append(inv(a + b + c)) }
            }
        }
        return list.sorted { $0.count < $1.count }
    }
}

private struct Cube5x5Reducer {
    let tables = Cube5x5Tables.shared
    let setups1: [[Int]]
    let setups2: [[Int]]

    init() {
        setups1 = [[]] + tables.outerMoves.map { [$0] }
        var s2 = setups1
        for o1 in tables.outerMoves {
            for o2 in tables.outerMoves where o1 / 6 < o2 / 6 { s2.append([o1, o2]) }
        }
        setups2 = s2
    }

    func reduceAndSolve(_ cube: RubikCube5x5) throws(CubeSearchError) -> [Int] {
        var st = (0 ..< 150).map { cube.stickers[$0] }
        var path = try solveCenters(&st)
        path += solveEdges(&st)
        let lifted = tables.map3to5.map { st[$0] }
        let cube3 = try RubikCube(stickers: lifted)
        let res3 = try cube3.solveTwoPhase(targetLength: 21)
        path += res3.moves.map { ($0 / 3) * 6 + ($0 % 3) }
        return CubeMoveNormalizer.normalizeOBTM(path)
    }

    private func solveCenters(_ st: inout [UInt8]) throws(CubeSearchError) -> [Int] {
        var path: [Int] = []
        for (stageIdx, stage) in Cube5x5Tables.stages.enumerated() {
            let face = stage.face
            while Cube5x5Tables.countSolved(st, face: face, table: tables.cIndices) < 8 {
                if let step = bestGainStep(st, face: face, table: tables.cIndices, macros: tables.fastCenterMacros[stageIdx], setupsList: [setups1]) {
                    st = Cube5x5Tables.apply5(st, seq: step)
                    path += step
                    continue
                }
                if Cube5x5Tables.countSolved(st, face: face, table: tables.tIndices) < 4,
                   let step = bestGainStep(st, face: face, table: tables.tIndices, macros: tables.tFallbackMacros[stageIdx], setupsList: [setups1, setups2]) {
                    st = Cube5x5Tables.apply5(st, seq: step)
                    path += step
                    continue
                }
                if Cube5x5Tables.countSolved(st, face: face, table: tables.xIndices) < 4,
                   let step = bestGainStep(st, face: face, table: tables.xIndices, macros: tables.xFallbackMacros[stageIdx], setupsList: [setups1, setups2]) {
                    st = Cube5x5Tables.apply5(st, seq: step)
                    path += step
                    continue
                }
                throw .unsolvableState
            }
        }
        return path
    }

    private func bestGainStep(
        _ st: [UInt8],
        face: Int,
        table: [[Int]],
        macros: [[Int]],
        setupsList: [[[Int]]]
    ) -> [Int]? {
        let cur = Cube5x5Tables.countSolved(st, face: face, table: table)
        for setups in setupsList {
            var best: [Int]?
            var bestScore = -1.0
            for pre in setups {
                let sp = pre.isEmpty ? st : Cube5x5Tables.apply5(st, seq: pre)
                for mac in macros {
                    if mac.count == 1 && !pre.isEmpty { continue }
                    let sm = Cube5x5Tables.apply5(sp, seq: mac)
                    let gain = Cube5x5Tables.countSolved(sm, face: face, table: table) - cur
                    if gain > 0 {
                        let cand = pre + mac
                        let score = Double(gain) / Double(cand.count)
                        if score > bestScore { bestScore = score; best = cand }
                    }
                }
            }
            if let best { return best }
        }
        return nil
    }
}

extension Cube5x5Reducer {
    private func solveEdges(_ st: inout [UInt8]) -> [Int] {
        var path = runFreeslice(&st)
        while pairedWings(st) < 24 {
            let unp = unpairedEdgeIndices(st)
            if unp.count == 1 {
                let prep = moveUnpairedTo(unp, target: [tables.ufEdgeIndex])
                let hit = prep + tables.wingFlipMacro
                st = Cube5x5Tables.apply5(st, seq: hit)
                path += hit
                continue
            }
            if unp.count == 2 {
                let hit = finishTwoEdges(st, unpaired: unp)
                if pairedWings(Cube5x5Tables.apply5(st, seq: hit)) > pairedWings(st) {
                    st = Cube5x5Tables.apply5(st, seq: hit)
                    path += hit
                    continue
                }
            }
            guard let step = bestEdgeStep(st, cur: pairedWings(st)) else { break }
            st = Cube5x5Tables.apply5(st, seq: step)
            path += step
        }
        return path
    }

    private func runFreeslice(_ st: inout [UInt8]) -> [Int] {
        var path: [Int] = []
        var uOff = 0
        let udSetups = [[]] + tables.outerMoves.filter { $0 / 12 == 1 }.map { [$0] }
        while pairedWings(st) < 16 {
            let cur = pairedWings(st)
            guard let (chosen, du) = bestFreesliceStep(st, cur: cur, pres: uOff == 0 ? setups1 : udSetups) else { break }
            st = Cube5x5Tables.apply5(st, seq: chosen)
            path += chosen
            uOff = (uOff + du) % 4
        }
        if uOff != 0 {
            let fixName = uOff == 1 ? "Uw'" : (uOff == 2 ? "Uw2" : "Uw")
            if let fix = CubeGeometry.obtmAction(fixName) {
                st = Cube5x5Tables.apply5(st, seq: [fix])
                path.append(fix)
            }
        }
        return path
    }

    private func bestFreesliceStep(_ st: [UInt8], cur: Int, pres: [[Int]]) -> ([Int], Int)? {
        var best: [Int]?
        var bestScore = -1.0
        var bestDu = 0
        for (w, du) in tables.yWides {
            let gain = pairedWings(Cube5x5Tables.apply5(st, seq: [w])) - cur
            if gain > 0 && Double(gain) > bestScore { bestScore = Double(gain); best = [w]; bestDu = du }
        }
        if let best { return (best, bestDu) }
        for pre in pres {
            let sp = pre.isEmpty ? st : Cube5x5Tables.apply5(st, seq: pre)
            for (w, du) in tables.yWides {
                let sw = Cube5x5Tables.apply5(sp, seq: [w])
                let gW = pairedWings(sw) - cur
                if gW > 0, Double(gW) / Double(pre.count + 1) > bestScore {
                    bestScore = Double(gW) / Double(pre.count + 1); best = pre + [w]; bestDu = du
                }
                for ins in tables.yInserts {
                    let gI = pairedWings(Cube5x5Tables.apply5(sw, seq: ins)) - cur
                    let len = pre.count + 1 + ins.count
                    if gI > 0, Double(gI) / Double(len) > bestScore {
                        bestScore = Double(gI) / Double(len); best = pre + [w] + ins; bestDu = du
                    }
                }
            }
        }
        return best.map { ($0, bestDu) }
    }
}

extension Cube5x5Reducer {
    private func bestEdgeStep(_ st: [UInt8], cur: Int) -> [Int]? {
        for setups in [setups1, setups2] {
            var best: [Int]?
            var bestScore = -1.0
            for pre in setups {
                let sp = pre.isEmpty ? st : Cube5x5Tables.apply5(st, seq: pre)
                for mac in tables.edgeMacros {
                    let sm = Cube5x5Tables.apply5(sp, seq: mac)
                    let gain = pairedWings(sm) - cur
                    if gain > 0 {
                        let cand = pre + mac
                        let score = Double(gain) / Double(cand.count)
                        if score > bestScore { bestScore = score; best = cand }
                    }
                }
            }
            if let best { return best }
        }
        return nil
    }

    private func finishTwoEdges(_ st: [UInt8], unpaired: [Int]) -> [Int] {
        let prep = moveUnpairedTo(unpaired, target: [tables.frEdgeIndex, tables.blEdgeIndex])
        let sp = prep.isEmpty ? st : Cube5x5Tables.apply5(st, seq: prep)
        let cur = pairedWings(sp)
        for fin in tables.last2Finishers {
            let next = Cube5x5Tables.apply5(sp, seq: fin)
            if pairedWings(next) == 24 || unpairedEdgeIndices(next).count == 1 { return prep + fin }
        }
        for fin in tables.last2Finishers where pairedWings(Cube5x5Tables.apply5(sp, seq: fin)) > cur {
            return prep + fin
        }
        return prep
    }

    private func moveUnpairedTo(_ unpaired: [Int], target: Set<Int>) -> [Int] {
        let start = unpaired.sorted()
        if Set(start) == target { return [] }
        var queue: [(pair: [Int], seq: [Int])] = [(start, [])]
        var seen: Set<[Int]> = [start]
        var head = 0
        while head < queue.count {
            let item = queue[head]; head += 1
            for o in tables.outerMoves {
                if let last = item.seq.last, o / 6 == last / 6 { continue }
                guard let perm = tables.edgePermOuter[o] else { continue }
                let np = item.pair.map { perm[$0] }.sorted()
                if Set(np) == target { return item.seq + [o] }
                if seen.insert(np).inserted { queue.append((np, item.seq + [o])) }
            }
        }
        return []
    }

    private func pairedWings(_ st: [UInt8]) -> Int {
        var count = 0
        for e in tables.edges {
            if st[e.wn.0] == st[e.mid.0] && st[e.wn.1] == st[e.mid.1] { count += 1 }
            if st[e.wp.0] == st[e.mid.0] && st[e.wp.1] == st[e.mid.1] { count += 1 }
        }
        return count
    }

    private func unpairedEdgeIndices(_ st: [UInt8]) -> [Int] {
        var out: [Int] = []
        for (i, e) in tables.edges.enumerated() {
            let wnOK = st[e.wn.0] == st[e.mid.0] && st[e.wn.1] == st[e.mid.1]
            let wpOK = st[e.wp.0] == st[e.mid.0] && st[e.wp.1] == st[e.mid.1]
            if !(wnOK && wpOK) { out.append(i) }
        }
        return out
    }
}

extension RubikCube5x5 {
    public func solveReduction(maxTotalLength: Int = 140) throws(CubeSearchError) -> CubeSolveResult {
        let clock = ContinuousClock()
        let start = clock.now
        if isSolved {
            return CubeSolveResult(moves: [], isExactOptimal: true, lowerBound: 0, nodesExpanded: 1, elapsedSeconds: 0)
        }
        _ = maxTotalLength
        let reducer = Cube5x5Reducer()
        let moves = try reducer.reduceAndSolve(self)
        var cursor = self
        for m in moves { cursor.apply(m) }
        guard cursor.isSolved else {
            throw .verificationFailed("5x5 reduction did not reach solved state")
        }
        let d = start.duration(to: clock.now)
        let secs = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
        return CubeSolveResult(
            moves: moves, isExactOptimal: false, lowerBound: 0,
            nodesExpanded: moves.count, elapsedSeconds: secs)
    }
}
