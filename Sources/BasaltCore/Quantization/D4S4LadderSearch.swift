struct D4S4LadderSearch {
    struct MomentSum {
        let dotSum: Double
        let normSqSum: Double
    }

    private struct Shell {
        var dots = SIMD16<Float>(repeating: -.infinity)
        var codes = SIMD16<Int32>.zero
    }

    private var shells: [5 of Shell] = .init(repeating: Shell())

    init(weights: [Float], offset: Int, peak: Float, points: [SIMD4<Float>]) {
        var x = SIMD16<Float>.zero
        var y = x
        var z = x
        var w = x
        for lane in 0 ..< 16 {
            let start = offset + lane * 4
            x[lane] = weights[start] / peak
            y[lane] = weights[start + 1] / peak
            z[lane] = weights[start + 2] / peak
            w[lane] = weights[start + 3] / peak
        }
        var code = 1
        for shellIndex in 0 ..< 5 {
            var shell = Shell()
            let end = Self.ends[shellIndex]
            while code < end {
                let p = points[code]
                let dot = (x * p.x + y * p.y) + (z * p.z + w * p.w)
                let better = dot .> shell.dots
                shell.codes.replace(with: SIMD16(repeating: Int32(code)), where: better)
                shell.dots.replace(with: dot, where: better)
                code += 1
            }
            shells[shellIndex] = shell
        }
    }

    private static let ends = [25, 49, 145, 169, 256]

    func bestLadderChoice(scale: Float, ladder: [Float], peak: Float) -> (index: Int, gain: Float) {
        var bestIndex = 0
        var bestGain: Float = 0
        let invPeak = 1.0 / Double(peak)
        let scaleDouble = Double(scale)
        for index in ladder.indices {
            let step = Float(scaleDouble * Double(ladder[index]) * invPeak)
            let candidate = gain(at: step)
            if candidate > bestGain {
                bestIndex = index
                bestGain = candidate
            }
        }
        return (bestIndex, bestGain)
    }

    func codes(scale: Float, ladder: [Float], peak: Float, index: Int) -> SIMD16<UInt8> {
        let step = Float(Double(scale) * Double(ladder[index]) / Double(peak))
        return codes(at: step)
    }

    func moments(scale: Float, ladder: [Float], peak: Float, index: Int) -> MomentSum {
        let ladderValue = ladder[index]
        let step = Float(Double(scale) * Double(ladderValue) / Double(peak))
        var best = SIMD16<Float>.zero
        var chosenDot = SIMD16<Float>.zero
        var chosenNormSq = SIMD16<Float>.zero
        for i in 0 ..< 5 {
            let score = shells[i].dots - Float(i + 1) * step
            let better = score .> best
            chosenDot.replace(with: shells[i].dots, where: better)
            chosenNormSq.replace(with: SIMD16<Float>(repeating: Float(2 * (i + 1))), where: better)
            best.replace(with: score, where: better)
        }
        let lv = Double(ladderValue)
        return MomentSum(dotSum: lv * Double(chosenDot.sum()), normSqSum: lv * lv * Double(chosenNormSq.sum()))
    }

    private func greater(_ a: SIMD16<Float>, _ b: SIMD16<Float>) -> SIMD16<Float> {
        a.replacing(with: b, where: b .> a)
    }

    private func gain(at step: Float) -> Float {
        let a = greater(shells[0].dots - step, shells[1].dots - 2 * step)
        let b = greater(shells[2].dots - 3 * step, shells[3].dots - 4 * step)
        let c = greater(shells[4].dots - 5 * step, SIMD16<Float>.zero)
        return greater(greater(a, b), c).sum() * step
    }

    private func codes(at step: Float) -> SIMD16<UInt8> {
        var best = SIMD16<Float>.zero
        var result = SIMD16<Int32>.zero
        for i in 0 ..< 5 {
            let score = shells[i].dots - Float(i + 1) * step
            let better = score .> best
            result.replace(with: shells[i].codes, where: better)
            best.replace(with: score, where: better)
        }
        return SIMD16<UInt8>(truncatingIfNeeded: result)
    }
}
