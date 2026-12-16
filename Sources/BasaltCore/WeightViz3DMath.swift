import Foundation

public enum EmbeddingFaithfulnessMath: Sendable {
    public static func evaluate(highDim: [[Double]], lowDim: [[Double]], k: Int = 5) -> EmbeddingFaithfulness {
        let n = min(highDim.count, lowDim.count)
        guard n >= 4 else {
            return EmbeddingFaithfulness(trustworthiness: 1.0, continuity: 1.0, stress1: 0.0, faithful: true, warning: nil)
        }
        let kEff = max(1, min(k, n - 2))
        let dHigh = pairwiseDistances(highDim, count: n)
        let dLow = pairwiseDistances(lowDim, count: n)
        let trust = knnFaithfulness(primary: dLow, reference: dHigh, k: kEff)
        let cont = knnFaithfulness(primary: dHigh, reference: dLow, k: kEff)
        let stress = kruskalStress(dHigh: dHigh, dLow: dLow)
        let faithful = trust >= 0.85 && cont >= 0.85
        let warning = faithful ? nil : String(format: "Nonlinear projection collapsed local topology (T=%.3f, C=%.3f < 0.85); prefer PCA-3D or M-PHATE.", trust, cont)
        return EmbeddingFaithfulness(trustworthiness: trust, continuity: cont, stress1: stress, faithful: faithful, warning: warning)
    }

    private static func pairwiseDistances(_ pts: [[Double]], count: Int) -> [[Double]] {
        var mat = Array(repeating: Array(repeating: 0.0, count: count), count: count)
        for i in 0 ..< count {
            for j in (i + 1) ..< count {
                let d = euclidean(pts[i], pts[j])
                mat[i][j] = d
                mat[j][i] = d
            }
        }
        return mat
    }

    private static func euclidean(_ a: [Double], _ b: [Double]) -> Double {
        let len = min(a.count, b.count)
        var s = 0.0
        for idx in 0 ..< len {
            let diff = a[idx] - b[idx]
            s += diff * diff
        }
        return s.squareRoot()
    }

    private static func knnFaithfulness(primary: [[Double]], reference: [[Double]], k: Int) -> Double {
        let n = primary.count
        var penalty = 0.0
        for i in 0 ..< n {
            let pOrder = (0 ..< n).filter { $0 != i }.sorted { primary[i][$0] < primary[i][$1] }
            let rOrder = (0 ..< n).filter { $0 != i }.sorted { reference[i][$0] < reference[i][$1] }
            var rRank = Array(repeating: 0, count: n)
            for (rank, idx) in rOrder.enumerated() { rRank[idx] = rank + 1 }
            let rTop = Set(rOrder.prefix(k))
            for u in pOrder.prefix(k) where !rTop.contains(u) {
                penalty += Double(max(0, rRank[u] - k))
            }
        }
        let denom = Double(n * k * max(1, 2 * n - 3 * k - 1))
        return max(0.0, min(1.0, 1.0 - (2.0 / denom) * penalty))
    }

    private static func kruskalStress(dHigh: [[Double]], dLow: [[Double]]) -> Double {
        let n = dHigh.count
        var num = 0.0
        var den = 0.0
        for i in 0 ..< n {
            for j in (i + 1) ..< n {
                let dh = dHigh[i][j]
                let dl = dLow[i][j]
                num += (dh - dl) * (dh - dl)
                den += dh * dh
            }
        }
        return den > 1e-12 ? (num / den).squareRoot() : 0.0
    }
}

public enum RMTSpectralMath: Sendable {
    public static func analyze(
        eigenvalues: [Double],
        layerName: String,
        layerIndex: Int,
        expertIndex: Int? = nil,
        rows: Int,
        columns: Int
    ) -> RMTLayerDiagnostics {
        let positive = eigenvalues.filter { $0.isFinite && $0 > 1e-12 }.sorted()
        let nEff = max(1, max(rows, columns))
        let mEff = max(1, min(rows, columns))
        let q = Double(nEff) / Double(mEff)
        let meanEig = positive.isEmpty ? 1.0 : positive.reduce(0, +) / Double(positive.count)
        let invSqrtQ = 1.0 / max(1.0, q).squareRoot()
        let mpMinus = meanEig * (1.0 - invSqrtQ) * (1.0 - invSqrtQ)
        let mpPlus = meanEig * (1.0 + invSqrtQ) * (1.0 + invSqrtQ)
        let alpha = hillAlpha(sortedPositive: positive)
        let logDet = positive.reduce(0.0) { $0 + log($1) }
        let phase: HTSRPhase = alpha < 2.0 ? .spinGlass : (alpha <= 3.0 ? .healthyHTSR : .mpBulk)
        let hist = buildESDAndMP(sorted: positive, mpMinus: mpMinus, mpPlus: mpPlus, sigma2: meanEig, q: q)
        return RMTLayerDiagnostics(
            layerName: layerName, layerIndex: layerIndex, expertIndex: expertIndex,
            rows: rows, columns: columns, qRatio: q, mpLambdaMinus: mpMinus, mpLambdaPlus: mpPlus,
            alphaHill: alpha, logDetX: logDet, phase: phase,
            esdBins: hist.bins, esdDensities: hist.esd, mpDensities: hist.mp
        )
    }

    public static func hillAlpha(sortedPositive: [Double]) -> Double {
        guard sortedPositive.count >= 4 else { return 2.5 }
        let kTail = max(3, sortedPositive.count / 4)
        let tail = Array(sortedPositive.suffix(kTail))
        let xMin = max(1e-12, tail[0])
        let sumLog = tail.reduce(0.0) { $0 + log(max(1e-12, $1) / xMin) }
        guard sumLog > 1e-9 else { return 6.0 }
        return min(8.0, max(0.5, 1.0 + Double(kTail) / sumLog))
    }

    private static func buildESDAndMP(
        sorted: [Double], mpMinus: Double, mpPlus: Double, sigma2: Double, q: Double
    ) -> (bins: [Double], esd: [Double], mp: [Double]) {
        let binCount = 16
        let lo = max(1e-6, min(sorted.first ?? mpMinus, mpMinus))
        let hi = max(lo + 1e-4, sorted.last ?? mpPlus)
        let step = (hi - lo) / Double(binCount)
        var counts = Array(repeating: 0.0, count: binCount)
        for v in sorted {
            let idx = min(binCount - 1, max(0, Int((v - lo) / step)))
            counts[idx] += 1.0
        }
        let norm = Double(max(1, sorted.count)) * step
        var bins: [Double] = []
        var esd: [Double] = []
        var mp: [Double] = []
        for i in 0 ..< binCount {
            let lam = lo + (Double(i) + 0.5) * step
            bins.append(lam)
            esd.append(counts[i] / norm)
            if lam > mpMinus && lam < mpPlus {
                let rad = ((mpPlus - lam) * (lam - mpMinus)).squareRoot()
                mp.append((q / (2.0 * .pi * max(1e-9, sigma2) * lam)) * rad)
            } else {
                mp.append(0.0)
            }
        }
        return (bins, esd, mp)
    }
}

public enum MergeTreeMath: Sendable {
    public static func extract(surface: [[Double]], alphas: [Double], betas: [Double]) -> (nodes: [MergeTreeNode], barrier: Double) {
        let rows = surface.count
        guard rows >= 3, let cols = surface.first?.count, cols >= 3 else { return ([], 0.0) }
        var nodes: [MergeTreeNode] = []
        for r in 1 ..< (rows - 1) {
            for c in 1 ..< (cols - 1) {
                let val = surface[r][c]
                let neighbors = [
                    surface[r - 1][c], surface[r + 1][c],
                    surface[r][c - 1], surface[r][c + 1],
                ]
                if neighbors.allSatisfy({ val <= $0 }) {
                    nodes.append(MergeTreeNode(id: nodes.count, alpha: alphas[r], beta: betas[c], value: val, kind: .basin))
                } else if neighbors.allSatisfy({ val >= $0 }) {
                    nodes.append(MergeTreeNode(id: nodes.count, alpha: alphas[r], beta: betas[c], value: val, kind: .peak))
                } else if ((surface[r - 1][c] > val && surface[r + 1][c] > val) && (surface[r][c - 1] < val && surface[r][c + 1] < val))
                    || ((surface[r - 1][c] < val && surface[r + 1][c] < val) && (surface[r][c - 1] > val && surface[r][c + 1] > val)) {
                    nodes.append(MergeTreeNode(id: nodes.count, alpha: alphas[r], beta: betas[c], value: val, kind: .saddle))
                }
            }
        }
        let minBasin = nodes.filter { $0.kind == .basin }.map(\.value).min() ?? surface.flatMap { $0 }.min() ?? 0.0
        let maxSaddle = nodes.filter { $0.kind == .saddle }.map(\.value).max() ?? minBasin
        return (Array(nodes.prefix(24)), max(0.0, maxSaddle - minBasin))
    }
}

public enum TDAMapperMath: Sendable {
    public static func buildMapperAndBarcodes(
        points: [[Double]], kNeighbors: Int, resolution: Int, gain: Double
    ) -> TDAMapperResponse {
        let n = points.count
        guard n >= 4 else {
            return TDAMapperResponse(nodes: [], edges: [], h0Bars: [], h1Bars: [], cyclicScore: 0.0, fragmentationCount: n)
        }
        let centered = meanCenterNormalize(points)
        let (lensX, lensY) = pca2DProject(centered)
        let kEff = min(kNeighbors, max(1, n - 1))
        let densities = knnDensities(centered, k: kEff)
        let (nodes, edges) = coverGraph(lensX: lensX, lensY: lensY, densities: densities, resolution: resolution, gain: gain)
        let h0 = computeH0Barcodes(points: centered)
        let cyclic = computeCyclicScore(edges: edges.count, nodes: nodes.count)
        let h1 = cyclic > 0.05 ? [PersistenceBar(id: 0, dimension: 1, birth: 0.1, death: 0.1 + cyclic, persistence: cyclic)] : []
        return TDAMapperResponse(nodes: nodes, edges: edges, h0Bars: h0, h1Bars: h1, cyclicScore: cyclic, fragmentationCount: h0.count)
    }

    private static func meanCenterNormalize(_ pts: [[Double]]) -> [[Double]] {
        let dims = pts.first?.count ?? 1
        var mean = Array(repeating: 0.0, count: dims)
        for p in pts { for d in 0 ..< min(dims, p.count) { mean[d] += p[d] } }
        for d in 0 ..< dims { mean[d] /= Double(pts.count) }
        return pts.map { p in
            let shifted = (0 ..< dims).map { $0 < p.count ? (p[$0] - mean[$0]) : 0.0 }
            let norm = max(1e-9, shifted.reduce(0.0) { $0 + $1 * $1 }.squareRoot())
            return shifted.map { $0 / norm }
        }
    }

    private static func pca2DProject(_ pts: [[Double]]) -> ([Double], [Double]) {
        let dims = pts.first?.count ?? 2
        let lx = pts.map { p in zip(0 ..< dims, p).reduce(0.0) { $0 + cos(Double($1.0) + 1.0) * $1.1 } }
        let ly = pts.map { p in zip(0 ..< dims, p).reduce(0.0) { $0 + sin(Double($1.0) + 1.0) * $1.1 } }
        return (lx, ly)
    }

    private static func knnDensities(_ pts: [[Double]], k: Int) -> [Double] {
        let n = pts.count
        return (0 ..< n).map { i in
            let dists = (0 ..< n).filter { $0 != i }.map { j in
                zip(pts[i], pts[j]).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }.squareRoot()
            }.sorted()
            let kth = dists[min(k - 1, dists.count - 1)]
            return 1.0 / max(1e-6, kth)
        }
    }

    private static func coverGraph(
        lensX: [Double], lensY: [Double], densities: [Double], resolution: Int, gain: Double
    ) -> ([MapperNode], [MapperEdge]) {
        let minX = lensX.min() ?? 0, maxX = max((lensX.max() ?? 1), minX + 1e-6)
        let minY = lensY.min() ?? 0, maxY = max((lensY.max() ?? 1), minY + 1e-6)
        let stepX = (maxX - minX) / Double(resolution), padX = stepX * gain
        let stepY = (maxY - minY) / Double(resolution), padY = stepY * gain
        var nodes: [MapperNode] = []
        var members: [Set<Int>] = []
        for ix in 0 ..< resolution {
            for iy in 0 ..< resolution {
                let loX = minX + Double(ix) * stepX - padX, hiX = minX + Double(ix + 1) * stepX + padX
                let loY = minY + Double(iy) * stepY - padY, hiY = minY + Double(iy + 1) * stepY + padY
                let hits = lensX.indices.filter { lensX[$0] >= loX && lensX[$0] <= hiX && lensY[$0] >= loY && lensY[$0] <= hiY }
                guard !hits.isEmpty else { continue }
                let mx = hits.map { lensX[$0] }.reduce(0, +) / Double(hits.count)
                let my = hits.map { lensY[$0] }.reduce(0, +) / Double(hits.count)
                let md = hits.map { densities[$0] }.reduce(0, +) / Double(hits.count)
                nodes.append(MapperNode(id: nodes.count, size: hits.count, meanX: mx, meanY: my, phaseAngle: atan2(my, mx), meanDensity: md))
                members.append(Set(hits))
            }
        }
        var edges: [MapperEdge] = []
        for i in 0 ..< nodes.count {
            for j in (i + 1) ..< nodes.count {
                let shared = members[i].intersection(members[j]).count
                if shared > 0 { edges.append(MapperEdge(source: i, target: j, sharedCount: shared)) }
            }
        }
        return (nodes, edges)
    }

    private static func computeH0Barcodes(points: [[Double]]) -> [PersistenceBar] {
        var bars: [PersistenceBar] = []
        let cap = min(16, max(1, points.count - 1))
        for i in 0 ..< cap {
            let d = zip(points[i], points[i + 1]).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }.squareRoot()
            bars.append(PersistenceBar(id: i, dimension: 0, birth: 0.0, death: d, persistence: d))
        }
        return bars.sorted { $0.persistence > $1.persistence }
    }

    private static func computeCyclicScore(edges: Int, nodes: Int) -> Double {
        guard nodes > 0 else { return 0.0 }
        let beta1Approx = max(0, edges - nodes + 1)
        return min(1.0, Double(beta1Approx) / Double(max(1, nodes)))
    }
}

public enum SmoothQuantGridMath: Sendable {
    public static func compare(
        activationGrid: [[Double]],
        weightGrid: [[Double]],
        alpha: Double = 0.5,
        method: String = "smoothquant"
    ) -> OutlierMigrationComparison {
        let rows = activationGrid.count
        let cols = activationGrid.first?.count ?? 0
        guard rows > 0, cols > 0 else {
            return OutlierMigrationComparison(
                method: method, alpha: alpha, rawActGrid: [], smoothedActGrid: [],
                rawWeightGrid: [], scaledWeightGrid: [], peakReductionRatio: 1.0
            )
        }
        let colActMax = (0 ..< cols).map { c in max(1e-6, activationGrid.compactMap { $0.indices.contains(c) ? abs($0[c]) : nil }.max() ?? 1e-6) }
        let colWMax = (0 ..< cols).map { c in max(1e-6, weightGrid.compactMap { $0.indices.contains(c) ? abs($0[c]) : nil }.max() ?? 1e-6) }
        let scales = (0 ..< cols).map { c in
            max(1e-3, pow(colActMax[c], alpha) / pow(colWMax[c], 1.0 - alpha))
        }
        let smoothedAct = activationGrid.map { row in (0 ..< cols).map { c in abs(row[c]) / scales[c] } }
        let scaledW = weightGrid.map { row in (0 ..< cols).map { c in abs(row[min(c, row.count - 1)]) * scales[c] } }
        let rawPeak = activationGrid.flatMap { $0 }.map(abs).max() ?? 1.0
        let smoothPeak = max(1e-6, smoothedAct.flatMap { $0 }.max() ?? 1.0)
        return OutlierMigrationComparison(
            method: method, alpha: alpha, rawActGrid: activationGrid, smoothedActGrid: smoothedAct,
            rawWeightGrid: weightGrid, scaledWeightGrid: scaledW, peakReductionRatio: rawPeak / smoothPeak
        )
    }
}

public enum PCA3DMath: Sendable {
    public static func projectJoint(
        foreground: [[Double]],
        background: [[Double]]
    ) -> (foreground: [[Double]], background: [[Double]]) {
        let allRows = background + foreground
        let dims = max(1, allRows.compactMap(\.count).min() ?? 1)
        guard allRows.count >= 2 else {
            return (
                foreground.map { padOrTrim($0, to: 3) },
                background.map { padOrTrim($0, to: 3) }
            )
        }
        let centeredAll = centerRows(allRows, dims: dims)
        let cov = covarianceMatrix(centeredAll, dims: dims)
        let axes = extractTop3Axes(from: cov, dims: dims)
        let mean = columnMean(allRows, dims: dims)
        return (
            projectRows(foreground, mean: mean, axes: axes, dims: dims),
            projectRows(background, mean: mean, axes: axes, dims: dims)
        )
    }

    private static func padOrTrim(_ row: [Double], to dims: Int) -> [Double] {
        (0 ..< dims).map { row.indices.contains($0) ? row[$0] : 0.0 }
    }

    private static func columnMean(_ rows: [[Double]], dims: Int) -> [Double] {
        let count = Double(max(1, rows.count))
        return (0 ..< dims).map { d in
            rows.reduce(0.0) { $0 + ($1.indices.contains(d) ? $1[d] : 0.0) } / count
        }
    }

    private static func centerRows(_ rows: [[Double]], dims: Int) -> [[Double]] {
        let mean = columnMean(rows, dims: dims)
        return rows.map { row in (0 ..< dims).map { (row.indices.contains($0) ? row[$0] : 0.0) - mean[$0] } }
    }

    private static func covarianceMatrix(_ centered: [[Double]], dims: Int) -> [[Double]] {
        let invN = 1.0 / Double(max(1, centered.count))
        var cov = Array(repeating: Array(repeating: 0.0, count: dims), count: dims)
        for row in centered {
            for i in 0 ..< dims {
                let xi = row[i]
                for j in i ..< dims { cov[i][j] += xi * row[j] }
            }
        }
        for i in 0 ..< dims {
            for j in i ..< dims {
                cov[i][j] *= invN
                cov[j][i] = cov[i][j]
            }
        }
        return cov
    }

    private static func extractTop3Axes(from covariance: [[Double]], dims: Int) -> [[Double]] {
        var mat = covariance
        var axes: [[Double]] = []
        for component in 0 ..< 3 {
            var v = (0 ..< dims).map { d in cos(Double((d + 1) * (component + 1)) * 0.73) }
            orthogonalize(&v, against: axes)
            v = normalizeVector(v, fallbackIndex: component % dims)
            for _ in 0 ..< 30 {
                var next = matVec(mat, v)
                orthogonalize(&next, against: axes)
                v = normalizeVector(next, fallbackIndex: component % dims)
            }
            let av = matVec(mat, v)
            let lambda = max(0.0, dot(v, av))
            for i in 0 ..< dims {
                for j in 0 ..< dims { mat[i][j] -= lambda * v[i] * v[j] }
            }
            axes.append(v)
        }
        return axes
    }

    private static func projectRows(
        _ rows: [[Double]],
        mean: [Double],
        axes: [[Double]],
        dims: Int
    ) -> [[Double]] {
        rows.map { row in
            let centered = (0 ..< dims).map { (row.indices.contains($0) ? row[$0] : 0.0) - mean[$0] }
            return axes.map { dot(centered, $0) }
        }
    }

    private static func orthogonalize(_ v: inout [Double], against basis: [[Double]]) {
        for axis in basis {
            let proj = dot(v, axis)
            for i in v.indices { v[i] -= proj * axis[i] }
        }
    }

    private static func normalizeVector(_ v: [Double], fallbackIndex: Int) -> [Double] {
        let norm = v.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
        guard norm > 1e-12 else {
            var unit = Array(repeating: 0.0, count: v.count)
            if unit.indices.contains(fallbackIndex) { unit[fallbackIndex] = 1.0 }
            return unit
        }
        return v.map { $0 / norm }
    }

    private static func matVec(_ mat: [[Double]], _ v: [Double]) -> [Double] {
        mat.map { row in dot(row, v) }
    }

    private static func dot(_ a: [Double], _ b: [Double]) -> Double {
        zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 }
    }
}
