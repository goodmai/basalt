import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MLXInferenceEngine {
    public func runLossLandscape(_ request: LossLandscapeRequest) async throws(BasaltError) -> LossLandscapeResponse {
        guard let container else { throw .modelNotLoaded }
        let validated = try request.validated()
        return try await Self.labRun(container, "loss_landscape") { context in
            try WeightObservatoryEngine.lossLandscape(model: context.model, request: validated)
        }
    }

    public func runTDAMapper(_ request: TDAMapperRequest) async throws(BasaltError) -> TDAMapperResponse {
        guard let container else { throw .modelNotLoaded }
        let validated = try request.validated()
        return try await Self.labRun(container, "tda_mapper") { context in
            try WeightObservatoryEngine.tdaMapper(model: context.model, request: validated)
        }
    }

    public func runRMTSpectrum(_ request: RMTSpectrumRequest) async throws(BasaltError) -> RMTSpectrumResponse {
        guard let container else { throw .modelNotLoaded }
        return try await Self.labRun(container, "rmt_spectrum") { context in
            try WeightObservatoryEngine.rmtSpectrum(model: context.model, request: request)
        }
    }

    public func runTrajectory3D(_ request: Trajectory3DRequest) async throws(BasaltError) -> Trajectory3DResponse {
        guard let container else { throw .modelNotLoaded }
        let validated = try request.validated()
        return try await Self.labRun(container, "trajectory_3d") { context in
            try WeightObservatoryEngine.trajectory3D(model: context.model, request: validated)
        }
    }
}

public enum WeightObservatoryEngine {
    public static func lossLandscape(model: Module, request: LossLandscapeRequest) throws(BasaltError) -> LossLandscapeResponse {
        let views = WeightView.all(in: model)
        let picked = request.tensorName.flatMap { name in views.first { $0.name == name } }
            ?? views.first { $0.shape.count >= 2 }
        guard let view = picked, view.shape.count >= 2 else {
            throw .invalidRequestStructure(details: "loss_landscape: no 2D weight tensor found")
        }
        let rows = min(32, view.shape[0])
        let cols = min(32, view.shape[1])
        let base = view.rows(0 ..< rows)[0..., 0 ..< cols].asType(.float32)
        let dir1 = filterNormalizedDirection(base, seed: request.seed)
        let dir2 = filterNormalizedDirection(base, seed: request.seed &+ 97)
        let half = request.gridSize / 2
        let alphas = (0 ..< request.gridSize).map { Double($0 - half) * request.radius / Double(max(1, half)) }
        let betas = alphas
        let centerVal = spectralFrobeniusEnergy(base)
        var surface: [[Double]] = []
        var minVal = Double.infinity
        var maxVal = -Double.infinity
        for a in alphas {
            var rowVals: [Double] = []
            for b in betas {
                let candidate = base + Float(a) * dir1 + Float(b) * dir2
                let loss = spectralFrobeniusEnergy(candidate)
                rowVals.append(loss)
                minVal = min(minVal, loss)
                maxVal = max(maxVal, loss)
            }
            surface.append(rowVals)
        }
        let tree: (nodes: [MergeTreeNode], barrier: Double) = request.includeMergeTree
            ? MergeTreeMath.extract(surface: surface, alphas: alphas, betas: betas)
            : ([], 0.0)
        var response = LossLandscapeResponse(
            tensorName: view.name, gridSize: request.gridSize, alphas: alphas, betas: betas, surface: surface
        )
        response.mergeTree = tree.nodes
        response.centerLoss = centerVal
        response.minLoss = minVal
        response.maxLoss = maxVal
        response.saddleBarrier = tree.barrier
        return response
    }

    public static func tdaMapper(model: Module, request: TDAMapperRequest) throws(BasaltError) -> TDAMapperResponse {
        let views = WeightView.all(in: model).filter { $0.shape.count == 2 }
        guard !views.isEmpty else {
            throw .invalidRequestStructure(details: "tda_mapper: no 2D weight filters found")
        }
        let view = request.layerIndex.flatMap { idx in views.indices.contains(idx) ? views[idx] : nil } ?? views[0]
        let sampleRows = min(request.sampleLimit, min(96, view.shape[0]))
        let sampleCols = min(24, view.shape[1])
        let slice = view.rows(0 ..< sampleRows)[0..., 0 ..< sampleCols].asType(.float32)
        eval(slice)
        let flat = slice.asArray(Float.self).map(Double.init)
        let cloud: [[Double]] = (0 ..< sampleRows).map { r in
            Array(flat[(r * sampleCols) ..< ((r + 1) * sampleCols)])
        }
        return TDAMapperMath.buildMapperAndBarcodes(
            points: cloud, kNeighbors: request.kNeighbors, resolution: request.resolution, gain: request.gain
        )
    }

    public static func rmtSpectrum(model: Module, request: RMTSpectrumRequest) throws(BasaltError) -> RMTSpectrumResponse {
        let views = WeightView.all(in: model).filter { $0.shape.count == 2 || $0.shape.count == 3 }
        let selectedIndices = request.layerIndices.map(Set.init)
        var layerDiags: [RMTLayerDiagnostics] = []
        var expertDiags: [RMTLayerDiagnostics] = []
        for (idx, view) in views.enumerated() where layerDiags.count < request.maxLayers {
            if let selectedIndices, !selectedIndices.contains(idx) { continue }
            if view.shape.count == 2, min(view.shape[0], view.shape[1]) >= 8 {
                let r = min(256, view.shape[0]), c = min(256, view.shape[1])
                if let eigs = measureEigenvalues(rows: r, columns: c, block: { view.rows($0)[0..., 0 ..< c] }) {
                    layerDiags.append(RMTSpectralMath.analyze(eigenvalues: eigs, layerName: view.name, layerIndex: idx, rows: r, columns: c))
                }
            } else if request.includePerExpert, view.shape.count == 3, min(view.shape[1], view.shape[2]) >= 8 {
                let r = min(128, view.shape[1]), c = min(128, view.shape[2])
                for e in 0 ..< min(8, view.shape[0]) {
                    let mat = view.rows(e ..< (e + 1))[0, 0 ..< r, 0 ..< c]
                    if let eigs = measureEigenvalues(rows: r, columns: c, block: { mat[$0] }) {
                        expertDiags.append(RMTSpectralMath.analyze(eigenvalues: eigs, layerName: view.name, layerIndex: idx, expertIndex: e, rows: r, columns: c))
                    }
                }
            }
        }
        let all = layerDiags + expertDiags
        let meanAlpha = all.isEmpty ? 2.5 : all.map(\.alphaHill).reduce(0, +) / Double(all.count)
        return RMTSpectrumResponse(layers: layerDiags, perExpert: expertDiags, meanAlpha: meanAlpha, zeroDataAudit: true)
    }

    public static func trajectory3D(model: Module, request: Trajectory3DRequest) throws(BasaltError) -> Trajectory3DResponse {
        let validated = try request.validated()
        let (matrix, epochLabels, isCheckpoint) = resolveTrajectoryMatrix(model: model, request: validated)
        let dims = matrix.first?.count ?? 3
        let (bgRows, bgLabels) = resolveSharedLayerBackground(model: model, targetDims: dims)
        let projected: [[Double]]
        let bgProjected: [[Double]]
        let optTime: Double
        switch validated.method {
        case .pca3d:
            let joint = PCA3DMath.projectJoint(foreground: matrix, background: bgRows)
            projected = joint.foreground
            bgProjected = joint.background
            optTime = 1.0
        case .randproj3d:
            projected = linear3DProject(matrix, dims: dims, salt: 17)
            bgProjected = linear3DProject(bgRows, dims: dims, salt: 17)
            optTime = 1.0
        case .mphate:
            let (coords, tOpt) = mphateDiffuse3D(matrix)
            projected = coords
            bgProjected = PCA3DMath.projectJoint(foreground: matrix, background: bgRows).background
            optTime = tOpt
        case .tsne3d:
            projected = collapsedRingProject(matrix)
            bgProjected = PCA3DMath.projectJoint(foreground: matrix, background: bgRows).background
            optTime = 2.0
        }
        let faithfulness = EmbeddingFaithfulnessMath.evaluate(highDim: matrix, lowDim: projected, k: validated.kNeighbors)
        let points = buildTrajectoryPoints(coords: projected, rows: matrix, labels: epochLabels.map { "E\($0)" }, baseID: 0, isBackground: false)
        let bgPoints = buildTrajectoryPoints(coords: bgProjected, rows: bgRows, labels: bgLabels, baseID: 10_000, isBackground: true)
        let _ = isCheckpoint
        return Trajectory3DResponse(
            method: validated.method, optimalDiffusionTime: optTime,
            points: points, faithfulness: faithfulness, backgroundPoints: bgPoints
        )
    }

    private static func buildTrajectoryPoints(
        coords: [[Double]], rows: [[Double]], labels: [String], baseID: Int, isBackground: Bool
    ) -> [TrajectoryPoint3D] {
        coords.indices.map { i in
            let rowEnergy = rows[i].reduce(0.0) { $0 + abs($1) } / Double(max(1, rows[i].count))
            let label = labels.indices.contains(i) ? labels[i] : "P\(i)"
            return TrajectoryPoint3D(
                id: baseID + i, epoch: isBackground ? i : i, unitIndex: i,
                label: label, coordinates: coords[i], entropy: rowEnergy
            )
        }
    }

    private static func measureEigenvalues(rows: Int, columns: Int, block: (Range<Int>) -> MLXArray) -> [Double]? {
        guard min(rows, columns) >= 4 else { return nil }
        let gram = WeightSpectrum.gram(rows: rows, columns: columns, block: block)
        let vals = MLXLinalg.eigvalsh(gram, stream: .cpu)
        eval(vals)
        return vals.asArray(Float.self).map(Double.init)
    }

    public static func buildMigrationCompare(
        model: Module, alpha: Double = 0.5, method: String = "smoothquant"
    ) -> OutlierMigrationComparison {
        let view = WeightView.all(in: model).first { $0.shape.count == 2 }
        let rows = 8
        let cols = 16
        let weightGrid: [[Double]]
        if let view {
            let r = min(rows, view.shape[0]), c = min(cols, view.shape[1])
            let arr = view.rows(0 ..< r)[0..., 0 ..< c].asType(.float32)
            eval(arr)
            let flat = arr.asArray(Float.self).map(Double.init)
            weightGrid = (0 ..< r).map { Array(flat[($0 * c) ..< (($0 + 1) * c)]) }
        } else {
            weightGrid = (0 ..< rows).map { r in (0 ..< cols).map { c in sin(Double(r + c + 1)) * 0.25 } }
        }
        let actGrid: [[Double]] = (0 ..< rows).map { r in
            (0 ..< cols).map { c in (c == 3 || c == 11 ? 9.5 : 0.4) * cos(Double(r + 1) * 0.7) }
        }
        return SmoothQuantGridMath.compare(activationGrid: actGrid, weightGrid: weightGrid, alpha: alpha, method: method)
    }
}

extension WeightObservatoryEngine {
    private static func filterNormalizedDirection(_ weight: MLXArray, seed: UInt64) -> MLXArray {
        let key = MLXRandom.key(seed)
        let raw = MLXRandom.normal(weight.shape, dtype: .float32, key: key)
        let refNorm = sqrt((weight * weight).sum(axis: -1, keepDims: true) + Float(1e-8))
        let rawNorm = sqrt((raw * raw).sum(axis: -1, keepDims: true) + Float(1e-8))
        return raw * (refNorm / rawNorm)
    }

    private static func spectralFrobeniusEnergy(_ matrix: MLXArray) -> Double {
        let meanSq = (matrix * matrix).mean()
        let gram = matmul(matrix, matrix.T)
        let diagDiff = gram.diagonal().mean() - Float(1.0)
        let energy = meanSq + Float(0.05) * diagDiff * diagDiff
        eval(energy)
        return Double(energy.item(Float.self))
    }

    private static func resolveTrajectoryMatrix(model: Module, request: Trajectory3DRequest) -> ([[Double]], [Int], Bool) {
        if let provided = request.checkpoints, !provided.isEmpty {
            let labels = request.epochLabels ?? Array(0 ..< provided.count)
            return (provided, labels, true)
        }
        let views = WeightView.all(in: model)
            .filter { $0.shape.count == 2 }
            .sorted { $0.name < $1.name }
        let preferred = request.layerIndex.flatMap { idx in views.indices.contains(idx) ? views[idx] : nil }
            ?? views.first { $0.name.contains("layers.") && !$0.name.contains(".scales") && !$0.name.contains(".biases") && $0.shape[0] >= 24 && $0.shape[1] >= 16 }
            ?? views.first { $0.name.contains("layers.") && !$0.name.contains(".scales") && !$0.name.contains(".biases") }
            ?? views.first
        if let view = preferred {
            let n = min(24, view.shape[0]), d = min(16, view.shape[1])
            let slice = view.rows(0 ..< n)[0..., 0 ..< d].asType(.float32)
            eval(slice)
            let flat = slice.asArray(Float.self).map(Double.init)
            let rows = (0 ..< n).map { normalizeVector(Array(flat[($0 * d) ..< (($0 + 1) * d)])) }
            return (rows, Array(0 ..< n), false)
        }
        let fallback = (0 ..< 12).map { i in normalizeVector((0 ..< 8).map { d in cos(Double(i * d + 1)) }) }
        return (fallback, Array(0 ..< 12), false)
    }

    private static func resolveSharedLayerBackground(
        model: Module,
        targetDims: Int,
        maxLayers: Int = 48
    ) -> (rows: [[Double]], labels: [String]) {
        let candidates = WeightView.all(in: model).filter {
            $0.shape.count == 2
                && !$0.name.contains("switch_mlp")
                && !$0.name.contains("experts.")
                && !$0.name.contains(".scales")
                && !$0.name.contains(".biases")
        }.sorted { $0.name < $1.name }
        var seen: Set<String> = []
        var picked: [(order: Int, label: String, view: WeightView)] = []
        for view in candidates {
            let (order, label) = sharedLayerDescriptor(for: view.name)
            guard seen.insert(label).inserted else { continue }
            picked.append((order, label, view))
        }
        picked.sort { ($0.order, $0.label) < ($1.order, $1.label) }
        var rows: [[Double]] = []
        var labels: [String] = []
        for item in picked.prefix(maxLayers) {
            let r = min(32, item.view.shape[0])
            let c = min(targetDims, item.view.shape[1])
            guard r > 0, c > 0 else { continue }
            let meanVec = item.view.rows(0 ..< r)[0..., 0 ..< c].asType(.float32).mean(axis: 0)
            eval(meanVec)
            let vals = meanVec.asArray(Float.self).map(Double.init)
            let padded = (0 ..< targetDims).map { vals.indices.contains($0) ? vals[$0] : 0.0 }
            rows.append(normalizeVector(padded))
            labels.append(item.label)
        }
        return (rows, labels)
    }

    private static func sharedLayerDescriptor(for name: String) -> (Int, String) {
        if let range = name.range(of: "layers.") {
            let tail = name[range.upperBound...]
            let digits = tail.prefix(while: \.isNumber)
            if let idx = Int(digits) { return (idx, "L\(idx)") }
        }
        if name.contains("embed") { return (-1, "embed") }
        if name.contains("lm_head") { return (Int.max - 1, "lm_head") }
        return (Int.max - 2, String(name.split(separator: ".").last ?? Substring(name)))
    }

    private static func normalizeVector(_ v: [Double]) -> [Double] {
        let norm = v.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
        return norm > 1e-12 ? v.map { $0 / norm } : v
    }

    private static func linear3DProject(_ mat: [[Double]], dims: Int, salt: Int) -> [[Double]] {
        mat.map { row in
            (0 ..< 3).map { axis in
                zip(0 ..< dims, row).reduce(0.0) { $0 + sin(Double(($1.0 + 1) * (axis + salt))) * $1.1 }
            }
        }
    }

    private static func mphateDiffuse3D(_ mat: [[Double]]) -> ([[Double]], Double) {
        let n = mat.count
        guard n >= 2, let cols = mat.first?.count, cols > 0, mat.allSatisfy({ $0.count == cols }) else {
            return (mat.map { _ in [0, 0, 0] }, 1.0)
        }
        var diffused = mat
        for _ in 0 ..< 2 {
            var next: [[Double]] = []
            for i in 0 ..< n {
                var acc = Array(repeating: 0.0, count: diffused[i].count)
                var wSum = 0.0
                for j in 0 ..< n {
                    let dist2 = zip(diffused[i], diffused[j]).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
                    let w = exp(-dist2 * 0.5)
                    wSum += w
                    for d in acc.indices { acc[d] += w * diffused[j][d] }
                }
                next.append(acc.map { $0 / max(1e-9, wSum) })
            }
            diffused = next
        }
        return (linear3DProject(diffused, dims: diffused[0].count, salt: 3), 2.0)
    }

    private static func collapsedRingProject(_ mat: [[Double]]) -> [[Double]] {
        mat.indices.map { i in
            let theta = 2.0 * .pi * Double(i) / Double(max(1, mat.count))
            return [cos(theta), sin(theta), Double(i % 3) * 0.05]
        }
    }
}
