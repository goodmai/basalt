import BasaltAppCore
import BasaltCore
import Charts
import SwiftUI

enum ObservatoryProjection {
    static func project3D(x: Double, y: Double, z: Double, yaw: Double, pitch: Double, size: CGSize) -> CGPoint {
        let cy = cos(yaw), sy = sin(yaw)
        let cp = cos(pitch), sp = sin(pitch)
        let rx = x * cy - z * sy
        let rz = x * sy + z * cy
        let ry = y * cp - rz * sp
        let depth = rz * cp + y * sp + 3.2
        let scale = min(size.width, size.height) * 0.48 / max(0.6, depth)
        return CGPoint(x: size.width * 0.5 + rx * scale, y: size.height * 0.52 - ry * scale)
    }

    static func plasmaColor(_ t: Double) -> Color {
        let clamped = max(0.0, min(1.0, t))
        return Color(
            red: min(1.0, 0.25 + 0.75 * clamped),
            green: clamped < 0.5 ? clamped * 0.6 : (0.3 + 0.65 * (clamped - 0.5) * 2.0),
            blue: max(0.1, 0.75 - 0.65 * clamped)
        )
    }

    static func expertColor(_ expertIndex: Int) -> Color {
        let palette: [Color] = [.indigo, .teal, .orange, .pink, .mint, .cyan, .purple, .yellow]
        return palette[abs(expertIndex) % palette.count]
    }
}

struct LossLandscapeCanvasView: View {
    let landscape: LossLandscapeResponse
    let yaw: Double
    let pitch: Double

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 12) {
                Text(landscape.tensorName).font(.caption.monospaced()).foregroundStyle(.secondary)
                Spacer()
                Text("Saddle Barrier: \(String(format: "%.4f", landscape.saddleBarrier))")
                    .font(.caption.monospacedDigit())
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.accentColor.opacity(0.16), in: .capsule)
            }
            Canvas { ctx, size in
                drawSurface(ctx: ctx, size: size)
            }
            .frame(minHeight: 240)
            .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
            if !landscape.mergeTree.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(landscape.mergeTree.prefix(8)) { node in
                            Label(
                                "\(node.kind.rawValue) (\(String(format: "%.3f", node.value)))",
                                systemImage: node.kind == .basin ? "arrow.down.to.line" : (node.kind == .saddle ? "point.topleft.down.to.point.bottomright.curvepath" : "arrow.up.to.line")
                            )
                            .font(.caption2.monospacedDigit())
                            .padding(.horizontal, 7)
                            .padding(.vertical, 4)
                            .background(Color.secondary.opacity(0.12), in: .capsule)
                        }
                    }
                }
            }
        }
    }

    private func drawSurface(ctx: GraphicsContext, size: CGSize) {
        let n = landscape.surface.count
        let cols = landscape.surface.map(\.count).min() ?? 0
        guard n >= 2, cols >= 2 else { return }
        let span = max(1e-6, landscape.maxLoss - landscape.minLoss)
        func normPos(_ r: Int, _ c: Int) -> CGPoint {
            let x = (Double(r) / Double(n - 1) - 0.5) * 2.0
            let z = (Double(c) / Double(cols - 1) - 0.5) * 2.0
            let y = ((landscape.surface[r][c] - landscape.minLoss) / span - 0.5) * 1.4
            return ObservatoryProjection.project3D(x: x, y: y, z: z, yaw: yaw, pitch: pitch, size: size)
        }
        for r in 0 ..< (n - 1) {
            for c in 0 ..< (cols - 1) {
                var path = Path()
                path.move(to: normPos(r, c))
                path.addLine(to: normPos(r + 1, c))
                path.addLine(to: normPos(r + 1, c + 1))
                path.addLine(to: normPos(r, c + 1))
                path.closeSubpath()
                let t = (landscape.surface[r][c] - landscape.minLoss) / span
                ctx.fill(path, with: .color(ObservatoryProjection.plasmaColor(t).opacity(0.72)))
                ctx.stroke(path, with: .color(.white.opacity(0.18)), lineWidth: 0.7)
            }
        }
    }
}

struct TDAMapperView: View {
    let mapper: TDAMapperResponse

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Text("Cyclic Score: \(String(format: "%.3f", mapper.cyclicScore))").font(.caption.monospacedDigit())
                Text("Fragments: \(mapper.fragmentationCount)").font(.caption.monospacedDigit())
            }
            Canvas { ctx, size in
                let xs = mapper.nodes.map(\.meanX), ys = mapper.nodes.map(\.meanY)
                let minX = xs.min() ?? -1, spanX = max(1e-5, (xs.max() ?? 1) - minX)
                let minY = ys.min() ?? -1, spanY = max(1e-5, (ys.max() ?? 1) - minY)
                func pos(_ node: MapperNode) -> CGPoint {
                    CGPoint(
                        x: 24 + ((node.meanX - minX) / spanX) * (size.width - 48),
                        y: 24 + ((node.meanY - minY) / spanY) * (size.height - 48)
                    )
                }
                for edge in mapper.edges where mapper.nodes.indices.contains(edge.source) && mapper.nodes.indices.contains(edge.target) {
                    var line = Path()
                    line.move(to: pos(mapper.nodes[edge.source]))
                    line.addLine(to: pos(mapper.nodes[edge.target]))
                    ctx.stroke(line, with: .color(.secondary.opacity(0.45)), lineWidth: 1.5)
                }
                for node in mapper.nodes {
                    let pt = pos(node)
                    let rad = max(5.0, min(14.0, 4.0 + Double(node.size).squareRoot()))
                    let hue = (node.phaseAngle + .pi) / (2.0 * .pi)
                    let rect = CGRect(x: pt.x - rad, y: pt.y - rad, width: rad * 2, height: rad * 2)
                    ctx.fill(Path(ellipseIn: rect), with: .color(Color(hue: hue, saturation: 0.78, brightness: 0.88)))
                }
            }
            .frame(minHeight: 190)
            .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
            if !mapper.h0Bars.isEmpty {
                Text("Persistence Barcodes (H₀ / H₁)").font(.caption.weight(.semibold))
                Chart(mapper.h0Bars + mapper.h1Bars) { bar in
                    BarMark(
                        xStart: .value("Birth", bar.birth),
                        xEnd: .value("Death", bar.death),
                        y: .value("Feature", "H\(bar.dimension)#\(bar.id)")
                    )
                    .foregroundStyle(bar.dimension == 1 ? .orange : .indigo)
                }
                .frame(height: 120)
            }
        }
    }
}

struct RMTSpectrumView: View {
    let spectrum: RMTSpectrumResponse

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Mean Power-Law α: \(String(format: "%.2f", spectrum.meanAlpha))")
                    .font(.caption.monospacedDigit().weight(.semibold))
                Spacer()
                Text(spectrum.zeroDataAudit ? "Zero-Data RMT Audit" : "Empirical")
                    .font(.caption2)
                    .padding(.horizontal, 7).padding(.vertical, 3)
                    .background(Color.green.opacity(0.16), in: .capsule)
            }
            if let first = spectrum.layers.first {
                let count = min(first.esdBins.count, first.esdDensities.count, first.mpDensities.count)
                Chart {
                    ForEach(0 ..< count, id: \.self) { idx in
                        let lam = first.esdBins[idx]
                        BarMark(x: .value("λ", lam), y: .value("ESD", first.esdDensities[idx]))
                            .foregroundStyle(.indigo.opacity(0.7))
                        LineMark(x: .value("λ", lam), y: .value("MP", first.mpDensities[idx]))
                            .foregroundStyle(.orange)
                    }
                }
                .frame(height: 150)
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(spectrum.layers + spectrum.perExpert.prefix(8)) { diag in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(diag.id).font(.caption2.monospaced()).lineLimit(1)
                            Text("α=\(String(format: "%.2f", diag.alphaHill)) · \(diag.phase.rawValue)")
                                .font(.caption2.monospacedDigit().weight(.medium))
                                .foregroundStyle(.secondary)
                        }
                        .padding(8)
                        .background(Color.secondary.opacity(0.1), in: .rect(cornerRadius: 8))
                    }
                }
            }
        }
    }
}

struct Trajectory3DView: View {
    let trajectory: Trajectory3DResponse
    let method: TrajectoryEmbeddingMethod
    let epochIndex: Int
    let yaw: Double
    let pitch: Double
    let onMethod: @MainActor @Sendable (TrajectoryEmbeddingMethod) -> Void
    let onEpoch: @MainActor @Sendable (Int) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Picker("Projection", selection: Binding(get: { method }, set: onMethod)) {
                    ForEach(TrajectoryEmbeddingMethod.allCases) { item in
                        Text(item.rawValue.uppercased()).tag(item)
                    }
                }
                .pickerStyle(.segmented)
                faithfulnessBadge
            }
            if let warning = trajectory.faithfulness.warning {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundColor(Color(red: 1.0, green: 0.65, blue: 0.22))
                    Text(warning)
                        .foregroundColor(Color(red: 1.0, green: 0.65, blue: 0.22))
                }
                .font(.caption)
            }
            if !trajectory.backgroundPoints.isEmpty {
                let bgColor = Color(red: 0.25, green: 0.85, blue: 0.98)
                let fgColor = Color(red: 1.0, green: 0.65, blue: 0.22)
                HStack(spacing: 16) {
                    HStack(spacing: 5) {
                        bgColor.frame(width: 8, height: 8).clipShape(Circle())
                        Text("Shared Layers (\(trajectory.backgroundPoints.count))")
                            .foregroundColor(bgColor)
                    }
                    HStack(spacing: 5) {
                        fgColor.frame(width: 8, height: 8).clipShape(Circle())
                        Text("Active Trajectory (\(trajectory.points.count))")
                            .foregroundColor(fgColor)
                    }
                }
                .font(.caption2.weight(.medium))
            }
            Canvas { ctx, size in
                drawTrajectoryScene(ctx: ctx, size: size)
            }
            .frame(minHeight: 270)
            .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
            if trajectory.points.count > 1 {
                HStack {
                    Text("Epoch Scrub").font(.caption)
                    Slider(
                        value: Binding(get: { Double(epochIndex) }, set: { onEpoch(Int($0.rounded())) }),
                        in: 0 ... Double(trajectory.points.count - 1),
                        step: 1
                    )
                    Text("\(epochIndex + 1)/\(trajectory.points.count)").font(.caption.monospacedDigit())
                }
            }
        }
    }

    private func drawTrajectoryScene(ctx: GraphicsContext, size: CGSize) {
        let all = trajectory.backgroundPoints + trajectory.points
        let (center, scale) = normalizationFrame(all)
        drawAxes(ctx: ctx, size: size)
        let bgProjected = projectPoints(trajectory.backgroundPoints, center: center, scale: scale, size: size)
        drawBackgroundBackbone(ctx: ctx, points: trajectory.backgroundPoints, projected: bgProjected)
        let fgProjected = projectPoints(trajectory.points, center: center, scale: scale, size: size)
        drawForegroundCurve(ctx: ctx, projected: fgProjected)
    }

    private func normalizationFrame(_ pts: [TrajectoryPoint3D]) -> ((x: Double, y: Double, z: Double), Double) {
        guard !pts.isEmpty else { return ((0, 0, 0), 1.0) }
        let n = Double(pts.count)
        let cx = pts.reduce(0.0) { $0 + $1.x } / n
        let cy = pts.reduce(0.0) { $0 + $1.y } / n
        let cz = pts.reduce(0.0) { $0 + $1.z } / n
        let maxR = max(1e-5, pts.map { max(abs($0.x - cx), max(abs($0.y - cy), abs($0.z - cz))) }.max() ?? 1.0)
        return ((cx, cy, cz), 2.1 / maxR)
    }

    private func projectPoints(
        _ pts: [TrajectoryPoint3D],
        center: (x: Double, y: Double, z: Double),
        scale: Double,
        size: CGSize
    ) -> [CGPoint] {
        pts.map {
            ObservatoryProjection.project3D(
                x: ($0.x - center.x) * scale, y: ($0.y - center.y) * scale, z: ($0.z - center.z) * scale,
                yaw: yaw, pitch: pitch, size: size
            )
        }
    }

    private func drawAxes(ctx: GraphicsContext, size: CGSize) {
        let origin = ObservatoryProjection.project3D(x: 0, y: 0, z: 0, yaw: yaw, pitch: pitch, size: size)
        let axes: [(String, Double, Double, Double)] = [("PC1", 2.25, 0, 0), ("PC2", 0, 2.25, 0), ("PC3", 0, 0, 2.25)]
        for (name, x, y, z) in axes {
            let end = ObservatoryProjection.project3D(x: x, y: y, z: z, yaw: yaw, pitch: pitch, size: size)
            var axisPath = Path()
            axisPath.move(to: origin)
            axisPath.addLine(to: end)
            ctx.stroke(axisPath, with: .color(.secondary.opacity(0.28)), style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
            ctx.draw(Text(name).font(.system(size: 9).monospaced()).foregroundStyle(.secondary), at: end)
        }
    }

    private func drawBackgroundBackbone(ctx: GraphicsContext, points: [TrajectoryPoint3D], projected: [CGPoint]) {
        guard !projected.isEmpty else { return }
        for idx in 1 ..< projected.count {
            var seg = Path()
            seg.move(to: projected[idx - 1])
            seg.addLine(to: projected[idx])
            ctx.stroke(seg, with: .color(.cyan.opacity(0.28)), lineWidth: 1.3)
        }
        let step = max(1, projected.count / 5)
        for (idx, pt) in projected.enumerated() {
            ctx.fill(Path(ellipseIn: CGRect(x: pt.x - 3, y: pt.y - 3, width: 6, height: 6)), with: .color(.cyan.opacity(0.45)))
            if idx == 0 || idx == projected.count - 1 || idx.isMultiple(of: step) {
                let lbl = points[idx].label
                ctx.draw(Text(lbl).font(.system(size: 8).monospaced()).foregroundStyle(.cyan.opacity(0.8)), at: CGPoint(x: pt.x + 10, y: pt.y - 6))
            }
        }
    }

    private func drawForegroundCurve(ctx: GraphicsContext, projected: [CGPoint]) {
        for idx in 1 ..< projected.count {
            var seg = Path()
            seg.move(to: projected[idx - 1])
            seg.addLine(to: projected[idx])
            let t = Double(idx) / Double(max(1, projected.count - 1))
            ctx.stroke(seg, with: .color(ObservatoryProjection.plasmaColor(t)), lineWidth: 2.5)
        }
        for (idx, pt) in projected.enumerated() {
            let rad: Double = idx == epochIndex ? 7.5 : 4.2
            let color: Color = idx == epochIndex ? .yellow : ObservatoryProjection.plasmaColor(Double(idx) / Double(max(1, projected.count - 1)))
            ctx.fill(Path(ellipseIn: CGRect(x: pt.x - rad, y: pt.y - rad, width: rad * 2, height: rad * 2)), with: .color(color))
        }
    }

    private var faithfulnessBadge: some View {
        let f = trajectory.faithfulness
        return Text("T=\(String(format: "%.2f", f.trustworthiness)) C=\(String(format: "%.2f", f.continuity)) S=\(String(format: "%.2f", f.stress1))")
            .font(.caption2.monospacedDigit())
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background((f.faithful ? Color.green : Color.red).opacity(0.18), in: .capsule)
    }
}

struct OutlierCompare4PanelView: View {
    let comparison: OutlierMigrationComparison
    let alpha: Double
    let onAlpha: @MainActor @Sendable (Double) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("SmoothQuant / MACaQ α = \(String(format: "%.2f", alpha))").font(.caption.monospacedDigit())
                Slider(value: Binding(get: { alpha }, set: onAlpha), in: 0.0 ... 1.0, step: 0.05)
                Text("Peak Reduction: \(String(format: "%.2fx", comparison.peakReductionRatio))")
                    .font(.caption.monospacedDigit().weight(.semibold))
                    .foregroundStyle(.green)
            }
            Grid(horizontalSpacing: 10, verticalSpacing: 10) {
                GridRow {
                    miniGrid("Raw |X|", grid: comparison.rawActGrid)
                    miniGrid("Smoothed |X̂|", grid: comparison.smoothedActGrid)
                }
                GridRow {
                    miniGrid("Raw |W|", grid: comparison.rawWeightGrid)
                    miniGrid("Scaled |Ŵ|", grid: comparison.scaledWeightGrid)
                }
            }
        }
    }

    private func miniGrid(_ title: LocalizedStringKey, grid: [[Double]]) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption2.weight(.semibold))
            Canvas { ctx, size in
                let rows = grid.count, cols = grid.first?.count ?? 0
                guard rows > 0, cols > 0 else { return }
                let maxVal = max(1e-6, grid.flatMap { $0 }.map(abs).max() ?? 1.0)
                let cw = size.width / CGFloat(cols), ch = size.height / CGFloat(rows)
                for r in 0 ..< rows {
                    for c in 0 ..< min(cols, grid[r].count) {
                        let t = abs(grid[r][c]) / maxVal
                        ctx.fill(
                            Path(CGRect(x: CGFloat(c) * cw, y: CGFloat(r) * ch, width: cw, height: ch)),
                            with: .color(ObservatoryProjection.plasmaColor(t))
                        )
                    }
                }
            }
            .frame(height: 85)
            .clipShape(.rect(cornerRadius: 6))
        }
    }
}
