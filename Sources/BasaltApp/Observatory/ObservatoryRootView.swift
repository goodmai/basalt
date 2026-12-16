import BasaltAppCore
import BasaltCore
import SwiftUI

public struct MoESpatialAndRoutingView: View {
    let telemetry: ExpertTelemetry?
    let yaw: Double
    let pitch: Double
    @State private var selectedFrame = 0

    public init(telemetry: ExpertTelemetry?, yaw: Double = 0.65, pitch: Double = 0.45) {
        self.telemetry = telemetry
        self.yaw = yaw
        self.pitch = pitch
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let layers = telemetry?.layers, !layers.isEmpty {
                MoELayerExpertHeatmapView(layers: layers)
            } else {
                Text("No live MoE expert routing telemetry recorded yet.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if let traces = telemetry?.tokenTraces, !traces.isEmpty {
                TokenRoutingRibbonView(traces: traces)
            }
            if let frames = telemetry?.spatialFrames, !frames.isEmpty {
                let idx = min(selectedFrame, frames.count - 1)
                VStack(alignment: .leading, spacing: 6) {
                    Text("MoE-GS Spatial (x, y, z, t) Frame \(frames[idx].step)")
                        .font(.caption.weight(.semibold))
                    Canvas { ctx, size in
                        for v in frames[idx].voxels {
                            let pt = ObservatoryProjection.project3D(x: v.x, y: v.y, z: v.z, yaw: yaw, pitch: pitch, size: size)
                            let rad = max(3.0, min(10.0, 3.0 + v.weight * 6.0))
                            ctx.fill(
                                Path(ellipseIn: CGRect(x: pt.x - rad, y: pt.y - rad, width: rad * 2, height: rad * 2)),
                                with: .color(ObservatoryProjection.expertColor(v.primaryExpert).opacity(0.85))
                            )
                        }
                    }
                    .frame(height: 150)
                    .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 8))
                    if frames.count > 1 {
                        Slider(value: Binding(get: { Double(idx) }, set: { selectedFrame = Int($0.rounded()) }), in: 0 ... Double(frames.count - 1), step: 1)
                    }
                }
            }
        }
    }
}

public struct MoELayerExpertHeatmapView: View {
    let layers: [ExpertLayerRouting]

    public init(layers: [ExpertLayerRouting]) {
        self.layers = layers
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Layer × Expert Load Heatmap (fᵢ = 1.0 balanced)")
                .font(.caption.weight(.semibold))
            ForEach(layers.prefix(8), id: \.layer) { layer in
                HStack(spacing: 4) {
                    Text("L\(layer.layer)")
                        .font(.caption2.monospacedDigit())
                        .frame(width: 28, alignment: .leading)
                    let maxCount = max(1, layer.top.map(\.count).max() ?? 1)
                    ForEach(layer.top.prefix(8), id: \.expert) { item in
                        let loadRatio = Double(item.count) / Double(maxCount)
                        RoundedRectangle(cornerRadius: 3)
                            .fill(ObservatoryProjection.plasmaColor(loadRatio))
                            .frame(width: 22, height: 14)
                            .overlay(
                                Text("\(item.expert)")
                                    .font(.system(size: 8).monospacedDigit())
                                    .foregroundStyle(.white)
                            )
                    }
                    Spacer()
                    Text("\(layer.distinct) exp")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
        }
    }
}

public struct TokenRoutingRibbonView: View {
    let traces: [TokenExpertRoutingTrace]
    @State private var selectedTokenID: Int?

    public init(traces: [TokenExpertRoutingTrace]) {
        self.traces = traces
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Token Routing Ribbon")
                .font(.caption.weight(.semibold))
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(traces.prefix(48)) { trace in
                        Button {
                            selectedTokenID = trace.tokenIndex
                        } label: {
                            Text(trace.token)
                                .font(.caption.monospaced())
                                .padding(.horizontal, 6)
                                .padding(.vertical, 3)
                                .background(ObservatoryProjection.expertColor(trace.primaryExpert).opacity(0.26), in: .rect(cornerRadius: 5))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 5)
                                        .stroke(selectedTokenID == trace.tokenIndex ? Color.primary : Color.clear, lineWidth: 1)
                                )
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            if let picked = traces.first(where: { $0.tokenIndex == selectedTokenID }) ?? traces.first {
                let topAff = picked.affinities.prefix(4).map { String(format: "%.2f", $0) }.joined(separator: ", ")
                Text("Expert #\(picked.primaryExpert) · L\(picked.layer) · Gate affinities [\(topAff)]")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
    }
}

public struct ObservatoryRootView: View {
    let store: ObservatoryStore
    @Environment(\.glassSurfacePolicy) private var policy

    public init(store: ObservatoryStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Picker("Observatory Method", selection: Binding(
                get: { store.state.selectedTab },
                set: { store.send(.selectTab($0)) }
            )) {
                ForEach(ObservatoryTab.allCases) { tab in
                    Text(LocalizedStringKey(tab.title)).tag(tab)
                }
            }
            .labelsHidden()
            .pickerStyle(.segmented)

            if let problem = store.state.problem {
                Text(problem)
                    .font(.caption)
                    .foregroundStyle(.orange)
            }

            rotationControls
            ScrollView {
                content
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
                    .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
            }
        }
        .padding(18)
        .frame(minWidth: 740, minHeight: 540)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear {
            if !store.state.hasLoadedActiveTab && !store.state.isLoading {
                store.send(.refreshActive)
            }
        }
    }

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("Weight Observatory (3D X-Ray)")
                    .font(.title3.weight(.semibold))
                Text("Static weight topology, RMT tail exponents, M-PHATE trajectories, and live MoE routing.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button("Refresh") { store.send(.refreshActive) }
                .adaptiveGlassButton()
        }
    }

    private var rotationControls: some View {
        HStack(spacing: 16) {
            HStack(spacing: 6) {
                Text("Yaw").font(.caption)
                Slider(
                    value: Binding(
                        get: { store.state.rotationYaw },
                        set: { store.send(.setRotation(yaw: $0, pitch: store.state.rotationPitch)) }
                    ),
                    in: -3.14 ... 3.14
                )
            }
            HStack(spacing: 6) {
                Text("Pitch").font(.caption)
                Slider(
                    value: Binding(
                        get: { store.state.rotationPitch },
                        set: { store.send(.setRotation(yaw: store.state.rotationYaw, pitch: $0)) }
                    ),
                    in: -1.4 ... 1.4
                )
            }
        }
        .frame(maxWidth: 420)
    }

    @ViewBuilder
    private var content: some View {
        switch store.state.selectedTab {
        case .lossLandscape:
            if let landscape = store.state.landscape {
                LossLandscapeCanvasView(landscape: landscape, yaw: store.state.rotationYaw, pitch: store.state.rotationPitch)
            } else {
                emptyPlaceholder("Compute filter-normalized 3D loss landscape and Merge Tree.")
            }
        case .tdaMapper:
            if let mapper = store.state.mapper {
                TDAMapperView(mapper: mapper)
            } else {
                emptyPlaceholder("Build reciprocal k-NN TDA Mapper graph and H₀/H₁ persistence barcodes.")
            }
        case .rmtSpectrum:
            if let spectrum = store.state.rmt {
                RMTSpectrumView(spectrum: spectrum)
            } else {
                emptyPlaceholder("Run zero-data Marchenko–Pastur and HTSR power-law α diagnostics.")
            }
        case .trajectory3D:
            if let trajectory = store.state.trajectory {
                Trajectory3DView(
                    trajectory: trajectory,
                    method: store.state.trajectoryMethod,
                    epochIndex: store.state.selectedEpochIndex,
                    yaw: store.state.rotationYaw,
                    pitch: store.state.rotationPitch,
                    onMethod: { store.send(.setTrajectoryMethod($0)) },
                    onEpoch: { store.send(.setEpochIndex($0)) }
                )
            } else {
                emptyPlaceholder("Explore M-PHATE / PCA-3D checkpoint evolution with metric guard.")
            }
        case .outlierCompare:
            if let cmp = store.state.outliers?.migrationComparison {
                OutlierCompare4PanelView(
                    comparison: cmp,
                    alpha: store.state.migrationAlpha,
                    onAlpha: { store.send(.setMigrationAlpha($0)) }
                )
            } else {
                emptyPlaceholder("Compare SmoothQuant / MACaQ outlier flattening across activations and weights.")
            }
        case .moeSpatial:
            MoESpatialAndRoutingView(
                telemetry: store.state.frontier?.experts,
                yaw: store.state.rotationYaw,
                pitch: store.state.rotationPitch
            )
        }
    }

    private func emptyPlaceholder(_ message: LocalizedStringKey) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(message).font(.callout).foregroundStyle(.secondary)
            Button("Analyze Loaded Model") { store.send(.refreshActive) }
                .adaptiveGlassButton(prominent: true)
        }
        .padding(.vertical, 24)
    }
}
