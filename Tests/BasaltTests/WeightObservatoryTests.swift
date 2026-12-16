import AppKit
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import SwiftUI
import Testing

@Suite("BasaltMac 3D Weight-Space & MoE Routing Observatory (6 Monograph 7 Methods, #1429)", .serialized)
struct WeightObservatoryTests {
    @Test("Pure math engines satisfy RMT MP bounds, SmoothQuant peak reduction, MergeTree saddles, and Faithfulness guard")
    func pureMathInvariants() {
        let diag = RMTSpectralMath.analyze(
            eigenvalues: [0.5, 0.9, 1.4, 2.2, 4.5, 9.0, 18.0, 36.0],
            layerName: "layers.0.mlp.down_proj", layerIndex: 0, rows: 128, columns: 64
        )
        #expect(diag.qRatio == 2.0)
        #expect(diag.mpLambdaMinus >= 0 && diag.mpLambdaPlus > diag.mpLambdaMinus)
        #expect(diag.alphaHill.isFinite && diag.logDetX.isFinite)

        let surface = [
            [3.0, 2.0, 3.0],
            [1.0, 1.5, 1.0],
            [3.0, 2.0, 3.0],
        ]
        let tree = MergeTreeMath.extract(surface: surface, alphas: [-1, 0, 1], betas: [-1, 0, 1])
        #expect(tree.nodes.contains { $0.kind == .saddle })

        let act = [[12.0, 0.2, 0.3, 14.0], [10.0, 0.3, 0.2, 11.0]]
        let wt = [[0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]]
        let cmp = SmoothQuantGridMath.compare(activationGrid: act, weightGrid: wt, alpha: 0.5)
        #expect(cmp.peakReductionRatio > 2.0)

        let cloud = (0 ..< 16).map { i in (0 ..< 8).map { d in cos(Double(i + d) * 0.4) } }
        let collapsed2D = (0 ..< 16).map { i in [Double(i % 2), Double((i / 2) % 2), 0.0] }
        let badFaith = EmbeddingFaithfulnessMath.evaluate(highDim: cloud, lowDim: collapsed2D, k: 4)
        #expect(!badFaith.faithful && badFaith.warning != nil)

        let faithful3D = (0 ..< 16).map { i in [cloud[i][0], cloud[i][1], cloud[i][2]] }
        let okFaith = EmbeddingFaithfulnessMath.evaluate(highDim: cloud, lowDim: faithful3D, k: 4)
        #expect(okFaith.trustworthiness >= 0.0 && okFaith.stress1 >= 0.0)

        let mapper = TDAMapperMath.buildMapperAndBarcodes(points: cloud, kNeighbors: 4, resolution: 4, gain: 0.35)
        #expect(!mapper.nodes.isEmpty && !mapper.h0Bars.isEmpty)

        let bg = (0 ..< 6).map { i in (0 ..< 8).map { d in sin(Double(i + d) * 0.5) } }
        let joint = PCA3DMath.projectJoint(foreground: cloud, background: bg)
        #expect(joint.foreground.count == cloud.count && joint.background.count == bg.count)
        #expect(joint.foreground.allSatisfy { $0.count == 3 && $0.allSatisfy(\.isFinite) })
        #expect(joint.background.allSatisfy { $0.count == 3 && $0.allSatisfy(\.isFinite) })
    }

    @Test("#228 TinyModel engine executes Loss Landscape, TDA Mapper, RMT Spectrum, Trajectory3D, and SmoothQuant compare")
    func tinyModelObservatoryParity() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let landscape = try await engine.runLossLandscape(LossLandscapeRequest(gridSize: 5, radius: 0.2))
        #expect(landscape.surface.count == 5 && landscape.surface[0].count == 5)
        #expect(landscape.minLoss <= landscape.maxLoss && landscape.saddleBarrier >= 0)

        let mapper = try await engine.runTDAMapper(TDAMapperRequest(kNeighbors: 4, resolution: 4, sampleLimit: 24))
        #expect(!mapper.nodes.isEmpty)

        let rmt = try await engine.runRMTSpectrum(RMTSpectrumRequest(includePerExpert: true, maxLayers: 4))
        #expect(!rmt.layers.isEmpty && rmt.zeroDataAudit)

        let mphate = try await engine.runTrajectory3D(Trajectory3DRequest(method: .mphate))
        #expect(!mphate.points.isEmpty && !mphate.backgroundPoints.isEmpty)
        let pca = try await engine.runTrajectory3D(Trajectory3DRequest(method: .pca3d))
        #expect(!pca.points.isEmpty && !pca.backgroundPoints.isEmpty)
        let tsne = try await engine.runTrajectory3D(Trajectory3DRequest(method: .tsne3d))
        #expect(!tsne.faithfulness.faithful || tsne.faithfulness.warning != nil)

        var outlierReq = OutlierProfileRequest(prompts: ["hello world"])
        outlierReq.includeMigrationCompare = true
        outlierReq.migrationAlpha = 0.6
        let outlierReport = try await engine.runOutlierProfile(outlierReq)
        let comparison = try #require(outlierReport.migrationComparison)
        #expect(comparison.peakReductionRatio > 1.0)
    }

    @Test("REST /v1/xray/{loss-landscape,tda-mapper,rmt-spectrum,trajectory-3d} honor --research-tools and roundtrip JSON")
    func restObservatoryEndpointsRoundtrip() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let router = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-qwen3"))
            .withResearchTools(true)
            .makeRouter()
        let app = Application(router: router)
        try await app.test(.router) { client in
            for (path, body) in [
                ("/v1/xray/loss-landscape", "{\"gridSize\":5,\"radius\":0.2}"),
                ("/v1/xray/tda-mapper", "{\"kNeighbors\":4,\"resolution\":4,\"sampleLimit\":16}"),
                ("/v1/xray/rmt-spectrum", "{\"maxLayers\":3}"),
                ("/v1/xray/trajectory-3d", "{\"method\":\"pca3d\"}"),
            ] {
                try await client.execute(uri: path, method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: body)) { res in
                    #expect(res.status == .ok, "\(path) returned \(res.status)")
                }
            }
        }
    }

    @MainActor
    @Test("ObservatoryStore reducer, Monitor heatmap, Inspector ribbon, and Light/Dark SwiftUI rendering work cleanly")
    func reducerAndOffscreenLightDarkRender() async throws {
        var state = ObservatoryState()
        let effects = ObservatoryReducer.reduce(&state, .selectTab(.rmtSpectrum))
        #expect(effects == [.fetchRMT] && state.selectedTab == .rmtSpectrum)

        let dummyRMT = RMTSpectrumResponse(
            layers: [RMTSpectralMath.analyze(eigenvalues: [0.6, 1.2, 2.4, 5.0, 12.0, 24.0], layerName: "layers.0", layerIndex: 0, rows: 64, columns: 32)],
            perExpert: [], meanAlpha: 2.35, zeroDataAudit: true
        )
        _ = ObservatoryReducer.reduce(&state, .loadedRMT(dummyRMT))
        #expect(state.rmt == dummyRMT)

        let store = ObservatoryStore(state, reduce: ObservatoryReducer.reduce) { _ in .none }
        let surface = RMTSpectrumResponse(
            layers: dummyRMT.layers,
            perExpert: [RMTSpectralMath.analyze(eigenvalues: [0.4, 1.0, 3.0, 9.0, 27.0], layerName: "layers.0.moe", layerIndex: 0, expertIndex: 2, rows: 32, columns: 32)],
            meanAlpha: 2.4, zeroDataAudit: true
        )
        store.send(.loadedRMT(surface))
        let view = ObservatoryRootView(store: store)
        let spec = VisualSceneSpec(id: .monitorCompose, width: 820, height: 580, scale: 1)
        for (schemeName, variant) in [("light", TraitVariant.lightStandard), ("dark", TraitVariant.darkStandard)] {
            let rendered = try OffscreenSceneRenderer.render(view, spec: spec, variant: variant)
            #expect(rendered.width == 820 && rendered.height == 580)
            if let outDir = ProcessInfo.processInfo.environment["BASALT_OBSERVATORY_SCREENSHOT_DIR"], !outDir.isEmpty {
                try rendered.png.write(to: URL(fileURLWithPath: outDir).appending(component: "observatory_\(schemeName).png"))
            }
        }
    }
}
