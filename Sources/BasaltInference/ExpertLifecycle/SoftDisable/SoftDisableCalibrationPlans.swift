import Foundation
import MLXLMCommon
import BasaltCore

public struct GRIPPlanRequest: Sendable, Equatable {
    public var overlayID: String
    public var layers: [Int]
    public var disableCount: Int
    public var topK: Int
    public var exclusivityLambda: Double
    public var calibrationConfig: GRIPCalibrationConfig

    public init(
        overlayID: String = UUID().uuidString,
        layers: [Int],
        disableCount: Int,
        topK: Int,
        exclusivityLambda: Double = 1.0,
        calibrationConfig: GRIPCalibrationConfig? = nil
    ) {
        self.overlayID = overlayID
        self.layers = layers
        self.disableCount = disableCount
        self.topK = topK
        self.exclusivityLambda = exclusivityLambda
        self.calibrationConfig = calibrationConfig ?? GRIPCalibrationConfig(topK: topK)
    }
}

public struct MoTEPlanRequest: Sendable, Equatable {
    public var overlayID: String
    public var layers: [Int]
    public var disableCount: Int
    public var topK: Int
    public var exclusivityLambda: Double
    public var calibrationConfig: MoTECalibrationConfig

    public init(
        overlayID: String = UUID().uuidString,
        layers: [Int],
        disableCount: Int,
        topK: Int,
        exclusivityLambda: Double = 1.0,
        calibrationConfig: MoTECalibrationConfig = MoTECalibrationConfig()
    ) {
        self.overlayID = overlayID
        self.layers = layers
        self.disableCount = disableCount
        self.topK = topK
        self.exclusivityLambda = exclusivityLambda
        self.calibrationConfig = calibrationConfig
    }
}

extension SoftDisableCalibrationCollector {
    public static func buildGRIPPlan(
        model: any LanguageModel,
        targetSequences: [[Int]],
        retainSequences: [[Int]],
        request: GRIPPlanRequest
    ) throws(SoftDisableError) -> (plan: SoftDisablePlan, selectedExpertsByLayer: [Int: [Int]]) {
        let targetCal = try collect(model: model, layers: request.layers, tokenSequences: targetSequences)
        let retainCal = try collect(model: model, layers: request.layers, tokenSequences: retainSequences)
        var specs: [SoftDisableLayerSpec] = []
        var selectedByLayer: [Int: [Int]] = [:]
        for layer in Array(Set(request.layers)).sorted() {
            guard let t = targetCal[layer], let r = retainCal[layer] else {
                throw .missingRouterModule(layer: layer)
            }
            let scores = try SoftDisableRoutingMath.scoreSteerMoE(
                targetProbs: t.routerProbabilities,
                retainProbs: r.routerProbabilities,
                exclusivityLambda: request.exclusivityLambda
            )
            let chosen = SoftDisableRoutingMath.selectTopExperts(scores, count: request.disableCount)
            let overlay = try GRIPNullspaceMath.synthesizeOverlay(
                targetHidden: t.hiddenStates,
                retainHidden: r.hiddenStates,
                routerWeight: r.routerWeight,
                targetExperts: chosen,
                config: request.calibrationConfig
            )
            selectedByLayer[layer] = chosen
            specs.append(SoftDisableLayerSpec(
                layerIndex: layer,
                numExperts: r.numExperts,
                topK: request.topK,
                disabledExperts: [],
                mode: .gripGentle(overlay)
            ))
        }
        let plan = try SoftDisablePlan(overlayID: request.overlayID, layers: specs).validated()
        return (plan, selectedByLayer)
    }

    public static func buildMoTEPlan(
        model: any LanguageModel,
        targetSequences: [[Int]],
        retainSequences: [[Int]],
        request: MoTEPlanRequest
    ) throws(SoftDisableError) -> (plan: SoftDisablePlan, selectedExpertsByLayer: [Int: [Int]]) {
        let targetCal = try collect(model: model, layers: request.layers, tokenSequences: targetSequences)
        let retainCal = try collect(model: model, layers: request.layers, tokenSequences: retainSequences)
        var specs: [SoftDisableLayerSpec] = []
        var selectedByLayer: [Int: [Int]] = [:]
        for layer in Array(Set(request.layers)).sorted() {
            guard let t = targetCal[layer], let r = retainCal[layer] else {
                throw .missingRouterModule(layer: layer)
            }
            let scores = try SoftDisableRoutingMath.scoreSteerMoE(
                targetProbs: t.routerProbabilities,
                retainProbs: r.routerProbabilities,
                exclusivityLambda: request.exclusivityLambda
            )
            let chosen = SoftDisableRoutingMath.selectTopExperts(scores, count: request.disableCount)
            let mask = try GRIPNullspaceMath.synthesizeMoTEMask(
                targetHidden: t.hiddenStates,
                retainHidden: r.hiddenStates,
                targetExperts: chosen,
                config: request.calibrationConfig
            )
            selectedByLayer[layer] = chosen
            specs.append(SoftDisableLayerSpec(
                layerIndex: layer,
                numExperts: r.numExperts,
                topK: request.topK,
                disabledExperts: [],
                mode: .moteConditional(mask)
            ))
        }
        let plan = try SoftDisablePlan(overlayID: request.overlayID, layers: specs).validated()
        return (plan, selectedByLayer)
    }
}
