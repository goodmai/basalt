import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class HNetSpatialStage: Module {
    public let config: HNetSpatialConfig

    @ModuleInfo(key: "encoder_norm") public var encoderNorm: RMSNorm
    @ModuleInfo(key: "encoder_proj") public var encoderProj: Linear
    @ModuleInfo(key: "routing_module") public var routingModule: HNetSpatialRoutingModule
    @ModuleInfo(key: "trunk_norm") public var trunkNorm: RMSNorm
    @ModuleInfo(key: "trunk_up") public var trunkUp: Linear
    @ModuleInfo(key: "trunk_down") public var trunkDown: Linear
    @ModuleInfo(key: "dechunk") public var dechunk: HNetSpatialDeChunkLayer
    @ModuleInfo(key: "decoder_norm") public var decoderNorm: RMSNorm
    @ModuleInfo(key: "decoder_proj") public var decoderProj: Linear
    public let chunkLayer = HNetSpatialChunkLayer()

    public init(config: HNetSpatialConfig, innerHiddenMultiplier: Int = 2) throws(BasaltError) {
        let validConfig = try config.validated()
        guard innerHiddenMultiplier >= 1,
              innerHiddenMultiplier <= HNetSpatialConfig.maxInnerHiddenMultiplier else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: innerHiddenMultiplier must be in 1...\(HNetSpatialConfig.maxInnerHiddenMultiplier), got \(innerHiddenMultiplier)"
            )
        }
        let d = validConfig.dModel
        let (inner, overflow) = d.multipliedReportingOverflow(by: innerHiddenMultiplier)
        let (matrixElements, prodOverflow) = d.multipliedReportingOverflow(by: inner)
        guard !overflow, !prodOverflow, inner <= 262_144, matrixElements <= HNetConfiguration.maxLayerMatrixElements else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: trunk matrix \(d)x\(inner) exceeds parameter limit 268435456"
            )
        }
        self.config = validConfig
        self._encoderNorm.wrappedValue = RMSNorm(dimensions: d, eps: 1e-5)
        self._encoderProj.wrappedValue = Linear(d, d, bias: false)
        self._routingModule.wrappedValue = HNetSpatialRoutingModule(config: validConfig)
        self._trunkNorm.wrappedValue = RMSNorm(dimensions: d, eps: 1e-5)
        self._trunkUp.wrappedValue = Linear(d, inner, bias: false)
        self._trunkDown.wrappedValue = Linear(inner, d, bias: false)
        self._dechunk.wrappedValue = HNetSpatialDeChunkLayer(dModel: d)
        self._decoderNorm.wrappedValue = RMSNorm(dimensions: d, eps: 1e-5)
        self._decoderProj.wrappedValue = Linear(d, d, bias: false)
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray,
        forceOriginBoundary: Bool = true
    ) throws(BasaltError) -> HNetSpatialStageOutput {
        _ = try config.validated()
        let topology = try HNetSpatialRoutingModule.inferTopology(for: hiddenStates, expectedDim: config.dModel)
        let encoded = encode(hiddenStates)
        let routing = routingModule.forwardUnchecked(encoded, topology: topology, forceOriginBoundary: forceOriginBoundary)
        let chunked = try chunkLayer(encoded, routing: routing)
        return finishForward(encoded: encoded, routing: routing, chunked: chunked)
    }

    public func selectionPlan(
        for hiddenStates: MLXArray,
        forceOriginBoundary: Bool = true
    ) throws(BasaltError) -> HNetSpatialSelectionPlan {
        _ = try config.validated()
        let topology = try HNetSpatialRoutingModule.inferTopology(for: hiddenStates, expectedDim: config.dModel)
        let encoded = encode(hiddenStates)
        let routing = routingModule.forwardUnchecked(encoded, topology: topology, forceOriginBoundary: forceOriginBoundary)
        let maskInts = routing.hardMask.asType(.int32)
        eval(maskInts)
        let flatMask = maskInts.asArray(Int32.self).map { $0 != 0 }
        return try HNetSpatialCore.buildSelectionPlan(
            hardMask: flatMask,
            batchSize: hiddenStates.dim(0),
            topology: topology
        )
    }

    public func forward(
        _ hiddenStates: MLXArray,
        selectionPlan: HNetSpatialSelectionPlan,
        forceOriginBoundary: Bool = true
    ) throws(BasaltError) -> HNetSpatialStageOutput {
        let topology = try HNetSpatialRoutingModule.inferTopology(for: hiddenStates, expectedDim: config.dModel)
        try selectionPlan.validate(for: topology, batch: hiddenStates.dim(0))
        return forwardUnchecked(hiddenStates, selectionPlan: selectionPlan, forceOriginBoundary: forceOriginBoundary)
    }

    package func forwardUnchecked(
        _ hiddenStates: MLXArray,
        selectionPlan: HNetSpatialSelectionPlan,
        forceOriginBoundary: Bool
    ) -> HNetSpatialStageOutput {
        let encoded = encode(hiddenStates)
        let routing = routingModule.forwardUnchecked(
            encoded,
            topology: selectionPlan.topology,
            forceOriginBoundary: forceOriginBoundary
        )
        let chunked = chunkLayer.applyPlanUnchecked(encoded, routing: routing, plan: selectionPlan)
        return finishForward(encoded: encoded, routing: routing, chunked: chunked)
    }

    private func encode(_ x: MLXArray) -> MLXArray {
        x + encoderProj(silu(encoderNorm(x)))
    }

    private func finishForward(
        encoded: MLXArray,
        routing: HNetSpatialRoutingOutput,
        chunked: HNetSpatialChunkedSequence
    ) -> HNetSpatialStageOutput {
        let trunkOut: MLXArray
        if chunked.selectedCount > 0 {
            let h = chunked.selectedHidden
            trunkOut = h + trunkDown(silu(trunkUp(trunkNorm(h))))
        } else {
            trunkOut = MLXArray.zeros([encoded.dim(0), 0, config.dModel], dtype: encoded.dtype)
        }
        let dechunked = dechunk.forwardUnchecked(
            chunkOutputs: trunkOut,
            chunked: chunked,
            routing: routing,
            residual: encoded
        )
        let decoded = dechunked + decoderProj(silu(decoderNorm(dechunked)))
        return HNetSpatialStageOutput(output: decoded, routing: routing, chunked: chunked)
    }
}

public enum HNetSpatialTrainer {
    public static func trainingStep(
        stage: HNetSpatialStage,
        optimizer: some Optimizer,
        inputs: MLXArray,
        targets: MLXArray,
        forceOriginBoundary: Bool = true
    ) throws(BasaltError) -> HNetSpatialTrainStepResult {
        _ = try stage.config.validated()
        let topology = try HNetSpatialRoutingModule.inferTopology(for: inputs, expectedDim: stage.config.dModel)
        guard inputs.shape == targets.shape else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: input shape \(inputs.shape) does not match target shape \(targets.shape)"
            )
        }
        let plan = try stage.selectionPlan(for: inputs, forceOriginBoundary: forceOriginBoundary)
        let ratioWeight = Float(stage.config.ratioLossWeight)
        let stepFn = valueAndGrad(model: stage) { model, arrays -> [MLXArray] in
            let out = model.forwardUnchecked(arrays[0], selectionPlan: plan, forceOriginBoundary: forceOriginBoundary)
            let taskLoss = mean(square(out.output.asType(.float32) - arrays[1].asType(.float32)))
            let ratioLoss = out.routing.ratioLoss.asType(.float32)
            let totalLoss = taskLoss + MLXArray(ratioWeight) * ratioLoss
            return [
                totalLoss,
                stopGradient(taskLoss),
                stopGradient(ratioLoss),
                stopGradient(out.routing.boundaryFraction.asType(.float32)),
            ]
        }
        let (values, grads) = stepFn(stage, [inputs, targets])
        let flatGrads = grads.flattened()
        eval(values + flatGrads.map(\.1))
        let scalars = (
            total: values[0].item(Float.self),
            task: values[1].item(Float.self),
            ratio: values[2].item(Float.self),
            boundary: values[3].item(Float.self)
        )
        try ensureFinite(scalars: scalars, flatGrads: flatGrads, topology: topology)
        optimizer.update(model: stage, gradients: grads)
        eval(stage, optimizer)
        return HNetSpatialTrainStepResult(
            totalLoss: scalars.total,
            taskLoss: scalars.task,
            ratioLoss: scalars.ratio,
            boundaryFraction: scalars.boundary,
            selectedCount: plan.maxSelected
        )
    }

    private static func ensureFinite(
        scalars: (total: Float, task: Float, ratio: Float, boundary: Float),
        flatGrads: [(String, MLXArray)],
        topology: HNetSpatialTopology
    ) throws(BasaltError) {
        guard scalars.total.isFinite, scalars.task.isFinite, scalars.ratio.isFinite else {
            throw BasaltError.inferenceError(
                "hnet_spatial: non-finite loss (\(scalars.total)) for topology \(topology.spatialShape); skipping update"
            )
        }
        for (key, grad) in flatGrads {
            guard isFinite(grad).all().item(Bool.self) else {
                throw BasaltError.inferenceError("hnet_spatial: non-finite gradient for \(key); skipping update")
            }
        }
    }
}
