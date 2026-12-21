import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("H-Net 2D/3D spatial value core and ratio-loss reference (#1592)")
struct HNetSpatialCoreTests {
    @Test("Value core enforces checked grid overflow, positive bounds, and config validation before allocation")
    func topologyOverflowAndConfigValidation() throws {
        #expect(try HNetSpatialTopology.grid2D(height: 8, width: 16).validatedElementCount() == 128)
        #expect(try HNetSpatialTopology.grid3D(frames: 4, height: 8, width: 8).validatedElementCount() == 256)

        let invalidTopologies: [HNetSpatialTopology] = [
            .grid2D(height: 0, width: 8),
            .grid2D(height: -2, width: 4),
            .grid3D(frames: 0, height: 4, width: 4),
            .grid2D(height: 8192, width: 4096),
            .grid2D(height: Int.max, width: 2),
            .grid3D(frames: Int.max, height: 2, width: 2),
        ]
        for bad in invalidTopologies {
            #expect(throws: BasaltError.self) {
                _ = try bad.validatedElementCount()
            }
        }

        let badConfigs: [HNetSpatialConfig] = [
            HNetSpatialConfig(dModel: 0),
            HNetSpatialConfig(dModel: 8, targetSpatialRatio: 1.0),
            HNetSpatialConfig(dModel: 8, targetTemporalRatio: .nan),
            HNetSpatialConfig(dModel: 8, boundaryThreshold: 0.0),
            HNetSpatialConfig(dModel: 8, boundaryThreshold: 1.0),
            HNetSpatialConfig(dModel: 8, ratioLossWeight: -0.1),
        ]
        for cfg in badConfigs {
            #expect(throws: BasaltError.self) {
                _ = try cfg.validated()
            }
        }

        #expect(throws: BasaltError.self) {
            _ = try HNetSpatialCore.buildSelectionPlan(
                hardMask: [true, false],
                batchSize: 0,
                topology: .grid2D(height: 1, width: 2)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HNetSpatialCore.buildSelectionPlan(
                hardMask: [true],
                batchSize: 1,
                topology: .grid2D(height: 8192, width: 4096)
            )
        }
    }

    @Test("Ratio-Loss reaches exact global minimum 1.0 at F = G = 1/N across anisotropic target ratios")
    func ratioLossMinimumAtTargetRatio() {
        for n in [2.0, 4.0, 6.0, 8.0] {
            let opt = HNetSpatialCore.ratioLoss(boundaryFraction: 1.0 / n, meanProbability: 1.0 / n, targetRatio: n)
            #expect(abs(opt - 1.0) < 1e-12)
            let high = HNetSpatialCore.ratioLoss(boundaryFraction: 1.0, meanProbability: 1.0, targetRatio: n)
            let low = HNetSpatialCore.ratioLoss(boundaryFraction: 0.0, meanProbability: 0.0, targetRatio: n)
            #expect(high > opt)
            #expect(low > opt)
        }
    }
}

@Suite("H-Net 2D/3D spatial-temporal routing parity and content adaptivity (#1592)", .serialized)
struct HNetSpatialChunkingTests {

    @Test("MLX 2D routing matches HNetSpatialCore CPU reference within 1e-4 for separable and raster modes", arguments: HNetSpatialAxisOrder.allCases)
    func routing2DParityWithCPUReference(axisOrder: HNetSpatialAxisOrder) throws {
        let height = 4
        let width = 5
        let dim = 8
        let topology = HNetSpatialTopology.grid2D(height: height, width: width)
        let config = HNetSpatialConfig(dModel: dim, targetSpatialRatio: 4.0, axisOrder: axisOrder)
        let router = HNetSpatialRoutingModule(config: config)
        let eye = MLXArray.eye(dim, dtype: .float32)
        try router.update(
            parameters: ModuleParameters.unflattened(["q_proj.weight": eye, "k_proj.weight": eye]),
            verify: .all
        )

        let input = MLXRandom.normal([1, height, width, dim], dtype: .float32, key: MLXRandom.key(15921))
        let routing = try router(input, forceOriginBoundary: true)
        eval(routing.boundaryProbabilities, routing.hardMask, routing.ratioLoss, routing.boundaryFraction)

        let raw = input.asArray(Float.self)
        let ref = try HNetSpatialCore.computeSpatialRouting(
            queries: raw,
            keys: raw,
            topology: topology,
            config: config,
            forceOriginBoundary: true
        )

        #expect(routing.boundaryProbabilities.shape == [1, height * width])
        #expect(routing.hardMask.shape == [1, height * width])
        let actualProbs = routing.boundaryProbabilities.asArray(Float.self)
        let maxDiff = zip(actualProbs, ref.probabilities).reduce(Float(0.0)) { Swift.max($0, abs($1.0 - $1.1)) }
        #expect(maxDiff <= 1e-4)
        #expect(abs(Double(routing.ratioLoss.item(Float.self)) - ref.ratioLoss) <= 1e-4)
        #expect(abs(Double(routing.boundaryFraction.item(Float.self)) - ref.boundaryFraction) <= 1e-4)
    }

    @Test("MLX 3D video routing matches HNetSpatialCore CPU reference within 1e-4 for separable and raster modes", arguments: HNetSpatialAxisOrder.allCases)
    func routing3DParityWithCPUReference(axisOrder: HNetSpatialAxisOrder) throws {
        let frames = 3
        let height = 3
        let width = 4
        let dim = 8
        let topology = HNetSpatialTopology.grid3D(frames: frames, height: height, width: width)
        let config = HNetSpatialConfig(
            dModel: dim,
            targetSpatialRatio: 4.0,
            targetTemporalRatio: 2.0,
            axisOrder: axisOrder
        )
        let router = HNetSpatialRoutingModule(config: config)
        let qWeight = MLXRandom.normal([dim, dim], dtype: .float32, key: MLXRandom.key(15922))
        let kWeight = MLXRandom.normal([dim, dim], dtype: .float32, key: MLXRandom.key(15923))
        try router.update(
            parameters: ModuleParameters.unflattened(["q_proj.weight": qWeight, "k_proj.weight": kWeight]),
            verify: .all
        )

        let input = MLXRandom.normal([1, frames, height, width, dim], dtype: .float32, key: MLXRandom.key(15924))
        let routing = try router(input, forceOriginBoundary: true)
        let projectedQ = router.qProj(input).asType(.float32)
        let projectedK = router.kProj(input).asType(.float32)
        eval(
            routing.boundaryProbabilities,
            routing.ratioLoss,
            routing.spatialRatioLoss,
            routing.temporalRatioLoss,
            projectedQ,
            projectedK
        )

        let ref = try HNetSpatialCore.computeSpatialRouting(
            queries: projectedQ.asArray(Float.self),
            keys: projectedK.asArray(Float.self),
            topology: topology,
            config: config,
            forceOriginBoundary: true
        )

        #expect(routing.boundaryProbabilities.shape == [1, frames * height * width])
        let maxDiff = zip(routing.boundaryProbabilities.asArray(Float.self), ref.probabilities)
            .reduce(Float(0.0)) { Swift.max($0, abs($1.0 - $1.1)) }
        #expect(maxDiff <= 1e-4)
        #expect(abs(Double(routing.spatialRatioLoss.item(Float.self)) - ref.spatialRatioLoss) <= 1e-4)
        #expect(abs(Double(routing.temporalRatioLoss.item(Float.self)) - ref.temporalRatioLoss) <= 1e-4)
        #expect(abs(Double(routing.ratioLoss.item(Float.self)) - ref.ratioLoss) <= 1e-4)
    }

    @Test("Content adaptivity assigns low boundary probability to uniform regions and high probability to sharp spatial and temporal edges")
    func contentAdaptivityUniformVsSharpEdges() throws {
        let dim = 4
        let config = HNetSpatialConfig(dModel: dim, axisOrder: .separable)
        let router = HNetSpatialRoutingModule(config: config)
        let eye = MLXArray.eye(dim, dtype: .float32)
        try router.update(
            parameters: ModuleParameters.unflattened(["q_proj.weight": eye, "k_proj.weight": eye]),
            verify: .all
        )

        let h = 4
        let w = 4
        var img2D = Array(repeating: Float(0.0), count: h * w * dim)
        for y in 0 ..< h {
            for x in 0 ..< w {
                let base = (y * w + x) * dim
                let sign: Float = (y >= 2 && x >= 2) ? -1.0 : 1.0
                img2D[base] = sign
            }
        }
        let routing2D = try router(MLXArray(img2D).reshaped(1, h, w, dim), forceOriginBoundary: true)
        eval(routing2D.boundaryProbabilities)
        let probs2D = routing2D.boundaryProbabilities.asArray(Float.self)
        #expect(probs2D[0] == 1.0)
        #expect(probs2D[1 * w + 1] < 0.01)
        #expect(probs2D[2 * w + 2] >= 0.99)
        #expect(probs2D[3 * w + 3] < 0.01)

        let t = 2
        var vid3D = Array(repeating: Float(0.0), count: t * h * w * dim)
        for fi in 0 ..< t {
            for y in 0 ..< h {
                for x in 0 ..< w {
                    let base = ((fi * h + y) * w + x) * dim
                    let isImpulse = fi == 1 && y == 2 && x == 2
                    vid3D[base] = isImpulse ? -1.0 : 1.0
                }
            }
        }
        let routing3D = try router(MLXArray(vid3D).reshaped(1, t, h, w, dim), forceOriginBoundary: true)
        eval(routing3D.boundaryProbabilities)
        let probs3D = routing3D.boundaryProbabilities.asArray(Float.self)
        let uniformIdx = (1 * h + 1) * w + 1
        let edgeIdx = (1 * h + 2) * w + 2
        #expect(probs3D[uniformIdx] < 0.01)
        #expect(probs3D[edgeIdx] >= 0.99)
    }
}

@Suite("H-Net 2D/3D spatial stage forward, STE gradient flow, and NaN guard (#1592)", .serialized)
struct HNetSpatialStageTrainingTests {

    @Test("2D and 3D stage forward preserves exact spatial-temporal shapes with dynamic chunk compression")
    func stageForwardShapes2DAnd3D() throws {
        let dim = 8
        let stage = try HNetSpatialStage(config: HNetSpatialConfig(dModel: dim, targetSpatialRatio: 4.0, targetTemporalRatio: 2.0))

        let imageIn = MLXRandom.normal([2, 4, 4, dim], dtype: .float32, key: MLXRandom.key(15925))
        let imageOut = try stage(imageIn)
        eval(imageOut.output, imageOut.chunked.selectedHidden)
        #expect(imageOut.output.shape == [2, 4, 4, dim])
        #expect(imageOut.chunked.selectedHidden.dim(0) == 2)
        #expect(imageOut.chunked.selectedHidden.dim(2) == dim)
        #expect(imageOut.chunked.selectedCount >= 1 && imageOut.chunked.selectedCount <= 16)
        #expect(isFinite(imageOut.output).all().item(Bool.self))

        let videoIn = MLXRandom.normal([2, 2, 3, 4, dim], dtype: .float32, key: MLXRandom.key(15926))
        let videoOut = try stage(videoIn)
        eval(videoOut.output, videoOut.chunked.selectedHidden)
        #expect(videoOut.output.shape == [2, 2, 3, 4, dim])
        #expect(videoOut.chunked.selectedHidden.dim(0) == 2)
        #expect(videoOut.chunked.selectedHidden.dim(2) == dim)
        #expect(videoOut.chunked.selectedCount >= 1 && videoOut.chunked.selectedCount <= 24)
        #expect(isFinite(videoOut.output).all().item(Bool.self))
    }

    @Test("End-to-end STE and ratioLoss deliver finite non-zero gradients to q_proj and k_proj, reduce loss, and refuse weight updates on NaN")
    func gradientFlowTrainingAndNaNGuard() throws {
        let dim = 8
        let config = HNetSpatialConfig(dModel: dim, targetSpatialRatio: 4.0, targetTemporalRatio: 2.0, ratioLossWeight: 0.05)
        let stage = try HNetSpatialStage(config: config)
        let inputs = MLXRandom.normal([1, 2, 3, 3, dim], dtype: .float32, key: MLXRandom.key(15927))
        let targets = MLXRandom.normal([1, 2, 3, 3, dim], dtype: .float32, key: MLXRandom.key(15928))

        let plan = try stage.selectionPlan(for: inputs)
        let vg = valueAndGrad(model: stage) { mod, arrs -> [MLXArray] in
            let out = mod.forwardUnchecked(arrs[0], selectionPlan: plan, forceOriginBoundary: true)
            let task = mean(square(out.output.asType(.float32) - arrs[1].asType(.float32)))
            return [task + MLXArray(Float(config.ratioLossWeight)) * out.routing.ratioLoss]
        }
        let (vals, grads) = vg(stage, [inputs, targets])
        let gradDict = Dictionary(uniqueKeysWithValues: grads.flattened())
        let qGrad = try #require(gradDict["routing_module.q_proj.weight"])
        let kGrad = try #require(gradDict["routing_module.k_proj.weight"])
        eval(vals[0], qGrad, kGrad)

        #expect(vals[0].item(Float.self).isFinite)
        #expect(isFinite(qGrad).all().item(Bool.self))
        #expect(isFinite(kGrad).all().item(Bool.self))
        #expect(abs(qGrad).max().item(Float.self) > 1e-7)
        #expect(abs(kGrad).max().item(Float.self) > 1e-7)

        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        var losses: [Float] = []
        for _ in 0 ..< 8 {
            let res = try HNetSpatialTrainer.trainingStep(
                stage: stage,
                optimizer: optimizer,
                inputs: inputs,
                targets: targets
            )
            #expect(res.totalLoss.isFinite)
            losses.append(res.totalLoss)
        }
        let firstLoss = try #require(losses.first)
        let lastLoss = try #require(losses.last)
        #expect(lastLoss < firstLoss)

        eval(stage)
        let snapshotBefore = Dictionary(
            uniqueKeysWithValues: stage.parameters().flattened().map { ($0.0, $0.1.asArray(Float.self)) }
        )
        var nanData = inputs.asArray(Float.self)
        nanData[0] = Float.nan
        let nanInputs = MLXArray(nanData).reshaped(inputs.shape)

        #expect(throws: BasaltError.self) {
            _ = try HNetSpatialTrainer.trainingStep(
                stage: stage,
                optimizer: optimizer,
                inputs: nanInputs,
                targets: targets
            )
        }

        eval(stage)
        for (key, beforeValues) in snapshotBefore {
            let currentTensor = try #require(stage.parameters().flattened().first(where: { $0.0 == key })?.1)
            let afterValues = currentTensor.asArray(Float.self)
            #expect(afterValues == beforeValues)
        }
    }

    @Test("Public H-Net spatial boundaries reject scalars, mismatched plans, short dechunk tables, and Int.max stage multipliers")
    func publicBoundaryAndOverflowGuards() throws {
        #expect(throws: BasaltError.self) {
            _ = try HNetSpatialStage(config: HNetSpatialConfig(dModel: 2), innerHiddenMultiplier: Int.max)
        }
        #expect(throws: BasaltError.self) {
            _ = try HNetSpatialStage(config: HNetSpatialConfig(dModel: Int.max), innerHiddenMultiplier: 2)
        }
        #expect(throws: BasaltError.self) {
            _ = try HNetSpatialStage(config: HNetSpatialConfig(dModel: 65_536), innerHiddenMultiplier: 4)
        }
        let dim = 4
        let router = HNetSpatialRoutingModule(config: HNetSpatialConfig(dModel: dim))
        let chunker = HNetSpatialChunkLayer()
        let dechunker = HNetSpatialDeChunkLayer(dModel: dim)
        let input = MLXRandom.normal([1, 2, 2, dim], dtype: .float32, key: MLXRandom.key(15991))
        let routing = try router(input)
        #expect(throws: BasaltError.self) {
            _ = try chunker(MLXArray(Float(1.0)), routing: routing)
        }
        let wrongBatchInput = MLXRandom.normal([2, 2, 2, dim], dtype: .float32, key: MLXRandom.key(15992))
        let plan = try HNetSpatialCore.buildSelectionPlan(
            hardMask: [true, true, false, false],
            batchSize: 1,
            topology: .grid2D(height: 2, width: 2)
        )
        #expect(throws: BasaltError.self) {
            _ = try chunker.applyPlan(wrongBatchInput, routing: routing, plan: plan)
        }
        let chunked = try chunker.applyPlan(input, routing: routing, plan: plan)
        let shortOutputs = MLXArray.zeros([1, 1, dim], dtype: .float32)
        #expect(throws: BasaltError.self) {
            _ = try dechunker(chunkOutputs: shortOutputs, chunked: chunked, routing: routing, residual: input)
        }
        let badFloatIdxChunked = HNetSpatialChunkedSequence(
            topology: chunked.topology,
            selectedHidden: chunked.selectedHidden,
            selectedProbabilities: chunked.selectedProbabilities,
            tokenToChunkIndex: MLXArray([Float(0.5), 0.5, 0.5, 0.5], [1, 4]),
            selectedCount: chunked.selectedCount,
            perBatchCounts: chunked.perBatchCounts
        )
        let validChunkOutputs = MLXArray.zeros([1, chunked.selectedCount, dim], dtype: .float32)
        #expect(throws: BasaltError.self) {
            _ = try dechunker(chunkOutputs: validChunkOutputs, chunked: badFloatIdxChunked, routing: routing, residual: input)
        }
        let badMaskRouting = HNetSpatialRoutingOutput(
            topology: routing.topology,
            boundaryProbabilities: routing.boundaryProbabilities,
            hardMask: MLXArray([Int32(1), 1, 0, 0], [1, 4]),
            ratioLoss: routing.ratioLoss,
            boundaryFraction: routing.boundaryFraction,
            axisLosses: routing.axisLosses
        )
        #expect(throws: BasaltError.self) {
            _ = try chunker.applyPlan(input, routing: badMaskRouting, plan: plan)
        }
        #expect(throws: BasaltError.self) {
            _ = try dechunker(chunkOutputs: validChunkOutputs, chunked: chunked, routing: badMaskRouting, residual: input)
        }
    }
}
