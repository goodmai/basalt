import BasaltCore
import Foundation
import MLX
import MLXNN

public struct SwiGLUMLXExpert {
    public let gate: Linear
    public let up: Linear
    public let down: Linear
    public let scale: Float

    public init(gate: Linear, up: Linear, down: Linear, scale: Float = 1.0) {
        self.gate = gate
        self.up = up
        self.down = down
        self.scale = scale
    }

    public func forward(_ input: MLXArray) -> MLXArray {
        let g = scale == 1.0 ? gate(input) : (gate(input) * scale)
        let u = scale == 1.0 ? up(input) : (up(input) * scale)
        let hidden = silu(g) * u
        return scale == 1.0 ? down(hidden) : (down(hidden) * scale)
    }
}

public enum SwiGLUMLXAlignmentStrategy: Sendable, Equatable {
    case hungarian(lambdaAct: Double = 1.0)
    case sinkhorn(regLambda: Double = 0.03, iterations: Int = 100)
}

public struct SwiGLUMLXAlignmentOutput {
    public let alignedExpert: SwiGLUMLXExpert
    public let permutation: [Int]?
    public let transportPlan: MLXArray?
    public let traceBefore: Double
    public let traceAfter: Double
}

public struct THESEUSProcrustesResult {
    public let transportedDelta: MLXArray
    public let inputTransform: MLXArray
    public let outputTransform: MLXArray
    public let sourceFrobeniusNorm: Double
    public let targetFrobeniusNorm: Double
}

public struct HARCResidualCompensationResult {
    public let compensatedModule: Linear
    public let mseBefore: Double
    public let mseAfter: Double
    public let biasCompensated: Bool
}

public enum THESEUSExpertMerger {
    public static func alignSwiGLU(
        reference: SwiGLUMLXExpert,
        candidate: SwiGLUMLXExpert,
        strategy: SwiGLUMLXAlignmentStrategy = .hungarian(),
        refActivations: MLXArray? = nil,
        candActivations: MLXArray? = nil
    ) throws(BasaltError) -> SwiGLUMLXAlignmentOutput {
        let decRef = try decodeSwiGLU(reference)
        let decCand = try decodeSwiGLU(candidate)
        let result: SwiGLUAlignmentResult
        do {
            switch strategy {
            case .hungarian(let lambdaAct):
                let actSamples = refActivations?.dim(0) ?? 0
                let actA = refActivations.map(QuantizedProjectionCodec.toDoubles)
                let actB = candActivations.map(QuantizedProjectionCodec.toDoubles)
                result = try SwiGLUPermutationCore.alignHungarian(
                    reference: decRef.dense, candidate: decCand.dense,
                    refActivations: actA, candActivations: actB,
                    activationSamples: actSamples, lambdaAct: lambdaAct)
            case .sinkhorn(let regLambda, let iterations):
                result = try SwiGLUPermutationCore.alignSinkhorn(
                    reference: decRef.dense, candidate: decCand.dense,
                    regLambda: regLambda, iterations: iterations)
            }
        } catch {
            throw .invalidRequestStructure(details: "SwiGLU alignment failed: \(error)")
        }
        let dff = result.aligned.intermediateSize
        let h = result.aligned.hiddenSize
        let alignedGate = try QuantizedProjectionCodec.encodeLinear(
            weight: QuantizedProjectionCodec.fromDoubles(result.aligned.gate, shape: [dff, h]),
            bias: result.aligned.gateBias.map { QuantizedProjectionCodec.fromDoubles($0, shape: [dff]) },
            scale: candidate.scale, quantSpec: decCand.gate.quantSpec, targetDType: decCand.gate.originalDType)
        let alignedUp = try QuantizedProjectionCodec.encodeLinear(
            weight: QuantizedProjectionCodec.fromDoubles(result.aligned.up, shape: [dff, h]),
            bias: result.aligned.upBias.map { QuantizedProjectionCodec.fromDoubles($0, shape: [dff]) },
            scale: candidate.scale, quantSpec: decCand.up.quantSpec, targetDType: decCand.up.originalDType)
        let alignedDown = try QuantizedProjectionCodec.encodeLinear(
            weight: QuantizedProjectionCodec.fromDoubles(result.aligned.down, shape: [h, dff]),
            bias: result.aligned.downBias.map { QuantizedProjectionCodec.fromDoubles($0, shape: [h]) },
            scale: candidate.scale, quantSpec: decCand.down.quantSpec, targetDType: decCand.down.originalDType)
        let planArray = result.transportPlan.map { QuantizedProjectionCodec.fromDoubles($0, shape: [dff, dff]) }
        return SwiGLUMLXAlignmentOutput(
            alignedExpert: SwiGLUMLXExpert(gate: alignedGate, up: alignedUp, down: alignedDown, scale: candidate.scale),
            permutation: result.permutation,
            transportPlan: planArray,
            traceBefore: result.traceBefore,
            traceAfter: result.traceAfter
        )
    }

    public static func procrustesTransport(
        tauSource: MLXArray,
        hInSource: MLXArray,
        hInTarget: MLXArray,
        hOutSource: MLXArray,
        hOutTarget: MLXArray
    ) throws(BasaltError) -> THESEUSProcrustesResult {
        guard tauSource.ndim == 2, hInSource.ndim == 2, hInTarget.ndim == 2,
              hOutSource.ndim == 2, hOutTarget.ndim == 2 else {
            throw .invalidRequestStructure(details: "THESEUS inputs must all be 2D matrices")
        }
        guard hInSource.dim(0) == hInTarget.dim(0), hOutSource.dim(0) == hOutTarget.dim(0),
              hInSource.dim(0) > 0, hOutSource.dim(0) > 0 else {
            throw .invalidRequestStructure(details: "THESEUS paired activation sample counts must match and be positive")
        }
        guard tauSource.dim(1) == hInSource.dim(1), tauSource.dim(0) == hOutSource.dim(1) else {
            throw .invalidRequestStructure(details: "THESEUS tauSource shape must match [d_out_A, d_in_A]")
        }
        let (transported, tIn32, tOut32, srcNormVal, dstNormVal) = Stream.withNewDefaultStream(device: .cpu) {
            let tIn = semiOrthogonalProcrustes(source: hInSource, target: hInTarget)
            let tOut = semiOrthogonalProcrustes(source: hOutSource, target: hOutTarget)
            let tau64 = tauSource.asType(.float64)
            let transported64 = matmul(matmul(tOut.T, tau64), tIn)
            let srcNorm = sqrt(sum(tau64 * tau64))
            let dstNorm = sqrt(sum(transported64 * transported64))
            let t32 = transported64.asType(.float32)
            let in32 = tIn.asType(.float32)
            let out32 = tOut.asType(.float32)
            eval(t32, in32, out32, srcNorm, dstNorm)
            return (t32, in32, out32, srcNorm.item(Double.self), dstNorm.item(Double.self))
        }
        return THESEUSProcrustesResult(
            transportedDelta: transported,
            inputTransform: tIn32,
            outputTransform: tOut32,
            sourceFrobeniusNorm: srcNormVal,
            targetFrobeniusNorm: dstNormVal
        )
    }

    public static func consolidateLinear(
        experts: [Linear],
        fishers: [MLXArray],
        epsilon: Float = 1e-6,
        scale: Float = 1.0
    ) throws(BasaltError) -> Linear {
        guard !experts.isEmpty, experts.count == fishers.count else {
            throw .invalidRequestStructure(details: "THESEUS consolidation requires non-empty matching experts and fishers")
        }
        guard epsilon.isFinite, epsilon > 0 else {
            throw .invalidRequestStructure(details: "THESEUS epsilon must be finite and positive")
        }
        var decoded: [DecodedLinearProjection] = []
        decoded.reserveCapacity(experts.count)
        for expert in experts {
            decoded.append(try QuantizedProjectionCodec.decodeLinear(expert, scale: scale))
        }
        let shape = decoded[0].weight.shape
        var numerW = MLXArray.zeros(shape, dtype: .float32)
        var denomW = MLXArray.zeros(shape, dtype: .float32)
        let hasBias = decoded.contains { $0.bias != nil }
        var numerB = hasBias ? MLXArray.zeros([shape[0]], dtype: .float32) : nil
        var denomB = hasBias ? MLXArray.zeros([shape[0]], dtype: .float32) : nil
        for (dec, fisher) in zip(decoded, fishers) {
            guard dec.weight.shape == shape else {
                throw .invalidRequestStructure(details: "all consolidated experts must share shape \(shape)")
            }
            let f = maximum(fisher.asType(.float32), MLXArray(Float(0))) + MLXArray(epsilon)
            numerW = numerW + f * dec.weight
            denomW = denomW + f
            if hasBias, let nb = numerB, let db = denomB {
                let bVec = dec.bias ?? MLXArray.zeros([shape[0]], dtype: .float32)
                let fRow = f.ndim == 2 ? mean(f, axis: 1) : f
                numerB = nb + fRow * bVec
                denomB = db + fRow
            }
        }
        let mergedW = numerW / maximum(denomW, MLXArray(Float(1e-12)))
        let mergedB = (numerB != nil && denomB != nil) ? (numerB! / maximum(denomB!, MLXArray(Float(1e-12)))) : nil
        eval(mergedW)
        if let mergedB { eval(mergedB) }
        return try QuantizedProjectionCodec.encodeLinear(
            weight: mergedW, bias: mergedB, scale: scale,
            quantSpec: decoded[0].quantSpec, targetDType: decoded[0].originalDType)
    }

    private static func semiOrthogonalProcrustes(source: MLXArray, target: MLXArray) -> MLXArray {
        let s64 = source.asType(.float64)
        let t64 = target.asType(.float64)
        let cross = matmul(s64.T, t64)
        let (u, _, vt) = MLXLinalg.svd(cross, stream: .cpu)
        let rank = min(source.dim(1), target.dim(1))
        return matmul(u[0..., ..<rank], vt[..<rank, 0...])
    }

    private static func decodeSwiGLU(
        _ expert: SwiGLUMLXExpert
    ) throws(BasaltError) -> (dense: SwiGLUDenseWeights, gate: DecodedLinearProjection, up: DecodedLinearProjection, down: DecodedLinearProjection) {
        let g = try QuantizedProjectionCodec.decodeLinear(expert.gate, scale: expert.scale)
        let u = try QuantizedProjectionCodec.decodeLinear(expert.up, scale: expert.scale)
        let d = try QuantizedProjectionCodec.decodeLinear(expert.down, scale: expert.scale)
        guard g.weight.ndim == 2, u.weight.shape == g.weight.shape,
              d.weight.ndim == 2, d.weight.dim(0) == g.weight.dim(1), d.weight.dim(1) == g.weight.dim(0) else {
            throw .invalidRequestStructure(details: "inconsistent SwiGLU gate/up/down shapes")
        }
        let hasAnyBias = g.bias != nil || u.bias != nil || d.bias != nil
        let biases = hasAnyBias
            ? SwiGLUBiasBundle(
                gate: g.bias.map(QuantizedProjectionCodec.toDoubles),
                up: u.bias.map(QuantizedProjectionCodec.toDoubles),
                down: d.bias.map(QuantizedProjectionCodec.toDoubles))
            : nil
        do {
            let dense = try SwiGLUDenseWeights(
                intermediateSize: g.weight.dim(0),
                hiddenSize: g.weight.dim(1),
                gate: QuantizedProjectionCodec.toDoubles(g.weight),
                up: QuantizedProjectionCodec.toDoubles(u.weight),
                down: QuantizedProjectionCodec.toDoubles(d.weight),
                biases: biases)
            return (dense, g, u, d)
        } catch {
            throw .invalidRequestStructure(details: "SwiGLU weight decode failed: \(error)")
        }
    }
}

public enum HARCResidualCompensator {
    public static func calibrateMergedRouters(
        sourceRouters: [Linear],
        calibInputs: [MLXArray],
        config: HARCRouterCalibrationConfig,
        scale: Float = 1.0
    ) throws(BasaltError) -> (router: Linear, result: HARCRouterCalibrationResult) {
        guard !sourceRouters.isEmpty, sourceRouters.count == calibInputs.count else {
            throw .invalidRequestStructure(details: "HARC requires matching non-empty routers and calibration inputs")
        }
        var decoded: [DecodedLinearProjection] = []
        var routerDoubles: [[Double]] = []
        var inputDoubles: [[Double]] = []
        var counts: [Int] = []
        for (router, inputs) in zip(sourceRouters, calibInputs) {
            let dec = try QuantizedProjectionCodec.decodeLinear(router, scale: scale)
            decoded.append(dec)
            routerDoubles.append(QuantizedProjectionCodec.toDoubles(dec.weight))
            inputDoubles.append(QuantizedProjectionCodec.toDoubles(inputs))
            counts.append(inputs.dim(0))
        }
        let k = decoded[0].weight.dim(0)
        let d = decoded[0].weight.dim(1)
        let result: HARCRouterCalibrationResult
        do {
            result = try HARCRouterCalibrator.calibrate(
                sourceRouters: routerDoubles, calibInputs: inputDoubles,
                sampleCounts: counts, numExperts: k, hiddenSize: d, config: config)
        } catch {
            throw .invalidRequestStructure(details: "HARC router calibration failed: \(error)")
        }
        let meanBias = averageOptionalBias(decoded)
        let calibratedW = QuantizedProjectionCodec.fromDoubles(result.weights, shape: [k, d])
        let module = try QuantizedProjectionCodec.encodeLinear(
            weight: calibratedW, bias: meanBias, scale: scale,
            quantSpec: decoded[0].quantSpec, targetDType: decoded[0].originalDType)
        return (module, result)
    }

    public static func compensateLinearResidual(
        targetWeight: MLXArray,
        targetBias: MLXArray?,
        approxModule: Linear,
        calibInputs: MLXArray,
        dampingLambda: Double = 1e-4,
        scale: Float = 1.0
    ) throws(BasaltError) -> HARCResidualCompensationResult {
        guard targetWeight.ndim == 2, calibInputs.ndim == 2, calibInputs.dim(0) > 0 else {
            throw .invalidRequestStructure(details: "HARC residual compensation requires 2D weight and calibration inputs")
        }
        guard dampingLambda.isFinite, dampingLambda > 0 else {
            throw .invalidRequestStructure(details: "dampingLambda must be finite and positive")
        }
        let decApprox = try QuantizedProjectionCodec.decodeLinear(approxModule, scale: scale)
        let outDims = targetWeight.dim(0)
        let inDims = targetWeight.dim(1)
        guard decApprox.weight.shape == [outDims, inDims], calibInputs.dim(1) == inDims else {
            throw .invalidRequestStructure(details: "HARC residual compensation shape mismatch")
        }
        let x32 = calibInputs.asType(.float32)
        let wTarget32 = targetWeight.asType(.float32)
        let yTarget = matmul(x32, wTarget32.T) + (targetBias?.asType(.float32) ?? MLXArray(Float(0)))
        let yBefore = matmul(x32, decApprox.weight.T) + (decApprox.bias ?? MLXArray(Float(0)))
        let mseBefore = mean((yTarget - yBefore) * (yTarget - yBefore)).item(Double.self)

        let corrW = try solveHessianCorrection(
            deltaW: wTarget32 - decApprox.weight, calibInputs: calibInputs, dampingLambda: dampingLambda)
        let compW = decApprox.weight + corrW
        let shouldCompensateBias = (targetBias != nil) || (decApprox.bias != nil)
        let compBias = computeCompensatedBias(
            shouldCompensate: shouldCompensateBias, targetWeight: wTarget32, compWeight: compW,
            targetBias: targetBias, approxBias: decApprox.bias, calibX: x32)
        let encoded = try QuantizedProjectionCodec.encodeLinear(
            weight: compW, bias: compBias, scale: scale,
            quantSpec: decApprox.quantSpec, targetDType: decApprox.originalDType)
        let decAfter = try QuantizedProjectionCodec.decodeLinear(encoded, scale: scale)
        let yAfter = matmul(x32, decAfter.weight.T) + (decAfter.bias ?? MLXArray(Float(0)))
        let mseAfter = mean((yTarget - yAfter) * (yTarget - yAfter)).item(Double.self)
        return HARCResidualCompensationResult(
            compensatedModule: encoded, mseBefore: mseBefore, mseAfter: mseAfter,
            biasCompensated: shouldCompensateBias)
    }

    private static func solveHessianCorrection(
        deltaW: MLXArray,
        calibInputs: MLXArray,
        dampingLambda: Double
    ) throws(BasaltError) -> MLXArray {
        let outDims = deltaW.dim(0)
        let inDims = deltaW.dim(1)
        let nSamples = Double(calibInputs.dim(0))
        let (dampedArr, rhsArr) = Stream.withNewDefaultStream(device: .cpu) {
            let x64 = calibInputs.asType(.float64)
            let hessian = matmul(x64.T, x64) / MLXArray(nSamples, dtype: .float64)
            let damped = hessian + MLXArray(dampingLambda, dtype: .float64) * eye(inDims, dtype: .float64)
            let rhsMat = matmul(hessian, deltaW.asType(.float64).T)
            eval(damped, rhsMat)
            return (damped.asArray(Double.self), rhsMat.asArray(Double.self))
        }
        do {
            let solved = try HARCRouterCalibrator.solveSymmetricSystem(
                matrix: dampedArr, rhs: rhsArr, dim: inDims, rhsCols: outDims)
            return QuantizedProjectionCodec.fromDoubles(solved, shape: [inDims, outDims]).T
        } catch {
            throw .invalidRequestStructure(details: "HARC Hessian solve failed: \(error)")
        }
    }

    private static func computeCompensatedBias(
        shouldCompensate: Bool,
        targetWeight: MLXArray,
        compWeight: MLXArray,
        targetBias: MLXArray?,
        approxBias: MLXArray?,
        calibX: MLXArray
    ) -> MLXArray? {
        guard shouldCompensate else { return nil }
        let xMean = mean(calibX, axis: 0)
        let baseB = targetBias?.asType(.float32) ?? approxBias ?? MLXArray.zeros([targetWeight.dim(0)], dtype: .float32)
        return baseB + matmul(targetWeight - compWeight, xMean)
    }

    private static func averageOptionalBias(_ decoded: [DecodedLinearProjection]) -> MLXArray? {
        let biases = decoded.compactMap(\.bias)
        guard !biases.isEmpty else { return nil }
        let outDims = decoded[0].weight.dim(0)
        var acc = MLXArray.zeros([outDims], dtype: .float32)
        for b in biases { acc = acc + b }
        let avg = acc / MLXArray(Float(biases.count))
        eval(avg)
        return avg
    }
}
