import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

struct PreparedNeuronImplant: Sendable {
    let mlpPath: String
    let neuronIndex: Int
    let activation: MLPActivationKind
    let scale: Float
    let gateSharpness: Float
    let calibration: ReadGateCalibration
    let collateral: NeuronImplantCollateralSummary
    let backups: [PackedLayer]
}

extension MLXInferenceEngine {
    func commitSwiGLUNeuron(
        _ commit: SteeringCommit,
        spec: SwiGLUNeuronSpec
    ) async throws(BasaltError) -> AdapterVerdict {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        try Self.validate(commit.gate)
        try spec.validate()
        let key = "swiglu_neuron:layer.\(commit.layer)"
        try checkAdapter(nil)
        try checkNeuronSlotAvailable(key)
        let epoch = modelEpoch
        record(.learned(epoch) { $0.deltas[key] = AppliedDelta() })
        let prepared: PreparedNeuronImplant
        do throws(BasaltError) {
            prepared = try await Self.labRun(container, "the swiglu neuron commit") { context in
                try Self.prepareAndImplantNeuron(commit, spec: spec, context: context)
            }
        } catch {
            record(.learned(epoch) { $0.deltas[key] = nil })
            throw error
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceHardwareFailure(reason: "the model was replaced while the neuron implant was applied; nothing is applied")
        }
        let desc = "swiglu_neuron \(prepared.mlpPath)[\(prepared.neuronIndex)] k=\(prepared.gateSharpness) s=\(prepared.scale)"
        let info = register(nil, description: desc, lifetime: nil)
        weightsChanged { $0.deltas[key] = AppliedDelta(info: info, packs: prepared.backups) }
        scheduleUndo(of: info)
        let gated: AdapterVerdict
        do throws(BasaltError) {
            gated = try await verdict(on: info, key: key, commit.gate)
        } catch {
            try? await withTaskCancellationShield { () async throws(BasaltError) in try await undo(info.id) }
            throw error
        }
        guard let maxAnti = commit.maxAntiSteeringRate, let overlay = gated.overlay else { return gated }
        let liveWithImplant = modelFacts.deltas.filter { $0.value.hasWeightMutation }
        return try await enforceAntiSteeringGate(
            commit,
            maxRate: maxAnti,
            overlay: overlay,
            verdict: gated,
            epoch: epoch,
            preLive: liveWithImplant
        )
    }

    private func checkNeuronSlotAvailable(_ key: String) throws(BasaltError) {
        guard modelFacts.deltas[key] == nil else {
            throw .invalidRequestStructure(details: "steer_commit: \(key) is already active; undo it first")
        }
        guard !modelFacts.deltas.values.contains(where: { $0.pack != nil }) else {
            throw .invalidRequestStructure(details: "steer_commit: cannot implant neuron while a tensor_pack overlay is active; undo the pack first")
        }
    }
}

extension MLXInferenceEngine {
    static func prepareAndImplantNeuron(
        _ commit: SteeringCommit,
        spec: SwiGLUNeuronSpec,
        context: ModelContext
    ) throws -> PreparedNeuronImplant {
        let (mlpPath, triple) = try resolveImplantTarget(layer: commit.layer, in: context.model)
        let (intermediate, hiddenIn) = triple.gate.shape
        let hiddenOut = triple.down.shape.0
        guard commit.direction.count == hiddenOut else {
            throw BasaltError.invalidRequestStructure(
                details: "the direction has \(commit.direction.count) values; \(triple.downPath) writes \(hiddenOut)"
            )
        }
        let prompts = try encodeImplantPrompts(commit, tokenizer: context.tokenizer)
        let calibration = try captureAndCalibrate(
            triple: triple, prompts: prompts, maxRank: commit.nullspaceMaxRank, hiddenIn: hiddenIn, context: context
        )
        let writeVector = try resolveWriteDirection(commit, protectedIds: prompts.protectedIds, context: context)
        let donorIndex = try resolveDonorIndex(
            explicit: spec.donorIndex, layer: commit.layer, intermediate: intermediate,
            calibrationIds: prompts.offIds + prompts.protectedIds + prompts.posIds, context: context
        )
        let maxCollateral = spec.maxCollateralRelativeError ?? SwiGLUNeuronSpec.defaultMaxCollateralRelativeError
        let sweep = AutoScaleContext(
            mlpPath: mlpPath, donorIndex: donorIndex, read: calibration.readVector, write: writeVector,
            gateSharpness: spec.gateSharpness, maxCollateral: maxCollateral,
            posIds: prompts.posIds, offIds: prompts.offIds, context: context
        )
        let scale = try resolveImplantScale(commit: commit, spec: spec, sweep: sweep)
        return try finalizePreparedImplant(sweep: sweep, scale: scale, calibration: calibration)
    }

    private static func finalizePreparedImplant(
        sweep: AutoScaleContext,
        scale: Float,
        calibration: ReadGateCalibration
    ) throws -> PreparedNeuronImplant {
        var loraScales: [String: Float] = [:]
        let execSpec = ImplantNeuronSpec(
            mlpModule: sweep.mlpPath,
            neuronIndex: sweep.donorIndex,
            read: MLXArray(sweep.read),
            write: MLXArray(sweep.write),
            gateSharpness: sweep.gateSharpness,
            scale: scale,
            maxCollateralRelativeError: sweep.maxCollateral,
            index: 0
        )
        let report = try EditOpExecutor.executeImplantNeuron(execSpec, on: sweep.context.model, loraScales: &loraScales)
        settle(sweep.context.model)
        eval(sweep.context.model)
        return PreparedNeuronImplant(
            mlpPath: report.mlpPath,
            neuronIndex: report.neuronIndex,
            activation: report.activation,
            scale: scale,
            gateSharpness: sweep.gateSharpness,
            calibration: calibration,
            collateral: report.collateral,
            backups: report.backups
        )
    }

    private struct EncodedImplantPrompts {
        let posIds: [[Int]]
        let offIds: [[Int]]
        let protectedIds: [[Int]]
    }

    private static func encodeImplantPrompts(
        _ commit: SteeringCommit,
        tokenizer: any Tokenizer
    ) throws -> EncodedImplantPrompts {
        let posIds = try encode(commit.positive, tokenizer: tokenizer)
        let offPrompts = resolvedOffPrompts(for: commit)
        let offIds = offPrompts.isEmpty ? [] : try encode(offPrompts, tokenizer: tokenizer)
        let protectedIds = commit.protectedPrompts.isEmpty ? [] : try encode(commit.protectedPrompts, tokenizer: tokenizer)
        return EncodedImplantPrompts(posIds: posIds, offIds: offIds, protectedIds: protectedIds)
    }

    private static func captureAndCalibrate(
        triple: MLPProjectionTriple,
        prompts: EncodedImplantPrompts,
        maxRank: Int?,
        hiddenIn: Int,
        context: ModelContext
    ) throws -> ReadGateCalibration {
        let onSamples = try captureMLPInputs(at: triple.gatePath, linear: triple.gate, prompts: prompts.posIds, context: context)
        let offSamples = prompts.offIds.isEmpty ? [] : try captureMLPInputs(at: triple.gatePath, linear: triple.gate, prompts: prompts.offIds, context: context)
        let protectedSamples = prompts.protectedIds.isEmpty ? [] : try captureMLPInputs(at: triple.gatePath, linear: triple.gate, prompts: prompts.protectedIds, context: context)
        return try calibrateReadVector(
            onSamples: onSamples,
            offSamples: offSamples,
            protectedSamples: protectedSamples,
            maxRank: maxRank,
            hiddenIn: hiddenIn
        )
    }

    private static func resolveImplantTarget(
        layer: Int,
        in model: Module
    ) throws -> (mlpPath: String, triple: MLPProjectionTriple) {
        guard let found = decoderLayer(layer, in: model) else {
            throw BasaltError.invalidRequestStructure(details: "the model has no decoder layer \(layer)")
        }
        let candidates = ["\(found.path).mlp", "\(found.path).feed_forward"]
        for path in candidates where resolveModule(at: path, in: model) != nil {
            do {
                let triple = try EditOpExecutor.resolveMLPProjectionTriple(at: path, in: model)
                return (path, triple)
            } catch {
                throw BasaltError.invalidRequestStructure(details: "\(error)")
            }
        }
        throw BasaltError.invalidRequestStructure(
            details: "layer \(layer) has no dense MLP or shared_expert for swiglu_neuron implantation"
        )
    }

    private static func resolvedOffPrompts(for commit: SteeringCommit) -> [String] {
        if !commit.negative.isEmpty { return commit.negative }
        if !commit.protectedPrompts.isEmpty { return commit.protectedPrompts }
        return commit.gate.heldOut
    }
}

extension MLXInferenceEngine {
    private static func captureMLPInputs(
        at gatePath: String,
        linear: Linear,
        prompts: [[Int]],
        context: ModelContext
    ) throws -> [[Float]] {
        var rows: [MLXArray] = []
        let tap = InputTap(linear) { rows.append($0) }
        try replace(gatePath, with: tap, in: context.model)
        defer {
            try? replace(gatePath, with: linear, in: context.model)
        }
        for ids in prompts {
            _ = forward(context, probe: nil, ids, cache: try context.model.newCache(parameters: nil))
            eval(rows)
        }
        guard rows.count == prompts.count else {
            throw BasaltError.inferenceError("\(gatePath) ran \(rows.count) times for \(prompts.count) prompts; its input cannot be measured")
        }
        return rows.map { $0.asArray(Float.self) }
    }

    private static func calibrateReadVector(
        onSamples: [[Float]],
        offSamples: [[Float]],
        protectedSamples: [[Float]],
        maxRank: Int?,
        hiddenIn: Int
    ) throws -> ReadGateCalibration {
        let meanOn = meanVector(onSamples, dimension: hiddenIn)
        let meanOff = offSamples.isEmpty ? Array(repeating: Float(0), count: hiddenIn) : meanVector(offSamples, dimension: hiddenIn)
        let baseCal: ReadGateCalibration
        if !protectedSamples.isEmpty {
            let anchors = protectedSamples + offSamples
            let matrix = stacked(anchors.map { MLXArray($0) })
            let rankCap = min(maxRank ?? max(1, hiddenIn - 1), max(1, hiddenIn - 1))
            let nullspace = try CognitiveNullspaceExtractor.extract(activations: matrix, maxRank: rankCap)
            baseCal = try SwiGLUNeuronImplantCore.calibrateReadGate(
                on: meanOn,
                off: meanOff,
                nullspace: nullspace,
                offSamples: anchors
            )
        } else {
            baseCal = try SwiGLUNeuronImplantCore.calibrateReadGate(on: meanOn, off: meanOff)
        }
        let allOff = offSamples + protectedSamples
        return SwiGLUNeuronImplantCore.evaluateSelectivity(
            readVector: baseCal.readVector,
            onSamples: onSamples,
            offSamples: allOff.isEmpty ? [meanOff] : allOff
        )
    }

    private static func meanVector(_ samples: [[Float]], dimension: Int) -> [Float] {
        guard !samples.isEmpty else { return Array(repeating: 0, count: dimension) }
        var acc = Array(repeating: 0.0, count: dimension)
        for sample in samples {
            for i in 0 ..< min(dimension, sample.count) {
                acc[i] += Double(sample[i])
            }
        }
        let inv = 1.0 / Double(samples.count)
        return acc.map { Float($0 * inv) }
    }
}

extension MLXInferenceEngine {
    private static func resolveWriteDirection(
        _ commit: SteeringCommit,
        protectedIds: [[Int]],
        context: ModelContext
    ) throws -> [Float] {
        guard !protectedIds.isEmpty else { return commit.direction }
        let nullspace = try CognitiveNullspaceExtractor.residualNullspace(
            layer: commit.layer,
            prompts: protectedIds,
            maxRank: commit.nullspaceMaxRank,
            context: context
        )
        let projected = try nullspace.project(commit.direction)
        let energy = projected.reduce(0.0) { $0 + Double($1) * Double($1) }
        guard energy.isFinite, energy > 1e-16 else {
            throw BasaltError.invalidRequestStructure(details: "the steering direction lies entirely within the protected cognitive subspace")
        }
        return projected
    }

    private static func resolveDonorIndex(
        explicit: Int?,
        layer: Int,
        intermediate: Int,
        calibrationIds: [[Int]],
        context: ModelContext
    ) throws -> Int {
        if let explicit {
            guard (0 ..< intermediate).contains(explicit) else {
                throw BasaltError.invalidRequestStructure(
                    details: "swiglu_neuron: donorIndex \(explicit) is outside 0..<\(intermediate)"
                )
            }
            return explicit
        }
        let batches = calibrationIds.map { MLXArray($0.map(Int32.init)).reshaped(1, -1) }
        let report = try measureOutlierProfile(
            model: context.model,
            tokenBatches: batches,
            layerFilter: [layer],
            topDonorNeurons: 1
        )
        if let top = report.layers.first?.donorNeurons.first {
            return top.neuronIndex
        }
        return 0
    }

    private struct AutoScaleContext {
        let mlpPath: String
        let donorIndex: Int
        let read: [Float]
        let write: [Float]
        let gateSharpness: Float
        let maxCollateral: Float
        let posIds: [[Int]]
        let offIds: [[Int]]
        let context: ModelContext
    }

    private static func resolveImplantScale(
        commit: SteeringCommit,
        spec: SwiGLUNeuronSpec,
        sweep: AutoScaleContext
    ) throws -> Float {
        guard let candidates = spec.autoScaleCandidates, !candidates.isEmpty else {
            return commit.scale
        }
        return try sweepAutoScale(candidates: candidates, maxOffKL: commit.gate.maxKL, fallback: commit.scale, sweep: sweep)
    }

    private static func sweepAutoScale(
        candidates: [Float],
        maxOffKL: Float,
        fallback: Float,
        sweep: AutoScaleContext
    ) throws -> Float {
        let basePos = try sweep.posIds.map { try lastTokenLogProbs($0, context: sweep.context) }
        let baseOff = try sweep.offIds.map { try lastTokenLogProbs($0, context: sweep.context) }
        var trials: [AutoScaleTrial] = []
        for candidate in candidates {
            var scales: [String: Float] = [:]
            let execSpec = ImplantNeuronSpec(
                mlpModule: sweep.mlpPath,
                neuronIndex: sweep.donorIndex,
                read: MLXArray(sweep.read),
                write: MLXArray(sweep.write),
                gateSharpness: sweep.gateSharpness,
                scale: candidate,
                maxCollateralRelativeError: sweep.maxCollateral,
                index: 0
            )
            guard let report = try? EditOpExecutor.executeImplantNeuron(execSpec, on: sweep.context.model, loraScales: &scales) else {
                continue
            }
            defer {
                for backup in report.backups.reversed() {
                    try? backup.restore(in: sweep.context.model)
                }
                settle(sweep.context.model)
            }
            settle(sweep.context.model)
            var onKL: Float = 0
            for (ids, base) in zip(sweep.posIds, basePos) {
                let steered = try lastTokenLogProbs(ids, context: sweep.context)
                onKL += LogitDrift.metrics(logP: base, logQ: steered).klDivergence
            }
            var offMax: Float = 0
            for (ids, base) in zip(sweep.offIds, baseOff) {
                let steered = try lastTokenLogProbs(ids, context: sweep.context)
                offMax = max(offMax, LogitDrift.metrics(logP: base, logQ: steered).klDivergence)
            }
            trials.append(AutoScaleTrial(scale: candidate, onShift: onKL / Float(max(sweep.posIds.count, 1)), offMaxKL: offMax))
        }
        return SwiGLUNeuronImplantCore.selectAutoScale(trials: trials, maxOffKL: maxOffKL, fallback: fallback)
    }
}
