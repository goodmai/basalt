import BasaltEnvs
import BasaltSolver
import Foundation

extension DraughtsNNUETrainer {
    public static func samplesFromCorpusRecords(
        _ records: [DraughtsCorpusRecord],
        cpScale: Float = 410.0,
        checkersCpScale: Float? = nil,
        tierWeights: DraughtsCorpusTierWeights = .default
    ) throws(DraughtsNNUETrainerError) -> (draughts100: [DraughtsNNUETrainSample], checkers: [DraughtsNNUETrainSample]) {
        guard cpScale.isFinite, cpScale > 0 else { throw .invalidConfig("cpScale must be finite and positive") }
        let chkScale = checkersCpScale ?? (cpScale == 410.0 ? 240.0 : cpScale)
        guard chkScale.isFinite, chkScale > 0 else { throw .invalidConfig("checkersCpScale must be finite and positive") }
        do { try tierWeights.validate() } catch { throw .invalidConfig(error.description) }
        var d100: [DraughtsNNUETrainSample] = []
        var chk: [DraughtsNNUETrainSample] = []
        for record in records {
            let activeScale = record.variant == .draughts100 ? cpScale : chkScale
            let (cp, z) = try resolveTargets(record: record, cpScale: activeScale)
            let w = tierWeights.weight(for: record.tier)
            do {
                if record.variant == .draughts100 {
                    d100.append(.from(position: try Draughts100(pdn: record.pdn), teacherEvalCp: cp, outcomeZ: z, weight: w))
                } else {
                    chk.append(.from(position: try Checkers(pdn: record.pdn), teacherEvalCp: cp, outcomeZ: z, weight: w))
                }
            } catch { throw .invalidSample("Failed to parse PDN for record '\(record.id)'") }
        }
        return (d100, chk)
    }

    static func maxQuantErrorCp(
        model: DraughtsVariantNNUEModel,
        variant: DraughtsVariantNNUE,
        samples: [DraughtsNNUETrainSample]
    ) throws(DraughtsNNUETrainerError) -> Float {
        let probe = Array(samples.prefix(64))
        let floatScores = try model.evaluateFloatCp(samples: probe)
        var maxErr: Float = 0
        for (idx, sample) in probe.enumerated() {
            let intScore = Float(evaluateFeatureSample(variant: variant, features: sample.features))
            maxErr = max(maxErr, abs(floatScores[idx] - intScore))
        }
        return maxErr
    }

    private static func evaluateFeatureSample(variant: DraughtsVariantNNUE, features: DraughtsNNUEFeatures) -> Int {
        var acc = DraughtsNNUEAccumulator(activeVecs: variant.spec.hiddenVecs)
        acc.reset(bias: variant.featureBias)
        variant.featureWeights.withUnsafeBufferPointer { weights in
            for idx in features.stm { acc.addFeature(idx, toSTM: true, weights: weights) }
            for idx in features.nstm { acc.addFeature(idx, toSTM: false, weights: weights) }
        }
        return variant.evaluate(accumulator: acc, totalPieces: features.totalPieces)
    }

    private static func resolveTargets(record: DraughtsCorpusRecord, cpScale: Float) throws(DraughtsNNUETrainerError) -> (cp: Float, z: Float) {
        if let cp = record.teacherCP {
            guard cp.isFinite else { throw .nonFiniteValue("record '\(record.id)' teacher_cp") }
            let z = record.wdl?.expectedScore ?? Float(1.0 / (1.0 + exp(-Double(cp) / Double(cpScale))))
            guard z.isFinite, (0 ... 1).contains(z) else { throw .nonFiniteValue("record '\(record.id)' outcomeZ") }
            return (cp, z)
        }
        guard let wdl = record.wdl else { throw .invalidSample("Record '\(record.id)' lacks both teacher_cp and wdl") }
        let z = wdl.expectedScore
        guard z.isFinite, (0 ... 1).contains(z) else { throw .nonFiniteValue("record '\(record.id)' wdl") }
        let p = min(0.99, max(0.01, Double(z)))
        return (Float(Double(cpScale) * log(p / (1.0 - p))), z)
    }
}
