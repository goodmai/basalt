import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct PVTuneHeadroomAssessment: Sendable, Equatable {
    package let teacherWeightBytes: UInt64
    package let studentWeightBytes: UInt64
    package let activationHeadroomBytes: UInt64
    package let estimatedPeakBytes: UInt64
    package let physicalMemoryBytes: UInt64
    package let safeBudgetBytes: UInt64
    package let maxRAMFractionPercent: UInt64
    package let deficitBytes: UInt64
    package let remainingHeadroomBytes: UInt64
    package let overflowed: Bool
    package let admitted: Bool

    package var refusalReason: String? {
        guard !admitted else { return nil }
        if maxRAMFractionPercent == 0 || maxRAMFractionPercent > 100 {
            return "pv-tune: invalid RAM budget threshold \(maxRAMFractionPercent)% (must be in 1...100); refusing --pv-tune fail-closed"
        }
        if physicalMemoryBytes == 0 {
            return "pv-tune: host physical memory is 0 bytes; refusing --pv-tune fail-closed. Re-run RTN without --pv-tune or run on a higher-RAM Mac"
        }
        let peakText = overflowed ? ">\(Self.formatGiB(UInt64.max))" : Self.formatGiB(estimatedPeakBytes)
        return "pv-tune: estimated peak memory \(peakText) "
            + "(teacher \(Self.formatGiB(teacherWeightBytes)) + student \(Self.formatGiB(studentWeightBytes)) "
            + "+ headroom \(Self.formatGiB(activationHeadroomBytes))) exceeds safe "
            + "\(maxRAMFractionPercent)% budget \(Self.formatGiB(safeBudgetBytes)) of "
            + "\(Self.formatGiB(physicalMemoryBytes)) physical RAM; re-run RTN without --pv-tune, "
            + "pass a smaller --pv-teacher, or run on a higher-RAM Mac"
    }

    private static func formatGiB(_ bytes: UInt64) -> String {
        String(format: "%.2f GiB", Double(bytes) / 1_073_741_824.0)
    }
}

package enum PVTuneMemoryGuard {
    package static let defaultMaxRAMFractionPercent: UInt64 = 85
    package static let defaultActivationHeadroomPercent: UInt64 = 15
    package static let maxDefaultActivationHeadroomBytes: UInt64 = 4 * 1_073_741_824

    package static func defaultActivationHeadroomBytes(
        teacherWeightBytes: UInt64,
        studentWeightBytes: UInt64
    ) -> UInt64 {
        let larger = max(teacherWeightBytes, studentWeightBytes)
        guard larger > 0 else { return 0 }
        let scaled = (UInt128(larger) * UInt128(defaultActivationHeadroomPercent)) / 100
        return UInt64(min(scaled, UInt128(maxDefaultActivationHeadroomBytes)))
    }

    package static func assess(
        teacherWeightBytes: UInt64,
        studentWeightBytes: UInt64,
        activationHeadroomBytes: UInt64? = nil,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        maxRAMFractionPercent: UInt64 = defaultMaxRAMFractionPercent
    ) -> PVTuneHeadroomAssessment {
        let headroom = activationHeadroomBytes ?? defaultActivationHeadroomBytes(
            teacherWeightBytes: teacherWeightBytes,
            studentWeightBytes: studentWeightBytes)
        let validThreshold = maxRAMFractionPercent > 0 && maxRAMFractionPercent <= 100
        let exactPeak = UInt128(teacherWeightBytes) + UInt128(studentWeightBytes) + UInt128(headroom)
        let exactBudget: UInt128 = validThreshold
            ? (UInt128(physicalMemoryBytes) * UInt128(maxRAMFractionPercent)) / 100
            : 0
        let overflowed = exactPeak > UInt128(UInt64.max)
        let peakClamped = overflowed ? UInt64.max : UInt64(exactPeak)
        let budgetClamped = UInt64(min(exactBudget, UInt128(UInt64.max)))
        let admitted = physicalMemoryBytes > 0 && validThreshold && !overflowed && exactPeak <= exactBudget
        let deficit: UInt64 = exactPeak > exactBudget
            ? UInt64(min(exactPeak - exactBudget, UInt128(UInt64.max)))
            : 0
        let remaining: UInt64 = admitted ? UInt64(exactBudget - exactPeak) : 0
        return PVTuneHeadroomAssessment(
            teacherWeightBytes: teacherWeightBytes,
            studentWeightBytes: studentWeightBytes,
            activationHeadroomBytes: headroom,
            estimatedPeakBytes: peakClamped,
            physicalMemoryBytes: physicalMemoryBytes,
            safeBudgetBytes: budgetClamped,
            maxRAMFractionPercent: maxRAMFractionPercent,
            deficitBytes: deficit,
            remainingHeadroomBytes: remaining,
            overflowed: overflowed,
            admitted: admitted)
    }

    @discardableResult
    package static func enforce(
        teacherWeightBytes: UInt64,
        studentWeightBytes: UInt64,
        activationHeadroomBytes: UInt64? = nil,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        maxRAMFractionPercent: UInt64 = defaultMaxRAMFractionPercent
    ) throws(BasaltError) -> PVTuneHeadroomAssessment {
        let assessment = assess(
            teacherWeightBytes: teacherWeightBytes,
            studentWeightBytes: studentWeightBytes,
            activationHeadroomBytes: activationHeadroomBytes,
            physicalMemoryBytes: physicalMemoryBytes,
            maxRAMFractionPercent: maxRAMFractionPercent)
        guard assessment.admitted else {
            throw .invalidRequestStructure(
                details: assessment.refusalReason ?? "pv-tune: insufficient unified memory headroom")
        }
        return assessment
    }

    @discardableResult
    package static func enforce(
        teacherURL: URL,
        studentURL: URL,
        activationHeadroomBytes: UInt64? = nil,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        maxRAMFractionPercent: UInt64 = defaultMaxRAMFractionPercent
    ) throws(BasaltError) -> PVTuneHeadroomAssessment {
        try enforce(
            teacherWeightBytes: checkpointWeightBytes(at: teacherURL),
            studentWeightBytes: checkpointWeightBytes(at: studentURL),
            activationHeadroomBytes: activationHeadroomBytes,
            physicalMemoryBytes: physicalMemoryBytes,
            maxRAMFractionPercent: maxRAMFractionPercent)
    }

    package static func checkpointWeightBytes(at url: URL) -> UInt64 {
        let resolved = url.resolvingSymlinksInPath()
        if let attrs = try? FileManager.default.attributesOfItem(atPath: resolved.path),
           (attrs[.type] as? FileAttributeType) == .typeRegular,
           let size = attrs[.size] as? NSNumber {
            let bytes = size.int64Value
            return bytes > 0 ? UInt64(bytes) : 0
        }
        let dirBytes = UniversalSourceReader.directoryWeightBytes(url)
        return dirBytes > 0 ? UInt64(dirBytes) : 0
    }
}

extension PVTuner {
    package static let defaultCalibrationCorpus: String = {
        let block = """
        Swift 6.4 strict concurrency enforces actor isolation and Sendable value cores across module boundaries.
        func decodeQuantizedRow(packed: Span<UInt32>, scales: Span<Float16>, groupSize: Int) -> Float {
            var total: Float = 0
            for idx in packed.indices { total += Float(packed[idx] & 0x7) * Float(scales[idx / groupSize]) }
            return total
        }
        {"model":"gemma-4-26b-a4b","quantization":{"bits":3,"group_size":64,"mode":"affine"},"status":"ready"}
        When converting a quantized transformer checkpoint to three bits per weight, uniform round-to-nearest rounding
        shifts output logit distributions on outlier channels unless per-group scales and discrete codes are refined
        against top-K teacher log-probabilities on held-out sequences with monotone Kullback-Leibler rollback.
        """
        return Array(repeating: block, count: 64).joined(separator: "\n\n")
    }()

    package static func tune(
        _ model: any LanguageModel,
        train: [PVTeacherBatch],
        val: [PVTeacherBatch],
        config: PVTuneConfig,
        onStep: ((String) -> Void)? = nil
    ) throws -> PVTuneSummary {
        let startClock = ContinuousClock.now
        let root = model as Module
        let inProjTouch = root.parameters().flattened().filter { $0.0.hasSuffix("in_proj_qkv.weight") }
        if !inProjTouch.isEmpty {
            root.update(parameters: ModuleParameters.unflattened(inProjTouch))
            root.invalidateCompiledTraces()
        }
        let reversed = Array(Set(root.namedModules().compactMap { textBlockIndex($0.0) }).sorted().reversed())
        let stepSize = max(1, config.groupSizeBlocks)
        var groups = stride(from: 0, to: reversed.count, by: stepSize).map {
            Array(reversed[$0 ..< min(reversed.count, $0 + stepSize)])
        }
        if let cap = config.maxLayerGroups { groups = Array(groups.prefix(cap)) }
        let (trainBefore, valBefore) = (meanKL(model, Array(train.prefix(4))), meanKL(model, val))
        var (totalUpdated, completed) = (0, 0)
        defer {
            root.freeze()
            root.train(false)
            MLXInferenceEngine.settle(root)
            Memory.clearCache()
        }
        if config.globalContinuousSteps > 0, !reversed.isEmpty {
            var globalCfg = config
            globalCfg.continuousStepsPerGroup = max(2, config.globalContinuousSteps / max(1, (reversed.count + 9) / 10))
            for (wIdx, start) in stride(from: 0, to: reversed.count, by: 10).enumerated() {
                let winBlocks = Set(reversed[start ..< min(reversed.count, start + 10)])
                try runContinuousGroup(model, blocks: winBlocks, train: train, val: val, stepSeed: wIdx, config: globalCfg)
                Memory.clearCache()
            }
            onStep?("global-P done, valKL=\(String(format: "%.4f", meanKL(model, val)))")
        }
        for (groupIdx, blockGroup) in groups.enumerated() {
            try Task.checkCancellation()
            let blockSet = Set(blockGroup)
            let flipped = try runDiscreteGroup(model, blocks: blockSet, train: train, val: val, stepSeed: groupIdx + 1, config: config)
            totalUpdated += flipped
            try Task.checkCancellation()
            try runContinuousGroup(model, blocks: blockSet, train: train, val: val, stepSeed: groupIdx + 1, config: config)
            completed += 1
            Memory.clearCache()
            onStep?("group \(groupIdx + 1)/\(groups.count) flipped=\(flipped) valKL=\(String(format: "%.4f", meanKL(model, val)))")
        }
        let (trainAfter, valAfter) = (meanKL(model, Array(train.prefix(4))), meanKL(model, val))
        let elapsed = ContinuousClock.now - startClock
        let secs = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        let teacherTokens = (train.count + val.count) * (train.first?.seqLen ?? 0)
        return PVTuneSummary(
            trainKLBefore: trainBefore, trainKLAfter: trainAfter.isFinite ? trainAfter : trainBefore,
            valKLBefore: valBefore, valKLAfter: valAfter.isFinite ? valAfter : valBefore,
            totalUpdatedCodes: totalUpdated, completedGroups: completed, wallSeconds: secs, teacherTokens: teacherTokens)
    }

    package static func writeTunedShards(from model: Module, into directory: URL) throws -> Int {
        let updated = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let fm = FileManager.default
        let shardFiles = try fm.contentsOfDirectory(atPath: directory.path)
            .filter { $0.lowercased().hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
            .map { directory.appending(component: $0) }
        var rewritten = 0
        for shardURL in shardFiles {
            var arrays = try loadArrays(url: shardURL)
            var changed = false
            for (key, existing) in arrays {
                let stripped = key.hasPrefix("language_model.") ? String(key.dropFirst("language_model.".count)) : nil
                let prefixed = key.hasPrefix("language_model.") ? nil : "language_model.\(key)"
                guard let candidate = updated[key]
                    ?? stripped.flatMap({ updated[$0] })
                    ?? prefixed.flatMap({ updated[$0] }) else { continue }
                let fitsExact = candidate.shape == existing.shape && candidate.dtype == existing.dtype
                let fitsGlobalScale = key.hasSuffix(".global_scale") && candidate.size == existing.size && candidate.dtype == .float32
                guard fitsExact || fitsGlobalScale else { continue }
                arrays[key] = candidate
                rewritten += 1
                changed = true
            }
            guard changed else { continue }
            eval(Array(arrays.values))
            let tempURL = directory.appending(component: ".\(shardURL.lastPathComponent).pvtune.safetensors")
            try? fm.removeItem(at: tempURL)
            try save(arrays: arrays, metadata: ["format": "mlx"], url: tempURL)
            _ = try fm.replaceItemAt(shardURL, withItemAt: tempURL)
            Memory.clearCache()
        }
        return rewritten
    }

    package static func tuneLoadedStudent(
        _ studentContainer: ModelContainer,
        into output: URL,
        allBatches: [PVTeacherBatch],
        config: PVTuneConfig = PVTuneConfig(),
        onStep: (@Sendable (String) -> Void)? = nil
    ) async throws -> PVTuneSummary {
        guard allBatches.count >= 2 else {
            throw BasaltError.invalidRequestStructure(details: "pv-tune: calibration text is too short (need at least 2 teacher batches)")
        }
        let valCount = max(1, allBatches.count / 5)
        let trainBatches = Array(allBatches.dropLast(valCount))
        let valBatches = Array(allBatches.suffix(valCount))
        return try await studentContainer.performEvaluating(nonSendable: ()) { ctx, _ in
            var tuned = try tune(ctx.model, train: trainBatches, val: valBatches, config: config, onStep: onStep)
            tuned.rewrittenTensors = try writeTunedShards(from: ctx.model as Module, into: output)
            return tuned
        }
    }
}

extension PVTuner {
    package static func tuneConvertedDirectory(
        output: URL,
        teacher: URL,
        calibrationText: String? = nil,
        config: PVTuneConfig = PVTuneConfig(),
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        onStep: (@Sendable (String) -> Void)? = nil
    ) async throws -> PVTuneSummary {
        try PVTuneMemoryGuard.enforce(
            teacherURL: teacher,
            studentURL: output,
            physicalMemoryBytes: physicalMemoryBytes)
        let corpus = (calibrationText?.isEmpty == false ? calibrationText : nil) ?? defaultCalibrationCorpus
        let allBatches = try await collectTeacherCalibrationBatches(
            teacher: teacher, corpus: corpus, config: config)
        autoreleasepool { Memory.clearCache() }
        let studentEngine = MLXInferenceEngine(.conversion)
        defer { await withTaskCancellationShield { await studentEngine.unload(); Memory.clearCache() } }
        try await studentEngine.load(modelPath: output.path)
        let tuned: PVTuneSummary
        do {
            guard let studentContainer = await studentEngine.container else { throw BasaltError.modelNotLoaded }
            tuned = try await tuneLoadedStudent(
                studentContainer, into: output, allBatches: allBatches, config: config, onStep: onStep)
        }
        return tuned
    }

    private static func collectTeacherCalibrationBatches(
        teacher: URL,
        corpus: String,
        config: PVTuneConfig
    ) async throws -> [PVTeacherBatch] {
        let teacherEngine = MLXInferenceEngine(.conversion)
        defer { await withTaskCancellationShield { await teacherEngine.unload(); Memory.clearCache() } }
        try await teacherEngine.load(modelPath: teacher.path)
        let batches: [PVTeacherBatch]
        do {
            guard let teacherContainer = await teacherEngine.container else { throw BasaltError.modelNotLoaded }
            batches = await collectTeacherBatches(
                teacherContainer, texts: corpus, count: max(4, config.calibrationBatches), seqLen: 128, topK: 64)
        }
        return batches
    }
}
