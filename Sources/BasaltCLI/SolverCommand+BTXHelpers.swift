import ArgumentParser
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Darwin
import Foundation
import MLX

struct SolverBTXLoadedTeacher {
    let spec: SolverBTXAdapterSpec
    let layers: [SolverBTXExpertDoRAAdapter]
}

enum SolverBTXCLIHelpers {
    static let adapterSpecFilename = "adapter_spec.json"
    static let adapterWeightsFilename = "adapter.safetensors"
    static let maxSpecBytes = 1024 * 1024
    static let maxBiasMeanResidual: Float = 1e-4

    static func validatePath(_ raw: String, flagName: String) throws {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw ValidationError("\(flagName) must be a non-empty path")
        }
        guard !trimmed.split(separator: "/").contains("..") else {
            throw ValidationError("\(flagName) cannot contain '..' path traversal")
        }
    }

    static func resolvedURL(for rawPath: String) -> URL {
        URL(fileURLWithPath: (rawPath as NSString).expandingTildeInPath).standardizedFileURL
    }

    static func loadStrictV4Checkpoint(at rawPath: String, flagName: String = "--checkpoint") throws -> LoadedTSV4DualRouterCheckpoint {
        try validatePath(rawPath, flagName: flagName)
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let dir = resolvedURL(for: trimmed)
        let dirFD = Darwin.open(dir.path, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        guard dirFD >= 0 else {
            throw ValidationError("Unable to open checkpoint directory '\(trimmed)'")
        }
        defer { _ = Darwin.close(dirFD) }
        var extStat = stat()
        if Darwin.fstatat(dirFD, SolverDomainAdapterMerger.configFilename, &extStat, AT_SYMLINK_NOFOLLOW) == 0 {
            throw TSV4CheckpointError.unexpectedExternalAdapters(schemaVersion: 4)
        }
        return try SolverDualRouterV4Loader.load(from: dir)
    }

    static func validateOutputDirectory(outputURL: URL, inputURLs: [URL]) throws {
        let outCanonical = normalizedCanonicalPath(for: outputURL)
        var outStat = stat()
        let outExists = Darwin.lstat(outputURL.path, &outStat) == 0
        if outExists {
            guard (outStat.st_mode & S_IFMT) == S_IFDIR else {
                throw ValidationError("--output must be a directory and cannot be a symlink or file")
            }
            let contents = try FileManager.default.contentsOfDirectory(atPath: outputURL.path)
            guard contents.isEmpty else {
                throw ValidationError("--output directory must be empty to prevent overwriting existing files")
            }
        }
        for inputURL in inputURLs {
            let inCanonical = normalizedCanonicalPath(for: inputURL)
            if outCanonical == inCanonical {
                throw ValidationError("--output cannot alias an input checkpoint or teacher directory")
            }
            if outCanonical == "/" || inCanonical.hasPrefix(outCanonical + "/") {
                throw ValidationError("--output cannot be an ancestor of an input checkpoint or teacher directory")
            }
            if inCanonical == "/" || outCanonical.hasPrefix(inCanonical + "/") {
                throw ValidationError("--output cannot be inside an input checkpoint or teacher directory")
            }
            var inStat = stat()
            if outExists, Darwin.lstat(inputURL.path, &inStat) == 0,
               outStat.st_dev == inStat.st_dev, outStat.st_ino == inStat.st_ino {
                throw ValidationError("--output cannot alias an input checkpoint or teacher directory")
            }
        }
    }

    static func promoteStagedDirectory(from stagingURL: URL, to outputURL: URL) throws {
        let fm = FileManager.default
        var outStat = stat()
        if Darwin.lstat(outputURL.path, &outStat) == 0 {
            guard (outStat.st_mode & S_IFMT) == S_IFDIR else {
                throw ValidationError("--output must be a directory and cannot be a symlink or file")
            }
            guard Darwin.rmdir(outputURL.path) == 0 else {
                throw ValidationError("--output directory must be empty to prevent overwriting existing files")
            }
            do {
                try fm.moveItem(at: stagingURL, to: outputURL)
            } catch {
                _ = Darwin.mkdir(outputURL.path, 0o700)
                throw error
            }
        } else {
            try fm.moveItem(at: stagingURL, to: outputURL)
        }
    }

    private static func normalizedCanonicalPath(for url: URL) -> String {
        var current = url.standardizedFileURL
        var suffix: [String] = []
        var st = stat()
        while Darwin.lstat(current.path, &st) != 0 {
            let leaf = current.lastPathComponent
            let parent = current.deletingLastPathComponent()
            if parent.path == current.path { break }
            suffix.append(leaf)
            current = parent
        }
        var resolved = current.resolvingSymlinksInPath().standardizedFileURL
        for component in suffix.reversed() {
            resolved = resolved.appending(path: component)
        }
        var path = resolved.standardizedFileURL.path
        while path.count > 1, path.hasSuffix("/") {
            path.removeLast()
        }
        return path
    }

    static func loadTeachers(paths: [String], config: TSV4DualRouterConfig) throws -> [SolverBTXLoadedTeacher] {
        try paths.map { try loadTeacher(at: $0, layerCount: config.condLayers) }
    }

    static func loadTeacher(at rawPath: String, layerCount: Int) throws -> SolverBTXLoadedTeacher {
        try validatePath(rawPath, flagName: "--teacher")
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let dir = resolvedURL(for: trimmed)
        let specData = try readRegularFile(at: dir.appending(path: adapterSpecFilename).path, maxBytes: maxSpecBytes)
        let spec = try JSONDecoder().decode(SolverBTXAdapterSpec.self, from: specData)
        try spec.validate()
        let weightsPath = dir.appending(path: adapterWeightsFilename).path
        let weightsData = try readRegularFile(at: weightsPath, maxBytes: 256 * 1024 * 1024)
        let tempURL = FileManager.default.temporaryDirectory.appending(path: "btx-teacher-\(UUID().uuidString).safetensors")
        try PosixIO.writeAtomic(data: weightsData, to: tempURL, mode: 0o600)
        defer { try? FileManager.default.removeItem(at: tempURL) }
        let arrays = try MLX.loadArrays(url: tempURL)
        let layers = try (0 ..< layerCount).map { i in
            let p = "blocks.\(i)"
            return SolverBTXExpertDoRAAdapter(
                spec: spec, gate: try projection(from: arrays, keyPrefix: "\(p).gate_proj", spec: spec),
                up: try projection(from: arrays, keyPrefix: "\(p).up_proj", spec: spec),
                down: try projection(from: arrays, keyPrefix: "\(p).down_proj", spec: spec)
            )
        }
        return SolverBTXLoadedTeacher(spec: spec, layers: layers)
    }

    static func buildAdaptersByLayer(
        plan: SolverBTXUpcyclingPlan, teachers: [SolverBTXLoadedTeacher], layerCount: Int
    ) -> [[Int: SolverBTXExpertDoRAAdapter]] {
        let byDomain = Dictionary(uniqueKeysWithValues: teachers.map { ($0.spec.domain, $0) })
        return (0 ..< layerCount).map { layerIdx in
            Dictionary(uniqueKeysWithValues: plan.slotAssignments.compactMap { a in
                byDomain[a.domain].map { (a.slotIndex, $0.layers[layerIdx]) }
            })
        }
    }

    static func encodeJSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        return try encoder.encode(value)
    }

    static func printJSON<T: Encodable>(_ value: T) throws {
        print(String(decoding: try encodeJSON(value), as: UTF8.self))
    }

    private static func projection(
        from arrays: [String: MLXArray], keyPrefix: String, spec: SolverBTXAdapterSpec
    ) throws -> SolverBTXProjectionDoRA {
        guard let loraA = arrays["\(keyPrefix).lora_a"] else {
            throw SolverBTXUpcyclingError.invalidManifest("missing tensor '\(keyPrefix).lora_a' in teacher '\(spec.adapterName)'")
        }
        guard let loraB = arrays["\(keyPrefix).lora_b"] else {
            throw SolverBTXUpcyclingError.invalidManifest("missing tensor '\(keyPrefix).lora_b' in teacher '\(spec.adapterName)'")
        }
        return SolverBTXProjectionDoRA(loraA: loraA, loraB: loraB, doraMagnitude: arrays["\(keyPrefix).dora_m"])
    }

    private static func openRegularFile(at path: String) throws -> (FileHandle, Int64) {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw TSV4CheckpointError.missingFile(path) }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
            throw ValidationError("Input '\(path)' is not a regular file")
        }
        return (handle, Int64(statBuf.st_size))
    }

    private static func readRegularFile(at path: String, maxBytes: Int) throws -> Data {
        let (handle, fileSize) = try openRegularFile(at: path)
        guard fileSize <= Int64(maxBytes) else { throw ValidationError("Input '\(path)' exceeds \(maxBytes) byte limit") }
        let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
        guard data.count <= maxBytes else { throw ValidationError("Input '\(path)' exceeds \(maxBytes) byte limit") }
        return data
    }
}

extension SolverBTXCLIHelpers {
    struct ForwardCheckResult { let finite, shapesValid: Bool; let telemetry: [TSV4RouterTelemetry]; let failures: [String] }
    struct BiasCheckResult { let valid: Bool; let maxResidual, maxMagnitude: Float; let failures: [String] }
    struct ParityCheckResult { let maxDiff: Float?; let passed: Bool; let failures: [String] }

    static func calibrationBatch(for config: TSV4DualRouterConfig) throws -> (tokens: MLXArray, goals: MLXArray) {
        if config.observationLength == UnifiedSolverToken.observationLength,
           config.goalLength == UnifiedSolverToken.goalLength,
           config.vocabSize == UnifiedSolverToken.vocabSize,
           config.goalVocabSize == UnifiedSolverToken.goalVocabSize {
            var rubik = try UnifiedRubikEnv(size: 3)
            _ = rubik.scramble(depth: 4, seed: 42)
            let chess = UnifiedBoardEnv(chess: Chess())
            let bg = BackgammonNardeEnv(variant: .shortBackgammon)
            let obs = [rubik.observation, chess.observation, bg.observationTokens()].flatMap { $0.map(Int32.init) }
            let goals = [rubik.goalTokens(solverToMove: true), chess.goalTokens(solverToMove: true), bg.goalTokens(solverToMove: true)].flatMap { $0.map(Int32.init) }
            return (MLXArray(obs).reshaped(3, UnifiedSolverToken.observationLength), MLXArray(goals).reshaped(3, UnifiedSolverToken.goalLength))
        }
        let obs = (0 ..< 3 * config.observationLength).map { Int32(($0 * 17 + 3) % max(1, config.vocabSize)) }
        let goals = (0 ..< 3 * config.goalLength).map { Int32(($0 * 13 + 5) % max(1, config.goalVocabSize)) }
        return (MLXArray(obs).reshaped(3, config.observationLength), MLXArray(goals).reshaped(3, config.goalLength))
    }

    static func calibrateLoadBias(model: SolverDualRouterV4Model, steps: Int) throws {
        let batch = try calibrationBatch(for: model.config)
        for _ in 0 ..< steps {
            let out = model.forwardUnmasked(tokens: batch.tokens, goalTokens: batch.goals, updateLoadBias: false)
            eval(out.layerMoEOutputs.map(\.selectedIndices))
            _ = model.updateAllLoadBiases(from: out.layerMoEOutputs)
        }
    }

    static func evaluateRouterStats(
        model: SolverDualRouterV4Model
    ) throws -> (bias: BiasCheckResult, maxViolation: Double, totalDead: Int) {
        let batch = try calibrationBatch(for: model.config)
        let out = model.forwardUnmasked(tokens: batch.tokens, goalTokens: batch.goals, updateLoadBias: false)
        eval(out.layerMoEOutputs.map(\.selectedIndices))
        let telemetry = model.perLayerTelemetry(from: out.layerMoEOutputs)
        return (checkLoadBias(model: model), telemetry.reduce(0.0) { max($0, $1.loadBalanceViolation) }, telemetry.reduce(0) { $0 + $1.deadExpertCount })
    }

    static func checkForward(model: SolverDualRouterV4Model) throws -> ForwardCheckResult {
        let batch = try calibrationBatch(for: model.config)
        let out = model.forwardUnmasked(tokens: batch.tokens, goalTokens: batch.goals, updateLoadBias: false)
        let tensors = forwardTensors(out)
        eval(tensors + out.layerMoEOutputs.map(\.selectedIndices))
        let shapesValid = forwardShapesMatch(out, config: model.config, batchSize: 3)
        let finite = tensors.allSatisfy(isFinite)
        var failures: [String] = []
        if !shapesValid { failures.append("forward output tensor shapes do not match v4 config") }
        if !finite { failures.append("forward output contains non-finite values") }
        if finite, shapesValid {
            if !MLX.sum(out.policyProbs, axis: -1).asArray(Float.self).allSatisfy({ abs($0 - 1.0) <= 1e-4 }) { failures.append("policyProbs rows do not sum to 1") }
            if !out.value.asArray(Float.self).allSatisfy({ $0 >= -1.0 - 1e-5 && $0 <= 1.0 + 1e-5 }) { failures.append("value head outputs outside [-1, 1]") }
        }
        return ForwardCheckResult(finite: finite, shapesValid: shapesValid, telemetry: model.perLayerTelemetry(from: out.layerMoEOutputs), failures: failures)
    }

    static func checkLoadBias(model: SolverDualRouterV4Model) -> BiasCheckResult {
        var maxResidual: Float = 0
        var maxMagnitude: Float = 0
        var failures: [String] = []
        for (idx, block) in model.blocks.enumerated() {
            let bias = block.moe.routerLoadBias
            guard bias.count == model.config.numRoutedExperts, bias.allSatisfy(\.isFinite) else {
                failures.append("blocks.\(idx).moe.routerLoadBias has invalid length or non-finite entries")
                continue
            }
            let absMean = Float(abs(bias.reduce(0.0) { $0 + Double($1) } / Double(bias.count)))
            let maxMag = bias.reduce(Float(0)) { max($0, abs($1)) }
            maxResidual = max(maxResidual, absMean); maxMagnitude = max(maxMagnitude, maxMag)
            if absMean > maxBiasMeanResidual { failures.append("blocks.\(idx).moe.routerLoadBias mean residual \(absMean) exceeds \(maxBiasMeanResidual)") }
            if maxMag > model.config.maxRouterLoadBias + 1e-5 { failures.append("blocks.\(idx).moe.routerLoadBias magnitude \(maxMag) exceeds \(model.config.maxRouterLoadBias)") }
        }
        return BiasCheckResult(valid: failures.isEmpty, maxResidual: maxResidual, maxMagnitude: maxMagnitude, failures: failures)
    }
}

extension SolverBTXCLIHelpers {
    static func verifyTeacherParity(
        checkpoint: LoadedTSV4DualRouterCheckpoint, basePath: String, teacherPaths: [String], parityTolerance: Float
    ) throws -> ParityCheckResult {
        let base = try loadStrictV4Checkpoint(at: basePath)
        guard base.config.condLayers == checkpoint.config.condLayers,
              base.config.latentDimensions == checkpoint.config.latentDimensions,
              base.config.moeIntermediateSize == checkpoint.config.moeIntermediateSize,
              base.config.numRoutedExperts == checkpoint.config.numRoutedExperts else {
            return ParityCheckResult(maxDiff: nil, passed: false, failures: ["base and checkpoint dimensions do not match"])
        }
        let teachers = try loadTeachers(paths: teacherPaths, config: checkpoint.config)
        let plan = try SolverBTXUpcyclingPlanner.planDefault(
            routerDims: SolverBTXRouterDims(config: checkpoint.config), adapters: teachers.map(\.spec)
        )
        let expectedFamilies = plan.slotAssignments.sorted { $0.slotIndex < $1.slotIndex }.map(\.macroFamily.tsv4Family)
        var failures = checkpoint.manifest.btxPacking
            .filter { $0.familySlotAssignments != expectedFamilies }
            .map { "btxPacking family slot assignments mismatch at \($0.layerPrefix)" }
        let byDomain = Dictionary(uniqueKeysWithValues: teachers.map { ($0.spec.domain, $0) })
        var maxDiff: Float = 0
        for layerIdx in 0 ..< checkpoint.config.condLayers {
            let layerCheck = try checkLayerParity(
                checkpoint: checkpoint.model, base: base.model, layerIdx: layerIdx,
                plan: plan, byDomain: byDomain, parityTolerance: parityTolerance
            )
            guard let layerMax = layerCheck.maxDiff else {
                return ParityCheckResult(maxDiff: nil, passed: false, failures: failures + layerCheck.failures)
            }
            maxDiff = Swift.max(maxDiff, layerMax)
            failures.append(contentsOf: layerCheck.failures)
        }
        return ParityCheckResult(maxDiff: maxDiff, passed: failures.isEmpty, failures: failures)
    }

    private static func checkLayerParity(
        checkpoint: SolverDualRouterV4Model, base: SolverDualRouterV4Model, layerIdx: Int,
        plan: SolverBTXUpcyclingPlan, byDomain: [SolverBTXDomain: SolverBTXLoadedTeacher], parityTolerance: Float
    ) throws -> ParityCheckResult {
        let baseExpert = SolverBTXBaseExpertWeights(expert: base.blocks[layerIdx].moe.sharedExperts[0])
        let x = MLXRandom.normal([4, checkpoint.config.latentDimensions], dtype: .float32, key: MLXRandom.key(UInt64(1367 + layerIdx * 97)))
        let ones = MLXArray.ones([4, 1], dtype: .float32)
        var maxDiff: Float = 0
        var failures: [String] = []
        for assignment in plan.slotAssignments {
            guard let teacher = byDomain[assignment.domain] else {
                failures.append("missing teacher for domain \(assignment.domain.rawValue)")
                continue
            }
            let folded = try SolverBTXUpcycler.foldExpert(
                base: baseExpert, adapter: teacher.layers[layerIdx],
                label: "verify.blocks.\(layerIdx).slot_\(assignment.slotIndex)"
            )
            let diff = compareSlot(
                switchMLP: checkpoint.blocks[layerIdx].moe.switchMLP,
                slot: assignment.slotIndex, folded: folded, x: x, ones: ones
            )
            guard diff.isFinite else {
                return ParityCheckResult(maxDiff: nil, passed: false, failures: ["non-finite parity diff at layer \(layerIdx) slot \(assignment.slotIndex)"])
            }
            maxDiff = Swift.max(maxDiff, diff)
            if diff > parityTolerance {
                failures.append("layer \(layerIdx) slot \(assignment.slotIndex) diff \(diff) exceeds tolerance \(parityTolerance)")
            }
        }
        return ParityCheckResult(maxDiff: maxDiff, passed: failures.isEmpty, failures: failures)
    }

    private static func compareSlot(
        switchMLP: SolverSwitchGLU, slot: Int, folded: TSV4BTXExpertWeights, x: MLXArray, ones: MLXArray
    ) -> Float {
        let gateW = switchMLP.gateProj.weight[slot].asType(.float32)
        let upW = switchMLP.upProj.weight[slot].asType(.float32)
        let downW = switchMLP.downProj.weight[slot].asType(.float32)
        let idx = MLXArray([Int32](repeating: Int32(slot), count: 4)).reshaped(4, 1)
        let actual = switchMLP(x, indices: idx, weights: ones)
        let g = matmul(x, folded.gateWeight.asType(.float32).swappedAxes(-1, -2))
        let u = matmul(x, folded.upWeight.asType(.float32).swappedAxes(-1, -2))
        let expected = matmul((g * MLX.sigmoid(g)) * u, folded.downWeight.asType(.float32).swappedAxes(-1, -2))
        eval(gateW, upW, downW, actual, expected)
        guard [gateW, upW, downW, actual, expected].allSatisfy(isFinite) else { return .nan }
        let dGate = MLX.max(MLX.abs(gateW - folded.gateWeight)).item(Float.self)
        let dUp = MLX.max(MLX.abs(upW - folded.upWeight)).item(Float.self)
        let dDown = MLX.max(MLX.abs(downW - folded.downWeight)).item(Float.self)
        let dFwd = MLX.max(MLX.abs(actual - expected)).item(Float.self)
        return Swift.max(Swift.max(dGate, dUp), Swift.max(dDown, dFwd))
    }

    private static func forwardTensors(_ out: DualRouterV4ForwardOutput) -> [MLXArray] {
        var tensors: [MLXArray] = [
            out.pooledLatent, out.operatorVector, out.policyLogits, out.policyProbs, out.value,
            out.cubelessEquityLogits, out.cubelessEquity5, out.cubelessEquityScalar, out.effectiveValue,
            out.macroOutput.familyLogits, out.macroOutput.headLogits, out.macroOutput.macroSlotBias,
        ]
        for layer in out.layerMoEOutputs { tensors.append(contentsOf: [layer.output, layer.cleanScores, layer.mixtureWeights, layer.entropy]) }
        return tensors
    }

    private static func forwardShapesMatch(_ out: DualRouterV4ForwardOutput, config: TSV4DualRouterConfig, batchSize: Int) -> Bool {
        let d = config.latentDimensions
        let b = batchSize
        let s = config.observationLength
        let expected: [(MLXArray, [Int])] = [
            (out.pooledLatent, [b, d]), (out.operatorVector, [b, config.operatorDimensions]),
            (out.policyLogits, [b, config.actionCount]), (out.policyProbs, [b, config.actionCount]),
            (out.value, [b]), (out.cubelessEquityLogits, [b, 5]), (out.cubelessEquity5, [b, 5]),
            (out.cubelessEquityScalar, [b]), (out.effectiveValue, [b]),
            (out.macroOutput.familyLogits, [b, config.macroFamilyCount]),
            (out.macroOutput.headLogits, [b, config.headFamilyCount]),
            (out.macroOutput.macroSlotBias, [b, config.numRoutedExperts]),
        ]
        guard expected.allSatisfy({ $0.0.shape == $0.1 }), out.layerMoEOutputs.count == config.condLayers else { return false }
        return out.layerMoEOutputs.allSatisfy { layer in
            layer.output.shape == [b, s, d] && layer.cleanScores.shape == [b, s, config.numRoutedExperts]
                && layer.selectedIndices.shape == [b, s, config.tokenTopK]
                && layer.mixtureWeights.shape == [b, s, config.tokenTopK] && layer.entropy.shape == [b, s]
        }
    }

    private static func isFinite(_ array: MLXArray) -> Bool {
        array.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
    }
}
