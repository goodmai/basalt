import BasaltCore
import Darwin
import Foundation

package struct ConversionReadiness: Sendable, Equatable {
    package enum Mode: String, Sendable, Equatable {
        case directRequantize
        case streamingCanonicalDecode
        case residentQuantization
    }

    package let mode: Mode
    package let denseWorkingBytes: Int64
    package let isLargeDenseBF16: Bool
    package let stagingBlocker: String?
    package let advisoryNote: String?
}

extension UniversalModelConverter {
    package static let largeDenseBF16ThresholdBytes: Int64 = 50_000_000_000

    static func denseCopyBytes(_ detected: DetectedSourceCheckpoint) -> Int64 {
        Int64(exactly: (Double(detected.totalBytes) * 16 / max(1, detected.effectiveBPW)).rounded()) ?? .max
    }

    private static let canonicalStreamPrefixes = [
        "nf4:", "flatquant:", "lirquant:", "affine:", "lamq:", "uzu:", "strata:", "strata-sk:", "tfq:", "dense:", "fp8:", "mxfp6:",
        "hf:fp6_llm:", "hf:eetq:", "hf:quark:", "hf:quanto:", "hf:aqlm:", "hf:vptq:",
    ]

    private static let canonicalStreamExact: Set<String> = [
        "hf:mxfp8", "mxfp4", "mxfp8", "d4s4", "uzu", "hifloat4",
    ]

    static func streamsCanonicalOnDisk(_ format: String) -> Bool {
        canonicalStreamExact.contains(format)
            || format.hasPrefix("nvfp4")
            || UniversalSourceReader.isExternalHFQuantFormat(format)
            || canonicalStreamPrefixes.contains(where: { format.hasPrefix($0) })
    }

    static func isResidentTarget(_ target: QuantizationTarget) -> Bool {
        switch target {
        case .denseBF16, .denseFP16, .affine, .mixed, .mxfp4, .nvfp4, .nf4, .d4s4, .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4, .strataSK, .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6, .ggufKQuant:
            return false
        case .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqVectorCodebookV2, .macaqMXFP4, .macaqMoEBudget,
             .flatQuant, .lirQuant, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .gaugeRoPE, .tucker3dGaugeRoPE:
            return true
        }
    }

    static func isResidentRecipe(_ recipe: String?) -> Bool {
        let normalized = (recipe ?? "rtn").lowercased()
        return normalized == SINQRecipe.asinq.rawValue || normalized == SINQRecipe.moeRW.rawValue
    }

    package static func isResidentConversion(
        detected: DetectedSourceCheckpoint,
        target: QuantizationTarget,
        recipe: String? = nil,
        calibrated: Bool = false
    ) -> Bool {
        if calibrated || isResidentTarget(target) || isResidentRecipe(recipe) {
            return true
        }
        if needsCanonicalStaging(detected: detected, target: target),
           !streamsCanonicalOnDisk(detected.format) {
            return true
        }
        return false
    }

    static func stagingProblem(
        workingBytes: Int64,
        freeDiskBytes: Int64,
        totalRAMBytes: Int64,
        residentConversion: Bool = true
    ) -> String? {
        let need = ByteCountFormatter.string(fromByteCount: workingBytes, countStyle: .file)
        if workingBytes > freeDiskBytes {
            let free = ByteCountFormatter.string(fromByteCount: freeDiskBytes, countStyle: .file)
            return "convert: the source decodes to a \(need) dense working copy, but the temporary volume has \(free) free"
        }
        if residentConversion, Double(workingBytes) > Double(totalRAMBytes) * 0.88 {
            let ram = ByteCountFormatter.string(fromByteCount: totalRAMBytes, countStyle: .memory)
            return "convert: the \(need) dense working copy must stay resident while it is quantized, and this Mac has \(ram) of memory; convert on a Mac with more memory"
        }
        return nil
    }

    static func availableTemporaryBytes() -> Int64 {
        let tmp = FileManager.default.temporaryDirectory
        return (try? tmp.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? .max
    }

    static func checkStaging(_ detected: DetectedSourceCheckpoint, residentConversion: Bool = true) throws {
        if let problem = stagingProblem(
            workingBytes: denseCopyBytes(detected),
            freeDiskBytes: availableTemporaryBytes(),
            totalRAMBytes: Int64(ProcessInfo.processInfo.physicalMemory),
            residentConversion: residentConversion) {
            throw BasaltError.invalidRequestStructure(details: problem)
        }
    }

    package static func assessConversionReadiness(
        detected: DetectedSourceCheckpoint,
        target: QuantizationTarget,
        recipe: String? = nil,
        calibrated: Bool = false,
        freeDiskBytes: Int64 = availableTemporaryBytes(),
        totalRAMBytes: Int64 = Int64(ProcessInfo.processInfo.physicalMemory)
    ) -> ConversionReadiness {
        let denseBytes = denseCopyBytes(detected)
        let streamsCanonical = needsCanonicalStaging(detected: detected, target: target)
        let resident = isResidentConversion(
            detected: detected, target: target, recipe: recipe, calibrated: calibrated)
        let mode: ConversionReadiness.Mode = if streamsCanonical {
            .streamingCanonicalDecode
        } else if resident {
            .residentQuantization
        } else {
            .directRequantize
        }
        let isLarge = denseBytes >= largeDenseBF16ThresholdBytes
        let blocker = streamsCanonical
            ? stagingProblem(
                workingBytes: denseBytes, freeDiskBytes: freeDiskBytes,
                totalRAMBytes: totalRAMBytes, residentConversion: resident)
            : nil
        return ConversionReadiness(
            mode: mode,
            denseWorkingBytes: denseBytes,
            isLargeDenseBF16: isLarge,
            stagingBlocker: blocker,
            advisoryNote: largeCheckpointNote(
                denseBytes: denseBytes, isLarge: isLarge, mode: mode,
                resident: resident, targetSpec: target.specString))
    }

    private static func largeCheckpointNote(
        denseBytes: Int64,
        isLarge: Bool,
        mode: ConversionReadiness.Mode,
        resident: Bool,
        targetSpec: String
    ) -> String? {
        guard isLarge else { return nil }
        let sized = ByteCountFormatter.string(fromByteCount: denseBytes, countStyle: .file)
        switch mode {
        case .directRequantize:
            return "Large \(sized) BF16 checkpoint (>= 50 GB) uses direct streaming re-quantization without staging an extra dense working copy"
        case .residentQuantization:
            return "Large \(sized) checkpoint (>= 50 GB) uses resident Unified Memory calibration for \(targetSpec); ensure matching Unified Memory headroom"
        case .streamingCanonicalDecode:
            if resident {
                return "Source decodes to a \(sized) dense BF16 staging copy before resident quantization (>= 50 GB); prefer direct BF16 streaming re-quantization when a BF16 source is available, or ensure matching temporary disk and Unified Memory headroom"
            }
            return "Source streams through a \(sized) dense BF16 temporary staging copy on disk before streaming RTN quantization (>= 50 GB); ensure matching temporary disk headroom (Unified Memory stays bounded per shard)"
        }
    }
}

extension UniversalModelConverter {
    package static func encodeTrellisOrGSQTarget(
        request: ModelConversionRequest,
        workingSource: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        switch request.target {
        case .qtip(let bpw):
            guard let rate = QTIPRate(bpw: bpw) else {
                throw BasaltError.invalidRequestStructure(details: "convert: invalid QTIP bpw \(bpw)")
            }
            let res = try await QTIPNativeLoader.convertDirectory(
                source: workingSource, output: outputURL, rate: rate, calibrationText: request.calibrationText
            ) { onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: $0)) }
            return (res.shards, Int64(res.bytesAfter))
        case .qtipBudget(let bpw):
            let res = try await GSQRCOConverter.convertQTIPBudgetDirectory(
                source: workingSource, output: outputURL, targetBPW: bpw, calibrationText: request.calibrationText
            ) { onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: $0)) }
            return (res.shards, Int64(res.bytesAfter))
        case .gsqRCO(let bpw):
            let res = try await GSQRCOConverter.convertDirectory(
                source: workingSource, output: outputURL, targetBPW: bpw, calibrationText: request.calibrationText
            ) { onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: $0)) }
            return (res.shards, Int64(res.bytesAfter))
        case .ggufQ2_0:
            let res = try await GSQRCOConverter.convertFixedGGUFDirectory(
                source: workingSource, output: outputURL, type: .q2_0
            ) { onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: $0)) }
            return (res.shards, Int64(res.bytesAfter))
        default:
            return (1, 0)
        }
    }
}

extension UniversalModelConverter {
    static func shouldCleanPartialOutput(
        request: ModelConversionRequest, detected: DetectedSourceCheckpoint, sourceURL: URL, outputURL: URL
    ) throws(BasaltError) -> Bool {
        if detected.format == "gguf" {
            try validateEmptyOrNewOutputDirectory(outputURL, sourceURL: sourceURL)
            if request.target.isDense, request.adapter == nil,
               try effectiveContainerFormat(for: request, outputURL: outputURL) == .safetensors {
                return false
            }
        }
        return outputURL != sourceURL && PosixIO.lstat(path: outputURL.path) == nil
    }

    static func preflightGGUFKQuantArchitecture(
        target: QuantizationTarget, source: URL, detected: DetectedSourceCheckpoint
    ) throws(BasaltError) {
        guard case .ggufKQuant = target else { return }
        let format = detected.format
        guard format != "prism-hadamard", format != "d4s4", format != "uzu", !format.hasPrefix("uzu:") else { return }
        let configURL = source.appending(component: "config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else { return }
        _ = try GGUFHFNameMapper.resolveArchitecture(configURL: configURL)
    }

    static func plannedOutputBytes(
        _ detected: DetectedSourceCheckpoint, target: QuantizationTarget, budgetGB: Double?
    ) throws(BasaltError) -> Int64 {
        if case .mixed = target, let budgetGB {
            guard let bytes = ModelConversionRequest.budgetBytes(budgetGB) else {
                throw .invalidRequestStructure(details: "budget_gb must fit a positive Int64 byte count")
            }
            return bytes
        }
        let isSurgery = if case .tucker3dGaugeRoPE = target { true } else { false }
        let ratio = (target == .gaugeRoPE || isSurgery) ? 1 : target.effectiveBitsPerWeight / max(1, detected.effectiveBPW)
        guard let output = Int64(exactly: (Double(detected.totalBytes) * ratio).rounded()), output >= 0 else {
            throw .invalidRequestStructure(details: "conversion output exceeds the supported size")
        }
        return max(1_048_576, output)
    }

    static func residentPeakBytes(_ bytes: Int64, calibrated: Bool) throws(BasaltError) -> Int64 {
        let peak = Double(bytes) * (calibrated ? 2.1 : 1.35)
        guard let value = Int64(exactly: peak.rounded(.towardZero)), value >= 0 else {
            throw .invalidRequestStructure(details: "conversion peak memory exceeds the supported size")
        }
        return value
    }
}

extension UniversalModelConverter {
    package static func effectiveContainerFormat(
        for request: ModelConversionRequest,
        outputURL: URL
    ) throws(BasaltError) -> ModelContainerFormat {
        let ext = outputURL.pathExtension.lowercased()
        let inferred: ModelContainerFormat? = switch ext {
        case "bslt": .bslt
        case "strata": .strata
        default: nil
        }
        if let inferred, request.containerFormat != .safetensors, request.containerFormat != inferred {
            throw .invalidRequestStructure(
                details: "convert: container format '\(request.containerFormat.rawValue)' conflicts with output extension '.\(ext)'")
        }
        return inferred ?? request.containerFormat
    }

    package static func validateRecipeForTarget(_ request: ModelConversionRequest) throws(BasaltError) {
        let recipeName = (request.recipe ?? QuantizationRecipe.rtn.rawValue).lowercased()
        guard let recipe = QuantizationRecipe(rawValue: recipeName) else {
            throw .invalidRequestStructure(details: "convert: unknown recipe '\(request.recipe ?? "")'")
        }
        guard recipe.supports(target: request.target) else {
            throw .invalidRequestStructure(
                details: "convert: recipe '\(recipe.rawValue)' is not supported for target '\(request.target.specString)'")
        }
    }

    package static func preflightContainerAndOutput(
        request: ModelConversionRequest,
        outputURL: URL
    ) throws(BasaltError) -> ModelContainerFormat {
        try validateRecipeForTarget(request)
        let container = try effectiveContainerFormat(for: request, outputURL: outputURL)
        guard request.target.supports(container: container) else {
            throw .invalidRequestStructure(
                details: "convert: target '\(request.target.specString)' does not support container format '\(container.rawValue)'; use safetensors output")
        }
        if container == .bslt || container == .strata {
            try validatePackagedOutputDestination(outputURL, container: container)
        } else if case .strataSK = request.target {
            try validateEmptyOrNewOutputDirectory(outputURL)
        }
        return container
    }

    static func validatePackagedOutputDestination(
        _ outputURL: URL,
        container: ModelContainerFormat
    ) throws(BasaltError) {
        let isDirectFile = outputURL.pathExtension.lowercased() == container.rawValue
        var outStat = stat()
        let exists = Darwin.lstat(outputURL.path, &outStat) == 0
        if isDirectFile {
            guard !exists else {
                throw .invalidRequestStructure(
                    details: "convert: output path \(outputURL.path) already exists; choose a new path")
            }
            return
        }
        try validateEmptyOrNewOutputDirectory(outputURL)
    }

    package static func validateEmptyOrNewOutputDirectory(
        _ outputURL: URL,
        sourceURL: URL? = nil
    ) throws(BasaltError) {
        var outStat = stat()
        let outExists = Darwin.lstat(outputURL.path, &outStat) == 0
        if let sourceURL {
            try validateOutputDoesNotOverlapSource(
                outputURL: outputURL, sourceURL: sourceURL, outStat: outExists ? outStat : nil)
        }
        guard outExists else { return }
        guard (outStat.st_mode & S_IFMT) == S_IFDIR else {
            throw .invalidRequestStructure(
                details: "convert: output path \(outputURL.path) already exists and is not a directory")
        }
        let entries: [String]
        do {
            entries = try FileManager.default.contentsOfDirectory(atPath: outputURL.path)
        } catch {
            throw .invalidRequestStructure(
                details: "convert: cannot inspect output directory \(outputURL.path): \(error.localizedDescription)")
        }
        guard entries.isEmpty else {
            throw .invalidRequestStructure(
                details: "convert: output directory \(outputURL.path) is not empty; --out must name a new or empty directory")
        }
    }

    private static func validateOutputDoesNotOverlapSource(
        outputURL: URL,
        sourceURL: URL,
        outStat: stat?
    ) throws(BasaltError) {
        let srcPath = canonicalPathForGuard(sourceURL)
        let outPath = canonicalPathForGuard(outputURL)
        let overlaps = outPath == srcPath
            || outPath.hasPrefix(srcPath == "/" ? "/" : srcPath + "/")
            || srcPath.hasPrefix(outPath == "/" ? "/" : outPath + "/")
        if overlaps {
            throw .invalidRequestStructure(
                details: "convert: output directory \(outputURL.path) overlaps source \(sourceURL.path)")
        }
        if let outStat {
            var srcStat = stat()
            if Darwin.lstat(sourceURL.path, &srcStat) == 0,
               outStat.st_dev == srcStat.st_dev, outStat.st_ino == srcStat.st_ino {
                throw .invalidRequestStructure(
                    details: "convert: output directory \(outputURL.path) aliases source \(sourceURL.path)")
            }
        }
    }

    private static func canonicalPathForGuard(_ url: URL) -> String {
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
            resolved = resolved.appending(component: component)
        }
        let path = resolved.path
        return path.count > 1 && path.hasSuffix("/") ? String(path.dropLast()) : path
    }
}
