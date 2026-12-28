import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

enum GlimmerConversionGate {
    struct RawSourceDetection: Sendable {
        let sourceURL, resolvedSourceURL, sidecarDirectory: URL
        let configData: Data
        let ggufHeader: (header: GGUFHeaderInfo, fileSize: Int64)?
    }

    struct TextGeometry: Sendable {
        let attentionHeads, kvHeads, headDimensions: Int
        let layerRopeTheta: [Float]
        let qkScale: Float
        let prefersFP16: Bool
        let vocabulary: GlimmerVocabularyQuantization?
    }

    enum TargetKind: Sendable {
        case macaqAffine(bits: Int, groupSize: Int, hadamardBlock: Int)
        case macaqMXFP4(hadamardBlock: Int)
        case affine4g64
    }

    struct AdmittedPlan: Sendable {
        let request: ModelConversionRequest
        let sourceURL, resolvedSourceURL, sidecarDirectory: URL
        let sourceKind: MuseGlimmerSourceKind
        let targetKind: TargetKind
        let configData: Data
        let geometry: TextGeometry
        let isSourceVLM, textOnly: Bool
        let shards: [URL]
        let bytesBefore: Int64
        let alpha: Float
    }

    static func detect(sourceURL: URL) throws(BasaltError) -> RawSourceDetection? {
        let rawPath = sourceURL.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "unsafe checkpoint path")
        }
        if sourceURL.pathExtension.lowercased() == "gguf" {
            return try detectGGUFSource(sourceURL)
        }
        var st = Darwin.stat()
        guard Darwin.lstat(rawPath, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else { return nil }
        let cfgURL = sourceURL.appending(component: "config.json")
        var cfgStat = Darwin.stat()
        guard Darwin.lstat(cfgURL.path, &cfgStat) == 0 else { return nil }
        guard HubPathContainment.isContainedOrHubBlob(cfgURL, under: sourceURL),
              let resolvedCfg = HubPathContainment.canonicalPath(cfgURL.path) else {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: "config.json escapes checkpoint snapshot directory")
        }
        let cfgData = try PosixIO.readRegularFile(path: resolvedCfg, maxBytes: MuseGlimmerConversionGuard.maxConfigBytes)
        guard let json = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any],
              MuseGlimmerConversionGuard.isGlimmerConfig(json) else {
            return nil
        }
        return RawSourceDetection(
            sourceURL: sourceURL, resolvedSourceURL: sourceURL, sidecarDirectory: sourceURL,
            configData: cfgData, ggufHeader: nil)
    }

    static func admit(
        request: ModelConversionRequest,
        detected: RawSourceDetection,
        outputURL: URL
    ) throws(BasaltError) -> AdmittedPlan {
        try validateOutputPath(source: detected.sourceURL, output: outputURL)
        let targetKind = try validateTarget(request)
        guard let configJSON = (try? JSONSerialization.jsonObject(with: detected.configData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: detected.sourceURL.path, reason: "invalid muse_glimmer config.json")
        }
        let (textConfig, isSourceVLM) = try MuseGlimmerConversionGuard.validateConfigGeometry(
            data: detected.configData, json: configJSON, path: detected.sourceURL.path)
        let geometry = TextGeometry(
            attentionHeads: textConfig.attentionHeads, kvHeads: textConfig.kvHeads,
            headDimensions: textConfig.headDimensions, layerRopeTheta: textConfig.layerRopeTheta,
            qkScale: textConfig.qkScaleFactor,
            prefersFP16: UniversalSourceReader.detectDenseDType(configJSON) == "dense:f16",
            vocabulary: GlimmerVocabularyQuantization(
                targetKind, hiddenSize: textConfig.hiddenSize, tied: textConfig.tieWordEmbeddings))
        let alpha = request.alpha ?? 0.75
        if let gguf = detected.ggufHeader {
            try MuseGlimmerConversionGuard.inspectGGUF(
                header: gguf.header, fileSize: gguf.fileSize, path: detected.sourceURL.path, textConfig: textConfig)
            return AdmittedPlan(
                request: request, sourceURL: detected.sourceURL, resolvedSourceURL: detected.resolvedSourceURL,
                sidecarDirectory: detected.sidecarDirectory, sourceKind: .ggufFile(header: gguf.header, fileSize: gguf.fileSize),
                targetKind: targetKind, configData: detected.configData, geometry: geometry,
                isSourceVLM: false, textOnly: request.textOnly, shards: [], bytesBefore: gguf.fileSize, alpha: alpha)
        }
        let inspected = try MuseGlimmerSafetensorsInspector.inspect(
            in: detected.sourceURL, configData: detected.configData, configJSON: configJSON, textConfig: textConfig)
        return AdmittedPlan(
            request: request, sourceURL: detected.sourceURL, resolvedSourceURL: detected.resolvedSourceURL,
            sidecarDirectory: detected.sidecarDirectory, sourceKind: inspected.kind, targetKind: targetKind,
            configData: detected.configData, geometry: geometry, isSourceVLM: isSourceVLM,
            textOnly: request.textOnly, shards: inspected.shards, bytesBefore: inspected.bytesBefore, alpha: alpha)
    }
}

private extension GlimmerConversionGate {
    static func detectGGUFSource(_ sourceURL: URL) throws(BasaltError) -> RawSourceDetection? {
        let parent = sourceURL.deletingLastPathComponent()
        guard HubPathContainment.isContainedOrHubBlob(sourceURL, under: parent),
              let resolved = HubPathContainment.canonicalPath(sourceURL.path) else {
            throw .modelConfigurationInvalid(path: sourceURL.path, reason: "GGUF source escapes parent snapshot directory")
        }
        let (header, fileSize) = try readGGUFHeaderSafe(resolvedPath: resolved, displayPath: sourceURL.path)
        let archMatches: Bool = if case .string(let arch)? = header.metadata["general.architecture"] {
            arch.lowercased().contains("glimmer")
        } else {
            false
        }
        let siblingCfg = parent.appending(component: "config.json")
        var cfgStat = Darwin.stat()
        guard Darwin.lstat(siblingCfg.path, &cfgStat) == 0 else {
            if archMatches {
                throw .modelConfigurationInvalid(path: sourceURL.path, reason: "muse_glimmer GGUF conversion requires sibling config.json")
            }
            return nil
        }
        let cfgData = try HubPathContainment.readContainedFile(
            siblingCfg, under: parent, maxBytes: MuseGlimmerConversionGuard.maxConfigBytes)
        guard let json = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any],
              MuseGlimmerConversionGuard.isGlimmerConfig(json) else {
            return nil
        }
        return RawSourceDetection(
            sourceURL: sourceURL, resolvedSourceURL: URL(fileURLWithPath: resolved), sidecarDirectory: parent,
            configData: cfgData, ggufHeader: (header, fileSize))
    }

    static func readGGUFHeaderSafe(resolvedPath: String, displayPath: String) throws(BasaltError) -> (GGUFHeaderInfo, Int64) {
        let fd = try PosixIO.openRegularReadOnly(path: resolvedPath, allowSymlinks: false)
        let fileSize = Int64(try fd.stat().st_size)
        guard fileSize >= 24 else {
            throw .modelConfigurationInvalid(path: displayPath, reason: "GGUF file is missing or too small")
        }
        let maxHeader = Int(min(fileSize, Int64(MuseGlimmerConversionGuard.maxConfigBytes)))
        var limit = min(maxHeader, 65_536)
        while true {
            var buf = [UInt8](repeating: 0, count: limit)
            let readCount = buf.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(fd.rawValue, base, limit, 0)
            }
            guard readCount > 0 else {
                throw .modelConfigurationInvalid(path: displayPath, reason: "cannot read GGUF header")
            }
            do throws(BasaltError) {
                return (try GGUFHeaderInfo.parse(from: Data(buf.prefix(readCount)), fileSize: fileSize, path: displayPath), fileSize)
            } catch {
                if case .modelConfigurationInvalid(_, let reason) = error, reason.contains("truncated"), limit < maxHeader {
                    limit = min(maxHeader, limit * 4)
                    continue
                }
                throw error
            }
        }
    }

    static func validateOutputPath(source: URL, output: URL) throws(BasaltError) {
        let outPath = output.path
        guard !outPath.isEmpty, !outPath.contains("\0"),
              !outPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): unsafe output path")
        }
        let srcStd = source.standardizedFileURL.resolvingSymlinksInPath().path
        let outStd = output.standardizedFileURL.resolvingSymlinksInPath().path
        guard outStd != srcStd, !outStd.hasPrefix(srcStd + "/"), !srcStd.hasPrefix(outStd + "/") else {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): output path overlaps source")
        }
    }

    static func validateTarget(_ request: ModelConversionRequest) throws(BasaltError) -> TargetKind {
        guard request.adapter?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true else {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): adapter merging is not admitted in the Glimmer matrix")
        }
        let recipeName = (request.recipe ?? QuantizationRecipe.rtn.rawValue).lowercased()
        guard recipeName == QuantizationRecipe.rtn.rawValue else {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): unsupported recipe '\(recipeName)'")
        }
        try validateOptions(request)
        let block = request.hadamardBlock ?? 64
        guard block == 32 || block == 64 else {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): hadamard_block must be 32 or 64")
        }
        if let alpha = request.alpha, !alpha.isFinite || !(Float(0) ... Float(1)).contains(alpha) {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): alpha must be finite in [0, 1]")
        }
        switch request.target {
        case .macaqAffine(bits: 3, groupSize: 64): return .macaqAffine(bits: 3, groupSize: 64, hadamardBlock: block)
        case .macaqAffine(bits: 4, groupSize: 64): return .macaqAffine(bits: 4, groupSize: 64, hadamardBlock: block)
        case .macaqMXFP4: return .macaqMXFP4(hadamardBlock: block)
        case .affine(bits: 4, groupSize: 64): return .affine4g64
        default:
            throw .invalidRequestStructure(
                details: "convert(muse_glimmer): unsupported target '\(request.target.specString)'. Supported: macaq:affine:3:64, macaq:affine:4:64, macaq:mxfp4, affine:4:64")
        }
    }
}

private extension GlimmerConversionGate {
    static func validateOptions(_ request: ModelConversionRequest) throws(BasaltError) {
        guard request.surgery == nil, !request.moeFuseMean, !request.expertPack,
              request.clusterPeers.isEmpty, request.adapterInitOutput == nil else {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): unsupported surgery, MoE, cluster or adapter export option")
        }
        guard !request.pvTune || request.target.supportsPVTune,
              request.pvTeacher == nil || request.pvTune || request.macaqRefine || request.qatRefine else {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): teacher and tuning options require a supported refinement")
        }
    }
}
