import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension LAMQQuantPlan: ExpressibleByArgument {
    public init?(argument: String) {
        guard let parsed = try? LAMQQuantPlan.parse(argument) else { return nil }
        self = parsed
    }
}

struct LAMQConvertOptions: ParsableArguments {
    @Option(name: .customLong("quant-plan"), help: "LAMQ bit-allocation plan (#1389): uniform (default), knapsack, or accuracy-first")
    var quantPlan: LAMQQuantPlan?

    @Flag(name: .customLong("embed-buckets"), help: "LAMQ frequency-bucketed mixed-width embeddings (#1389)")
    var embedBuckets = false

    @Option(name: .customLong("flash-split"), help: "LAMQ flash-split hot RAM fraction in (0, 1] writing split.json (#1389)")
    var flashSplit: Double?

    func validate(target: QuantizationTarget) throws {
        let req = LAMQConversionOptions(
            quantPlan: quantPlan ?? .uniform,
            embedBuckets: embedBuckets,
            flashSplitHotFraction: flashSplit
        )
        if quantPlan != nil, !target.isLAMQ {
            throw ValidationError("--quant-plan requires a lamq:* --to target")
        }
        do {
            try req.validate(target: target)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func validateLegacyAbsent() throws {
        if quantPlan != nil || embedBuckets || flashSplit != nil {
            throw ValidationError("--quant-plan, --embed-buckets, and --flash-split require --to lamq:<rtr2..4|ht2..3|lm4..8>")
        }
    }

    func apply(to request: inout ModelConversionRequest) {
        request.quantPlan = quantPlan
        request.embedBuckets = embedBuckets
        request.flashSplitHotFraction = flashSplit
    }
}

extension ConvertSubcommand {
    var usesPVTune: Bool { pvTune || experimentalPvTune }

    func resolvedAdapterURL() async throws -> URL? {
        guard let raw = adapter?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return nil
        }
        return try await UniversalModelConverter.resolveAdapterDirectory(raw)
    }

    func resolvedClusterPeers() throws -> [String] {
        guard !clusterPeers.isEmpty else { return [] }
        do {
            return try ClusterPeerEndpoint.parseList(clusterPeers).map(\.urlString)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func validateClusterPeers() throws {
        _ = try resolvedClusterPeers()
    }

    func validateDestinationOptions() throws {
        if container != .safetensors, to == nil, !surgeryOptions.hasSurgeryFlag {
            throw ValidationError("--container \(container.rawValue) requires --to or --surgery")
        }
        let outEmpty = out.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        if outEmpty, registerCache == nil {
            throw ValidationError("specify --out <directory> or --register-cache <org/repo>")
        }
        if outEmpty, to == nil, !hasBasisTransformFlag, !surgeryOptions.hasSurgeryFlag {
            throw ValidationError("--register-cache without --out requires --to, --surgery, --experimental-flatquant, or --experimental-lirquant; pass --out <directory> for legacy conversion modes")
        }
        if let repo = registerCache {
            let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
            if parts.count != 2 || parts.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) {
                throw ValidationError("--register-cache must be a repo ID such as local/model-4bit")
            }
        }
    }

    func validateUnifiedToOptions() throws {
        let legacyConflict = [
            quantize != nil,
            dequantize != nil,
            experimentalMacaq != nil,
            hasBasisTransformFlag,
            experimentalQtip != nil,
            experimentalQtipBudget != nil,
        ].contains(true)
        if [sinq, aSinq, quantRecipe != nil].filter({ $0 }).count > 1 { throw ValidationError("give at most one of --quant-recipe, --sinq or --a-sinq") }
        if format != .mlx { throw ValidationError("--to writes MLX safetensors; --format \(format) applies to the legacy --quantize/--dequantize paths") }
        if legacyConflict {
            throw ValidationError("--to replaces --quantize, --dequantize, --experimental-macaq, --experimental-flatquant, --experimental-lirquant, --experimental-qtip and --experimental-qtip-budget")
        }
        let parsedTo: QuantizationTarget?
        if let to {
            do {
                parsedTo = try QuantizationTarget.parse(to)
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        } else {
            parsedTo = nil
        }
        try surgeryOptions.validate(toTarget: parsedTo, hasLegacyConflicts: legacyConflict)
        guard let target = surgeryOptions.resolvedTarget(toTarget: parsedTo) else { return }
        try validateTextOnlyAndBudget(target: target)
        if usesPVTune, !target.supportsPVTune {
            throw ValidationError("--pv-tune is not supported for target '\(target.specString)'")
        }
        try validateHiFloat4Flags(target: target)
        try qat.validate(target: target)
        try lamq.validate(target: target)
        if pvTeacher != nil, !usesPVTune && !experimentalMacaqRefine && !qatRefine {
            throw ValidationError("--pv-teacher requires --pv-tune, --qat-refine, or --experimental-macaq-refine")
        }
        try validateUnifiedMACaQKnobs(target: target)
        try validateUnifiedRecipeAndMerge(target: target)
    }
}

extension ConvertSubcommand {
    private func validateTextOnlyAndBudget(target: QuantizationTarget) throws {
        if textOnly && !target.supportsGlimmerTextOnly {
            throw ValidationError("--text-only requires Muse Glimmer and a supported MACaQ or affine target")
        }
        if case .mixed = target {
            guard let budgetGb, ModelConversionRequest.budgetBytes(budgetGb) != nil else {
                throw ValidationError("--to mixed:<lo>:<hi>:<g> requires --budget-gb")
            }
        }
    }

    func resolvedContainerFormat() throws -> ModelContainerFormat {
        let loweredOut = out.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let inferred: ModelContainerFormat? = if loweredOut.hasSuffix(".bslt") {
            .bslt
        } else if loweredOut.hasSuffix(".strata") {
            .strata
        } else {
            nil
        }
        if let inferred, container != .safetensors, container != inferred {
            throw ValidationError("--container \(container.rawValue) conflicts with --out suffix '.\(inferred.rawValue)'")
        }
        return inferred ?? container
    }

    private func validateHiFloat4Flags(target: QuantizationTarget) throws {
        let effectiveContainer = try resolvedContainerFormat()
        if !target.supports(container: effectiveContainer) {
            throw ValidationError("--to \(target.specString) does not support container format '\(effectiveContainer.rawValue)'; use safetensors output")
        }
        switch target {
        case .tfq, .fp8, .mxfp8, .mxfp6, .ggufKQuant, .hiFloat4:
            if experimentalMacaqRefine {
                throw ValidationError("--experimental-macaq-refine is not supported for target '\(target.specString)'")
            }
        default: break
        }
    }

    private func validateUnifiedMACaQKnobs(target: QuantizationTarget) throws {
        do {
            try target.validateMACaQV2()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        if let block = macaqBlock, ![32, 64].contains(block) {
            throw ValidationError("--macaq-block takes 32 or 64, got \(block)")
        }
        if let alpha = macaqAlpha, !alpha.isFinite || !(Float(0) ... Float(1)).contains(alpha) {
            throw ValidationError("--macaq-alpha takes a finite number in [0, 1], got \(alpha)")
        }
        if target.isMACaQVQV2, experimentalMacaqRefine {
            throw ValidationError("--experimental-macaq-refine is not supported for target '\(target.specString)'")
        }
    }
    private func validateUnifiedRecipeAndMerge(target: QuantizationTarget) throws {
        let fallbackRecipe: SINQRecipe = if case .macaqMoEBudget = target { .moeRW } else { .rtn }
        let recipe: SINQRecipe = sinq ? .sinq : (aSinq ? .asinq : (quantRecipe ?? fallbackRecipe))
        if !recipe.supports(target: target) {
            throw ValidationError("--quant-recipe \(recipe.rawValue) is not supported for target '\(target.specString)'")
        }
        try quantAligned.validate(
            recipe: recipe,
            supportsZeroDequant: target.supportsZeroDequant && !usesPVTune && !experimentalMacaqRefine && !qatRefine && recipe == .rtn,
            hasAdapter: adapter?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false
        )
    }
}

extension ConvertSubcommand {
    private func buildUnifiedRequest(target: QuantizationTarget, calText: String?) -> ModelConversionRequest {
        let fallbackRecipe: SINQRecipe = if case .macaqMoEBudget = target { .moeRW } else { .rtn }
        let recipe: SINQRecipe = sinq ? .sinq : (aSinq ? .asinq : (quantRecipe ?? fallbackRecipe))
        let outputId = registerCache ?? URL(fileURLWithPath: (out as NSString).expandingTildeInPath).lastPathComponent
        var req = ModelConversionRequest(
            source: source, outputId: outputId, target: target,
            recipe: recipe.rawValue, pvTune: usesPVTune, stream: false)
        req.hadamardBlock = macaqBlock
        req.alpha = macaqAlpha
        req.budgetGB = budgetGb
        req.adapter = adapter
        req.moeFuseMean = moeFuseMean
        req.macaqRefine = experimentalMacaqRefine
        req.pvPreset = pvPreset
        req.pvTeacher = pvTeacher
        req.calibrationText = calText
        req.clusterPeers = (try? resolvedClusterPeers()) ?? []
        req.qatRefine = qatRefine
        req.qatSteps = qat.qatSteps
        req.qatLoss = qat.qatLoss
        req.qatActMode = qat.qatActMode
        req.auditSuitePath = auditSuitePath
        req.adapterInitOutput = quantAligned.adapterInitOut
        req.loftqIterations = quantAligned.loftqIterations
        req.loftqRank = quantAligned.loftqRank
        req.adapterMergeMode = quantAligned.adapterMergeMode
        req.assumeResidualBase = quantAligned.assumeResidualBase
        surgeryOptions.apply(to: &req)
        lamq.apply(to: &req)
        req.expertPack = expertPack
        req.textOnly = textOnly
        req.containerFormat = (try? resolvedContainerFormat()) ?? container
        return req
    }

    static func printProgress(phase: String, message: String) {
        print("  [\(phase)] \(message)")
        fflush(stdout)
    }

    func runUnifiedConversion() async throws {
        let parsedTo = try to.map { try QuantizationTarget.parse($0) }
        guard let target = surgeryOptions.resolvedTarget(toTarget: parsedTo) else { return }
        let sourceURL = try Self.resolveModelDirectory(source)
        let req = buildUnifiedRequest(target: target, calText: try readCalibrationText())

        let start = ContinuousClock.now
        let result: ModelConversionResult
        let destLabel: String
        do {
            if let repo = registerCache, out.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let svc = UniversalModelConverter()
                result = try await svc.convert(req) { prog in
                    Self.printProgress(phase: prog.phase, message: prog.message)
                }
                destLabel = repo
            } else {
                let outURL = URL(fileURLWithPath: (out as NSString).expandingTildeInPath)
                result = try await UniversalModelConverter.convertToDirectory(
                    request: req, sourceURL: sourceURL, outputURL: outURL
                ) { prog in
                    Self.printProgress(phase: prog.phase, message: prog.message)
                }
                destLabel = outURL.path
                if let repo = registerCache {
                    let snap = try UniversalModelConverter.cacheSnapshotDirectory(for: repo)
                    try Self.copyToCacheSnapshot(from: outURL, to: snap)
                }
            }
        } catch {
            printError(error.localizedDescription)
            throw ExitCode.failure
        }
        let elapsed = ContinuousClock.now - start
        printSuccess("Converted \(sourceURL.path) → \(destLabel)")
        print("  Bytes:     \(formatBytes(result.bytesBefore)) → \(formatBytes(result.bytesAfter)) in \(result.shards) shard(s)")
        if let qatOut = result.qat {
            print(String(
                format: "  QAT-Refine: valKL %.4f → %.4f, %d layer(s), %d/%d window(s) accepted",
                qatOut.valKLBefore, qatOut.valKLAfter, qatOut.refinedLayers,
                qatOut.acceptedWindows, qatOut.acceptedWindows + qatOut.rolledBackWindows))
        }
        if let pv = result.pvTune {
            print(String(
                format: "  PV-Tune:   valKL %.4f → %.4f, %d code(s) updated",
                pv.valKLBefore, pv.valKLAfter, pv.updatedCodes))
        }
        if let merged = result.zeroDequantMergedLayers, merged > 0 {
            print("  Merge:     zero-dequant updated \(merged) affine layer(s)")
        }
        if let initPath = result.adapterInitPath {
            print("  InitAdptr: \(initPath)")
        }
        print("  Time:      \(elapsed.formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated)))")
    }
}

extension ConvertSubcommand {
    static func copyToCacheSnapshot(from outURL: URL, to snap: URL) throws {
        let srcPath = outURL.standardizedFileURL.resolvingSymlinksInPath().path
        let dstPath = snap.standardizedFileURL.resolvingSymlinksInPath().path
        if srcPath == dstPath { return }
        if dstPath.hasPrefix(srcPath + "/") || srcPath.hasPrefix(dstPath + "/") {
            throw ValidationError("--out and --register-cache cannot overlap (\(srcPath) vs \(dstPath))")
        }
        let snapshots = snap.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: snapshots, withIntermediateDirectories: true)
        let staging = snapshots.appending(component: ".registering-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: staging) }
        try FileManager.default.copyItem(at: outURL, to: staging)
        if FileManager.default.fileExists(atPath: snap.path) {
            _ = try FileManager.default.replaceItemAt(snap, withItemAt: staging)
        } else {
            try FileManager.default.moveItem(at: staging, to: snap)
        }
        let refs = snapshots.deletingLastPathComponent().appending(component: "refs")
        try FileManager.default.createDirectory(at: refs, withIntermediateDirectories: true)
        try Data("\(snap.lastPathComponent)\n".utf8).write(to: refs.appending(component: "main"), options: .atomic)
    }
}
