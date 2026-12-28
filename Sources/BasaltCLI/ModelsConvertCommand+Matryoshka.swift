import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct MatryoshkaSliceOptions: ParsableArguments {
    @Option(name: .customLong("matryoshka-layers"), help: "Export a Matryoshka slice keeping the first N layers (1...num_hidden_layers) (#1594)")
    var matryoshkaLayers: Int?

    @Option(name: .customLong("matryoshka-kept-layers"), help: "Export a Matryoshka slice keeping explicit comma-separated 0-based layer indices (e.g. 0,2,4) (#1594)")
    var matryoshkaKeptLayers: String?

    @Option(name: .customLong("matryoshka-ffn-ratio"), help: "Matryoshka MLP/FFN width ratio in (0, 1] (#1594)")
    var matryoshkaFfnRatio: Double?

    @Option(name: .customLong("matryoshka-hidden-ratio"), help: "Matryoshka hidden dimension ratio in (0, 1] (#1594)")
    var matryoshkaHiddenRatio: Double?

    @Option(name: .customLong("matryoshka-kv-head-ratio"), help: "Matryoshka KV head ratio in (0, 1] (#1594)")
    var matryoshkaKvHeadRatio: Double?

    @Option(name: .customLong("matryoshka-attention-head-ratio"), help: "Matryoshka attention head ratio in (0, 1] (#1594)")
    var matryoshkaAttentionHeadRatio: Double?

    var hasMatryoshkaSliceFlag: Bool {
        matryoshkaLayers != nil
            || matryoshkaKeptLayers != nil
            || matryoshkaFfnRatio != nil
            || matryoshkaHiddenRatio != nil
            || matryoshkaKvHeadRatio != nil
            || matryoshkaAttentionHeadRatio != nil
    }

    func buildExportOptions() throws -> MatryoshkaSliceExportOptions {
        if matryoshkaLayers != nil && matryoshkaKeptLayers != nil {
            throw ValidationError("pass at most one of --matryoshka-layers or --matryoshka-kept-layers")
        }
        if let layers = matryoshkaLayers, !(1 ... MatryoshkaSliceExportOptions.maxLayerCount).contains(layers) {
            throw ValidationError("--matryoshka-layers must be in 1...\(MatryoshkaSliceExportOptions.maxLayerCount), got \(layers)")
        }
        let parsedKeptLayers = try matryoshkaKeptLayers.map(Self.parseKeptLayers)
        try Self.validateOptionalRatio(matryoshkaFfnRatio, flag: "--matryoshka-ffn-ratio")
        try Self.validateOptionalRatio(matryoshkaHiddenRatio, flag: "--matryoshka-hidden-ratio")
        try Self.validateOptionalRatio(matryoshkaKvHeadRatio, flag: "--matryoshka-kv-head-ratio")
        try Self.validateOptionalRatio(matryoshkaAttentionHeadRatio, flag: "--matryoshka-attention-head-ratio")
        let options = MatryoshkaSliceExportOptions(
            layerCount: matryoshkaLayers,
            keptLayers: parsedKeptLayers,
            mlpWidthRatio: matryoshkaFfnRatio ?? 1.0,
            hiddenRatio: matryoshkaHiddenRatio,
            kvHeadRatio: matryoshkaKvHeadRatio ?? 1.0,
            attentionHeadRatio: matryoshkaAttentionHeadRatio
        )
        do {
            return try options.validated()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    static func parseKeptLayers(_ raw: String) throws -> [Int] {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw ValidationError("--matryoshka-kept-layers cannot be empty")
        }
        var indices: [Int] = []
        var previous = -1
        for part in trimmed.split(separator: ",", omittingEmptySubsequences: false) {
            let token = part.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let index = Int(token), index >= 0, index < MatryoshkaSliceExportOptions.maxLayerCount else {
                throw ValidationError("--matryoshka-kept-layers contains invalid layer index '\(token)'")
            }
            guard index > previous else {
                throw ValidationError("--matryoshka-kept-layers must be strictly ascending without duplicates")
            }
            previous = index
            indices.append(index)
        }
        return indices
    }

    private static func validateOptionalRatio(_ value: Double?, flag: String) throws {
        guard let ratio = value else { return }
        guard ratio.isFinite, ratio > 0.0, ratio <= 1.0 else {
            throw ValidationError("\(flag) must be finite and in (0, 1], got \(ratio)")
        }
    }
}

extension ConvertSubcommand {
    private var hasMatryoshkaConversionConflict: Bool {
        [
            to != nil,
            surgeryOptions.hasSurgeryFlag,
            surgeryOptions.hasRankFlag,
            quantize != nil,
            bits != nil,
            budgetGb != nil,
            dequantize != nil,
            adapter != nil,
            moeFuseMean,
            format != .mlx,
            container != .safetensors,
            isGGUFSource,
            template != nil,
            grid != .native,
            minBits != 2,
            groupSize != 64,
        ].contains(true)
    }

    private var hasMatryoshkaRefinementConflict: Bool {
        [
            usesPVTune,
            pvPreset != .balanced,
            pvTeacher != nil,
            pvCalibration != nil,
            experimentalQtip != nil,
            experimentalQtipBudget != nil,
            experimentalMacaqRefine,
            experimentalMacaq != nil,
            macaqBlock != nil,
            macaqAlpha != nil,
            hasBasisTransformFlag,
            quantRecipe != nil,
            sinq,
            aSinq,
            qat.usesQAT,
            qat.qatSteps != nil,
            qat.qatLoss != nil,
            qat.qatActMode != nil,
            lamq.quantPlan != nil,
            lamq.embedBuckets,
            lamq.flashSplit != nil,
            auditSuitePath != nil,
            quantAligned.adapterInitOut != nil,
            quantAligned.adapterMergeMode != .auto,
            quantAligned.assumeResidualBase,
            !clusterPeers.isEmpty,
            expertPack,
            textOnly,
        ].contains(true)
    }

    func validateMatryoshkaSliceOptions() throws {
        _ = try matryoshka.buildExportOptions()
        if out.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("Matryoshka slice export requires --out <directory>")
        }
        if hasMatryoshkaConversionConflict || hasMatryoshkaRefinementConflict {
            throw ValidationError("--matryoshka-* slice options cannot combine with --to, --surgery, --quantize, --dequantize, --adapter, --format hf, --container, .gguf, or refinement flags")
        }
    }

    func runMatryoshkaSliceExport() throws {
        let exportOptions = try matryoshka.buildExportOptions()
        let sourceURL = try Self.resolveModelDirectory(source)
        let outURL = URL(fileURLWithPath: (out as NSString).expandingTildeInPath)
        let start = ContinuousClock.now
        let result: MatryoshkaSliceExportResult
        do {
            result = try UniversalModelConverter.exportMatryoshkaSlice(
                from: sourceURL,
                to: outURL,
                options: exportOptions,
                policy: .default
            )
            if let repo = registerCache {
                let snap = try UniversalModelConverter.cacheSnapshotDirectory(for: repo)
                try Self.copyToCacheSnapshot(from: result.outputDirectory, to: snap)
            }
        } catch {
            printError(error.localizedDescription)
            throw ExitCode.failure
        }
        printMatryoshkaExportSummary(sourceURL: sourceURL, result: result, elapsed: ContinuousClock.now - start)
    }

    private func printMatryoshkaExportSummary(
        sourceURL: URL,
        result: MatryoshkaSliceExportResult,
        elapsed: Duration
    ) {
        let plan = result.manifest.plan
        printSuccess("Exported Matryoshka slice \(sourceURL.path) → \(result.outputDirectory.path)")
        print("  Layers:    \(plan.keptLayers.count) of \(plan.geometry.numHiddenLayers) (\(plan.keptLayers.map(String.init).joined(separator: ",")))")
        print("  Dims:      hidden=\(plan.slicedHiddenSize), ffn=\(plan.slicedIntermediateSize), heads=\(plan.slicedAttentionHeads)/\(plan.slicedKeyValueHeads)")
        let before = Int64(clamping: plan.fullWeightBytes)
        let after = Int64(clamping: result.manifest.totalWeightBytes)
        print("  Bytes:     \(formatBytes(before)) → \(formatBytes(after)) (\(result.manifest.tensorCount) tensors)")
        print(String(
            format: "  Savings:   -%.1f%% params, -%.1f%% KV, %.2fx projected decode",
            plan.parameterReductionPercent,
            plan.kvCacheReductionPercent,
            plan.projectedDecodeSpeedup
        ))
        print("  Manifest:  \(result.outputDirectory.appending(component: MatryoshkaSliceManifest.fileName).path)")
        print("  Time:      \(elapsed.formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated)))")
    }
}
