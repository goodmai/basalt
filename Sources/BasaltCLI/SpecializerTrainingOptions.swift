import ArgumentParser
import BasaltCore
import Foundation

extension SpecializationStrategy: ExpressibleByArgument {}
extension SpecializerMetricKind: ExpressibleByArgument {}

struct SpecializerTrainingOptions: ParsableArguments {
    @Flag(
        name: .customLong("specialize"),
        help: "Enable arXiv:2612.25603v2 8-stage state-gated SFT corpus specialization (transitive split, validation selection, sealed test, Auditor gate)"
    )
    var specialize = false

    @Option(
        name: .customLong("specialize-group-col"),
        help: "Entity group column for transitive GroupShuffleSplit (e.g. patient_id, claim_id, doi); auto-detected if omitted"
    )
    var groupColumn: String?

    @Option(
        name: .customLong("specialize-split-ratios"),
        help: "Train,validation,test percentage ratios summing to 100 (default: 80,10,10)"
    )
    var splitRatios: String = "80,10,10"

    @Option(
        name: .customLong("specialize-strategy"),
        help: "Specialization strategy for CLI training slice: auto | sft (default: sft)"
    )
    var strategy: SpecializationStrategy = .sft

    @Option(
        name: .customLong("specialize-metric"),
        help: "Primary evaluation metric for CLI training slice: auto | nll (default: nll)"
    )
    var metric: SpecializerMetricKind = .nll

    @Flag(
        name: .customLong("specialize-pack-ffd"),
        inversion: .prefixedNo,
        help: "Require packed block-diagonal FFD training (unsupported on current CLI SFT slice; defaults to unpacked false)"
    )
    var packFFD = false

    @Option(
        name: .customLong("specialize-span-weight"),
        help: "Span/answer loss weight multiplier (must be 1.0 on unpacked NLL CLI slice; default: 1.0)"
    )
    var spanLossWeight: Float = 1.0

    @Flag(
        name: .customLong("specialize-auditor"),
        inversion: .prefixedNo,
        help: "Enable decoupled 7-heuristic hard-veto Auditor gate (default: enabled)"
    )
    var auditorEnabled = true

    @Flag(
        name: .customLong("specialize-retain-baseline"),
        inversion: .prefixedNo,
        help: "Retain baseline and discard staged adapter when validation NLL fails to improve (default: enabled)"
    )
    var retainBaseline = true

    @Option(
        name: .customLong("specialize-bootstrap-draws"),
        help: "Paired clustered bootstrap draws for 95% CI in 100...20000 (default: 2000)"
    )
    var bootstrapDraws: Int = 2000

    @Option(
        name: .customLong("specialize-report-out"),
        help: "Optional output path for specializer-receipts.json (written with 0600 permissions; must not collide with --dataset or --output)"
    )
    var reportOut: String?

    var hasImpliedFlags: Bool {
        groupColumn != nil
            || splitRatios != "80,10,10"
            || strategy != .sft
            || metric != .nll
            || packFFD
            || spanLossWeight != 1.0
            || !auditorEnabled
            || !retainBaseline
            || bootstrapDraws != 2000
            || reportOut != nil
    }

    func buildConfiguration(seed: UInt64, maxSeqLen: Int) throws -> SpecializerConfiguration {
        guard strategy == .auto || strategy == .sft else {
            throw ValidationError("--specialize-strategy \(strategy.rawValue) is not wired on the first CLI SFT slice; use 'sft' or 'auto'")
        }
        guard metric == .auto || metric == .nll else {
            throw ValidationError("--specialize-metric \(metric.rawValue) requires a generative task scorer; the first CLI slice evaluates 'nll' only")
        }
        guard !packFFD else {
            throw ValidationError("--specialize-pack-ffd requires a block-diagonal packed-mask training kernel not yet wired in CLI SFT")
        }
        guard spanLossWeight == 1.0 else {
            throw ValidationError("--specialize-span-weight != 1.0 is not wired in the unpacked NLL CLI SFT slice")
        }
        var config = SpecializerConfiguration.standard
        config.seed = seed
        config.maxSeqLen = maxSeqLen
        config.explicitGroupColumn = groupColumn?.trimmingCharacters(in: .whitespacesAndNewlines)
        if config.explicitGroupColumn?.isEmpty == true {
            throw ValidationError("--specialize-group-col must not be empty")
        }
        do {
            config.splitRatios = try SplitRatios.parse(splitRatios)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        config.strategy = strategy
        config.metric = .nll
        config.packFFD = false
        config.applyPackedLRFloor = false
        config.classWeightPower = 0.0
        config.spanLossWeight = 1.0
        config.auditorEnabled = auditorEnabled
        config.retainBaseline = retainBaseline
        config.bootstrapDraws = bootstrapDraws
        do {
            return try config.validated()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}
