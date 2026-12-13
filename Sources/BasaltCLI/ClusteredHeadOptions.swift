import ArgumentParser
import BasaltCore
import BasaltInference

struct ClusteredHeadOptions: ParsableArguments {
    @Option(
        name: .customLong("clustered-head-clusters"),
        help: "Number of e-means vocabulary clusters for the clustered output head (enables clustered head when set; default when enabled: 2048)"
    )
    var clusters: Int?

    @Option(
        name: .customLong("clustered-head-probes"),
        help: "Number of slot probes per step for the clustered output head, 1...clusters (enables clustered head when set; default when enabled: 32)"
    )
    var probes: Int?

    @Option(
        name: .customLong("clustered-head-reduction"),
        help: "Row reduction before e-means clustering: raw | normalized | ipa (default: raw)"
    )
    var reduction: String?

    @Option(
        name: .customLong("clustered-head-vocab-threshold"),
        help: "Minimum vocabulary size required before attaching the clustered output head (default: 32768)"
    )
    var vocabThreshold: Int?

    var isEnabled: Bool {
        clusters != nil || probes != nil || reduction != nil || vocabThreshold != nil
    }

    func runtimeSpec() -> ClusteredHeadRuntimeSpec {
        guard isEnabled else { return .disabled }
        let resolvedClusters = clusters ?? ClusteredHeadRuntimeSpec.defaultClusters
        let resolvedProbes = probes ?? min(ClusteredHeadRuntimeSpec.defaultProbes, max(1, resolvedClusters))
        return ClusteredHeadRuntimeSpec(
            enabled: true,
            clusters: resolvedClusters,
            probes: resolvedProbes,
            reduction: reduction ?? ClusteredHeadRuntimeSpec.defaultReduction,
            vocabThreshold: vocabThreshold ?? ClusteredHeadRuntimeSpec.defaultVocabThreshold
        )
    }

    mutating func validate() throws {
        do throws(BasaltError) {
            _ = try runtimeSpec().validated()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func configure(_ configuration: inout EngineConfiguration) throws {
        do throws(BasaltError) {
            configuration.clusteredHead = try runtimeSpec().validated()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    var startupBanner: String? {
        guard isEnabled else { return nil }
        let spec = (try? runtimeSpec().validated()) ?? runtimeSpec()
        return "Clustered output head: \(spec.summaryDescription)"
    }
}
