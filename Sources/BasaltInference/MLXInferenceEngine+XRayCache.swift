import BasaltCore

extension MLXInferenceEngine {
    public func promptCacheReport(namespace: String?) async -> PromptCacheReport {
        var report = readPromptCaches { $0.report(namespace: namespace) }
        report.leases = leases.count
        let ordered = launches.sorted { $0.key < $1.key }
        report.launches = ordered.map { $0.value.report }
        if let livePhase = ordered.compactMap({ $0.value.phaseAlignment }).first {
            report.phaseAlignment = livePhase
        }
        return report
    }
}

extension MLXInferenceEngine.GenerationLaunch {
    var report: LaunchCacheReport {
        LaunchCacheReport(
            reusedTokens: reusedTokens.rawValue,
            layers: cache?.layers.map { String(describing: type(of: $0)) } ?? [])
    }

    var phaseAlignment: PhaseAlignmentDiagnostics? {
        guard let layers = cache?.layers else { return nil }
        for layer in layers {
            if let zoned = layer as? ZonedKVCache, let diag = zoned.phaseAlignmentDiagnostics() {
                return diag
            }
            if let csa = layer as? CSAHCAKVCache, let diag = csa.phaseAlignmentDiagnostics() {
                return diag
            }
            if let sage = layer as? SageMXKVCache, let diag = sage.phaseAlignmentDiagnostics() {
                return diag
            }
        }
        return nil
    }
}
