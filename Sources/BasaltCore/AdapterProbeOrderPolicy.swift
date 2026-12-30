import Foundation

public struct AdapterProbeOrderPolicy: Sendable, Equatable {
    public enum Schedule: Sendable, Equatable {
        case disabled
        case atBaseLoad
        case afterAdapterMount(adapterName: String)

        public var defersBaseProbe: Bool {
            if case .afterAdapterMount = self { return true }
            return false
        }

        public var postMountAdapterName: String? {
            if case .afterAdapterMount(let name) = self { return name }
            return nil
        }
    }

    public static let deferredInitMethods: Set<String> = [
        QuantizationRecipe.qpissa.rawValue,
        QuantizationRecipe.loftq.rawValue,
        "pissa",
        "olora",
        QuantAlignedInitManifest.configKey,
    ]

    public static func schedule(
        probesModel: Bool,
        quantAlignedInitMethod: String?,
        startupAdapterNames: [String],
        defaultAdapter: String?
    ) -> Schedule {
        guard probesModel else { return .disabled }
        let normalizedAdapters = startupAdapterNames
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard let fallback = normalizedAdapters.min() else { return .atBaseLoad }

        let trimmedDefault = defaultAdapter?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let trimmedDefault, !trimmedDefault.isEmpty, normalizedAdapters.contains(trimmedDefault) {
            return .afterAdapterMount(adapterName: trimmedDefault)
        }

        let normalizedMethod = quantAlignedInitMethod?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if let normalizedMethod, deferredInitMethods.contains(normalizedMethod) {
            let preferred = normalizedAdapters.contains("init") ? "init" : fallback
            return .afterAdapterMount(adapterName: preferred)
        }

        return .atBaseLoad
    }

    public static func shouldDeferBaseProbe(
        probesModel: Bool,
        quantAlignedInitMethod: String?,
        startupAdapterNames: [String],
        defaultAdapter: String?
    ) -> Bool {
        schedule(
            probesModel: probesModel,
            quantAlignedInitMethod: quantAlignedInitMethod,
            startupAdapterNames: startupAdapterNames,
            defaultAdapter: defaultAdapter
        ).defersBaseProbe
    }
}
