import Foundation

public enum SettingsPaneID: String, CaseIterable, Sendable, Equatable, Hashable, Identifiable {
    case general
    case engine
    case cloudKeys
    case security
    case network
    case logs
    case appearance
    case hotkeys

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .general: "General"
        case .engine: "Engine"
        case .cloudKeys: "Cloud Keys"
        case .security: "Security"
        case .network: "Network"
        case .logs: "Logs"
        case .appearance: "Theme Studio"
        case .hotkeys: "Hotkeys"
        }
    }

    public var systemImage: String {
        switch self {
        case .general: "gearshape"
        case .engine: "cpu"
        case .cloudKeys: "key"
        case .security: "lock.shield"
        case .network: "network"
        case .logs: "doc.text.magnifyingglass"
        case .appearance: "paintpalette"
        case .hotkeys: "command"
        }
    }
}

public enum SettingsScopePill: String, CaseIterable, Sendable, Equatable, Hashable {
    case preset = "Preset"
    case global = "Global"
    case model = "Model"
}

public struct SettingsItemPlacement: Sendable, Equatable, Hashable {
    public let pane: SettingsPaneID
    public let scope: SettingsScopePill
    public let shortcutHint: String?

    public init(pane: SettingsPaneID, scope: SettingsScopePill, shortcutHint: String? = nil) {
        self.pane = pane
        self.scope = scope
        self.shortcutHint = shortcutHint
    }
}

public struct SettingsSearchItem: Identifiable, Sendable, Equatable, Hashable {
    public let id: String
    public let placement: SettingsItemPlacement
    public let titleKey: String
    public let subtitleKey: String
    public let keywords: [String]

    public var pane: SettingsPaneID { placement.pane }
    public var scope: SettingsScopePill { placement.scope }
    public var shortcutHint: String? { placement.shortcutHint }

    public init(
        id: String,
        placement: SettingsItemPlacement,
        titleKey: String,
        subtitleKey: String,
        keywords: [String]
    ) {
        self.id = id
        self.placement = placement
        self.titleKey = titleKey
        self.subtitleKey = subtitleKey
        self.keywords = keywords
    }
}

public struct SettingsSearchResult: Identifiable, Sendable, Equatable {
    public let item: SettingsSearchItem
    public let score: Int

    public var id: String { item.id }

    public init(item: SettingsSearchItem, score: Int) {
        self.item = item
        self.score = score
    }
}

public enum SettingsSearchIndex {
    public static let catalog: [SettingsSearchItem] = [
        SettingsSearchItem(
            id: "general.default-model",
            placement: SettingsItemPlacement(pane: .general, scope: .global),
            titleKey: "Default Model",
            subtitleKey: "Choose which MLX model loads when the engine starts.",
            keywords: ["model", "mlx", "startup", "weights", "модель"]
        ),
        SettingsSearchItem(
            id: "general.open-at-login",
            placement: SettingsItemPlacement(pane: .general, scope: .global),
            titleKey: "Open at login",
            subtitleKey: "Launch Basalt automatically when you sign in to macOS.",
            keywords: ["login", "autostart", "boot", "launch", "вход"]
        ),
        SettingsSearchItem(
            id: "general.updates",
            placement: SettingsItemPlacement(pane: .general, scope: .global),
            titleKey: "Check for Updates Now",
            subtitleKey: "Verify GitHub Releases for newer Basalt builds.",
            keywords: ["update", "release", "version", "github", "обновления"]
        ),
        SettingsSearchItem(
            id: "engine.compose-profile",
            placement: SettingsItemPlacement(pane: .engine, scope: .preset),
            titleKey: "Bundled Profile",
            subtitleKey: "Switch between single-model and multi-model compose profiles.",
            keywords: ["compose", "profile", "yaml", "pipeline", "профиль"]
        ),
        SettingsSearchItem(
            id: "engine.keep-running",
            placement: SettingsItemPlacement(pane: .engine, scope: .global),
            titleKey: "Keep the engine running on quit",
            subtitleKey: "Leave the local REST server active after closing BasaltMac.",
            keywords: ["daemon", "quit", "background", "server", "фон"]
        ),
        SettingsSearchItem(
            id: "engine.kv-memory",
            placement: SettingsItemPlacement(pane: .engine, scope: .model),
            titleKey: "KV Cache & Memory Saving",
            subtitleKey: "Configure prefix cache budget, wired GPU limit, and quantization.",
            keywords: ["kv", "cache", "uma", "memory", "wired", "quant", "память"]
        ),
        SettingsSearchItem(
            id: "cloud.api-keys",
            placement: SettingsItemPlacement(pane: .cloudKeys, scope: .global),
            titleKey: "Cloud Provider Keys",
            subtitleKey: "Store OpenRouter, Anthropic, and HF tokens in macOS Keychain.",
            keywords: ["keychain", "openrouter", "anthropic", "token", "cloud", "ключи"]
        ),
        SettingsSearchItem(
            id: "security.bearer-token",
            placement: SettingsItemPlacement(pane: .security, scope: .global),
            titleKey: "API Key & Scoped Sub-Keys",
            subtitleKey: "Reveal, copy, or rotate the server Bearer token and scoped sub-keys.",
            keywords: ["auth", "bearer", "security", "subkey", "rotate", "безопасность"]
        ),
        SettingsSearchItem(
            id: "network.proxy-ca",
            placement: SettingsItemPlacement(pane: .network, scope: .global),
            titleKey: "Proxy & Custom CA Bundle",
            subtitleKey: "Configure HTTP/HTTPS proxy, NO_PROXY hosts, and TLS CA certificates.",
            keywords: ["proxy", "http", "https", "no_proxy", "tls", "ca", "прокси", "сеть"]
        ),
        SettingsSearchItem(
            id: "network.port-conflict",
            placement: SettingsItemPlacement(pane: .network, scope: .global),
            titleKey: "Port Conflict Resolver",
            subtitleKey: "Detect occupied loopback ports and pick a clean replacement port.",
            keywords: ["port", "8080", "conflict", "loopback", "socket", "порт"]
        ),
        SettingsSearchItem(
            id: "logs.viewer-level",
            placement: SettingsItemPlacement(pane: .logs, scope: .global),
            titleKey: "Logs Table & Raw Stream",
            subtitleKey: "Inspect structured request logs, live log level, and log rotation.",
            keywords: ["logs", "raw", "table", "level", "rotation", "логи"]
        ),
        SettingsSearchItem(
            id: "appearance.oklch-studio",
            placement: SettingsItemPlacement(pane: .appearance, scope: .preset),
            titleKey: "OKLCH Theme Studio",
            subtitleKey: "Generate perceptual Light/Dark palettes with live WCAG contrast checks.",
            keywords: ["theme", "oklch", "color", "wcag", "contrast", "dark", "тема"]
        ),
        SettingsSearchItem(
            id: "appearance.readability",
            placement: SettingsItemPlacement(pane: .appearance, scope: .global),
            titleKey: "Enhanced Readability",
            subtitleKey: "Enforce minimum 12pt captions and high-contrast borders.",
            keywords: ["font", "accessibility", "12pt", "contrast", "читаемость"]
        ),
        SettingsSearchItem(
            id: "hotkeys.ask-ai",
            placement: SettingsItemPlacement(pane: .hotkeys, scope: .global, shortcutHint: "⌥Space"),
            titleKey: "AskAI / TalkAI Hotkey",
            subtitleKey: "Record the global shortcut for floating quick ask and voice overlay.",
            keywords: ["hotkey", "shortcut", "askai", "talkai", "voice", "space", "клавиши"]
        ),
    ]
}

extension SettingsSearchIndex {

    public static func search(
        query: String,
        paneFilter: SettingsPaneID? = nil,
        in items: [SettingsSearchItem] = catalog
    ) -> [SettingsSearchResult] {
        let filtered = paneFilter.map { pane in items.filter { $0.pane == pane } } ?? items
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return filtered.map { SettingsSearchResult(item: $0, score: 100) }
        }
        let tokens = trimmed.lowercased().split(whereSeparator: \.isWhitespace).map(String.init)
        var results: [SettingsSearchResult] = []
        for item in filtered {
            if let total = score(item: item, tokens: tokens) {
                results.append(SettingsSearchResult(item: item, score: total))
            }
        }
        return results.sorted { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            if lhs.item.titleKey != rhs.item.titleKey { return lhs.item.titleKey < rhs.item.titleKey }
            return lhs.item.id < rhs.item.id
        }
    }

    private static func score(item: SettingsSearchItem, tokens: [String]) -> Int? {
        let title = item.titleKey.lowercased()
        let subtitle = item.subtitleKey.lowercased()
        let pane = item.pane.titleKey.lowercased()
        let keywords = item.keywords.map { $0.lowercased() }
        var total = 0
        for token in tokens {
            let best = max(
                fieldScore(query: token, field: title, weight: 4),
                fieldScore(query: token, field: pane, weight: 3),
                keywords.map { fieldScore(query: token, field: $0, weight: 3) }.max() ?? 0,
                fieldScore(query: token, field: subtitle, weight: 1)
            )
            guard best > 0 else { return nil }
            total += best
        }
        return total
    }

    static func fieldScore(query: String, field: String, weight: Int) -> Int {
        if field == query { return 100 * weight }
        if field.hasPrefix(query) { return 80 * weight }
        if field.contains(query) { return 55 * weight }
        return subsequenceScore(query: Array(query), field: Array(field)) * weight
    }

    private static func subsequenceScore(query: [Character], field: [Character]) -> Int {
        guard !query.isEmpty, query.count <= field.count else { return 0 }
        var qi = 0
        var consecutive = 0
        var bonus = 0
        for fi in field.indices where qi < query.count {
            if field[fi] == query[qi] {
                qi += 1
                consecutive += 1
                bonus += consecutive * 3
            } else {
                consecutive = 0
            }
        }
        guard qi == query.count else { return 0 }
        return max(10, 25 + bonus - (field.count - query.count))
    }
}

public enum PortConflictResolver {
    public static func resolve(
        preferred: Int,
        occupied: Set<Int>,
        range: ClosedRange<Int> = 8_080...8_199
    ) -> Int? {
        if !occupied.contains(preferred), range.contains(preferred) {
            return preferred
        }
        for candidate in range where !occupied.contains(candidate) {
            return candidate
        }
        return nil
    }
}

public enum SecurityKeyMasker {
    public static func mask(_ secret: String) -> String {
        let chars = Array(secret)
        guard chars.count > 8 else { return String(repeating: "•", count: max(4, chars.count)) }
        let prefix = String(chars.prefix(4))
        let suffix = String(chars.suffix(4))
        return "\(prefix)••••••••\(suffix)"
    }
}
