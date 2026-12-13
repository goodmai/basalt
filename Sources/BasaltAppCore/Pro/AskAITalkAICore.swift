import Foundation

public struct HotKeyModifiers: OptionSet, Codable, Sendable, Hashable {
    public let rawValue: UInt32

    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    public static let command = HotKeyModifiers(rawValue: 1 << 0)
    public static let option = HotKeyModifiers(rawValue: 1 << 1)
    public static let control = HotKeyModifiers(rawValue: 1 << 2)
    public static let shift = HotKeyModifiers(rawValue: 1 << 3)

    public var displaySymbols: String {
        var out = ""
        if contains(.control) { out.append("⌃") }
        if contains(.option) { out.append("⌥") }
        if contains(.shift) { out.append("⇧") }
        if contains(.command) { out.append("⌘") }
        return out
    }
}

public struct HotKeyBinding: Codable, Sendable, Equatable, Hashable {
    public let keyCode: UInt32
    public let keyLabel: String
    public let modifiers: HotKeyModifiers

    public init(keyCode: UInt32, keyLabel: String, modifiers: HotKeyModifiers) {
        self.keyCode = keyCode
        self.keyLabel = keyLabel
        self.modifiers = modifiers
    }

    public static let defaultAskAI = HotKeyBinding(keyCode: 49, keyLabel: "Space", modifiers: [.option])
    public static let defaultTalkAI = HotKeyBinding(keyCode: 49, keyLabel: "Space", modifiers: [.option, .shift])

    public var isValid: Bool {
        !modifiers.isEmpty && !keyLabel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public var displayLabel: String {
        "\(modifiers.displaySymbols)\(keyLabel)"
    }
}

public struct PromptClockContext: Sendable, Equatable {
    public let date: Date
    public let timeZone: TimeZone
    public let locale: Locale

    public init(
        date: Date = Date(),
        timeZone: TimeZone = .current,
        locale: Locale = Locale(identifier: "en_US_POSIX")
    ) {
        self.date = date
        self.timeZone = timeZone
        self.locale = locale
    }
}

public struct PromptPlaceholderContext: Sendable, Equatable {
    public let clock: PromptClockContext
    public let language: String
    public let activeApp: String
    public let activeModel: String
    public let clipboard: String

    public init(
        clock: PromptClockContext = PromptClockContext(),
        language: String = "en",
        activeApp: String = "Basalt",
        activeModel: String = "mlx-community/gemma-4-12B-it-qat-4bit",
        clipboard: String = ""
    ) {
        self.clock = clock
        self.language = language
        self.activeApp = activeApp
        self.activeModel = activeModel
        self.clipboard = clipboard
    }
}

public enum PromptPlaceholder: String, CaseIterable, Sendable, Identifiable {
    case datetime = "{{datetime}}"
    case date = "{{date}}"
    case time = "{{time}}"
    case weekday = "{{weekday}}"
    case timezone = "{{timezone}}"
    case language = "{{language}}"
    case app = "{{app}}"
    case model = "{{model}}"
    case clipboard = "{{clipboard}}"

    public var id: String { rawValue }
}

public enum PromptPlaceholderResolver {
    public static func values(for context: PromptPlaceholderContext) -> [PromptPlaceholder: String] {
        let iso = DateFormatter()
        iso.locale = context.clock.locale
        iso.timeZone = context.clock.timeZone
        iso.dateFormat = "yyyy-MM-dd HH:mm"

        let dateFmt = DateFormatter()
        dateFmt.locale = context.clock.locale
        dateFmt.timeZone = context.clock.timeZone
        dateFmt.dateFormat = "yyyy-MM-dd"

        let timeFmt = DateFormatter()
        timeFmt.locale = context.clock.locale
        timeFmt.timeZone = context.clock.timeZone
        timeFmt.dateFormat = "HH:mm"

        let weekdayFmt = DateFormatter()
        weekdayFmt.locale = context.clock.locale
        weekdayFmt.timeZone = context.clock.timeZone
        weekdayFmt.dateFormat = "EEEE"

        return [
            .datetime: iso.string(from: context.clock.date),
            .date: dateFmt.string(from: context.clock.date),
            .time: timeFmt.string(from: context.clock.date),
            .weekday: weekdayFmt.string(from: context.clock.date),
            .timezone: context.clock.timeZone.identifier,
            .language: context.language,
            .app: context.activeApp,
            .model: context.activeModel,
            .clipboard: context.clipboard,
        ]
    }

    public static func resolve(_ template: String, context: PromptPlaceholderContext) -> String {
        let mapping = values(for: context)
        var result = ""
        result.reserveCapacity(template.count)
        var cursor = template.startIndex
        while cursor < template.endIndex {
            if let open = template[cursor...].range(of: "{{") {
                result.append(contentsOf: template[cursor..<open.lowerBound])
                if let close = template[open.upperBound...].range(of: "}}") {
                    let token = String(template[open.lowerBound..<close.upperBound])
                    if let key = PromptPlaceholder(rawValue: token), let value = mapping[key] {
                        result.append(value)
                    } else {
                        result.append(token)
                    }
                    cursor = close.upperBound
                } else {
                    result.append(contentsOf: template[open.lowerBound...])
                    break
                }
            } else {
                result.append(contentsOf: template[cursor...])
                break
            }
        }
        return result
    }
}

public enum OverlayMode: String, Sendable, Equatable, CaseIterable, Identifiable {
    case askAI
    case talkAI

    public var id: String { rawValue }
}

public enum OverlayLifecycleState: Sendable, Equatable {
    case closed
    case open(OverlayMode)

    public var isOpen: Bool {
        if case .open = self { true } else { false }
    }

    public var activeMode: OverlayMode? {
        if case .open(let mode) = self { mode } else { nil }
    }
}

public struct OverlayQuickCommand: Identifiable, Sendable, Equatable {
    public let id: String
    public let titleKey: String
    public let systemImage: String
    public let promptTemplate: String

    public init(id: String, titleKey: String, systemImage: String, promptTemplate: String) {
        self.id = id
        self.titleKey = titleKey
        self.systemImage = systemImage
        self.promptTemplate = promptTemplate
    }

    public static let defaults: [OverlayQuickCommand] = [
        OverlayQuickCommand(
            id: "summarize-clipboard",
            titleKey: "Summarize Clipboard",
            systemImage: "doc.text.magnifyingglass",
            promptTemplate: "Summarize the following from {{app}}:\n\n{{clipboard}}"
        ),
        OverlayQuickCommand(
            id: "explain-screen",
            titleKey: "Explain Screen",
            systemImage: "camera.viewfinder",
            promptTemplate: "Analyze the captured screen from {{app}} at {{time}}."
        ),
        OverlayQuickCommand(
            id: "translate-ru-en",
            titleKey: "Translate EN ↔ RU",
            systemImage: "globe",
            promptTemplate: "Translate between English and Russian:\n\n{{clipboard}}"
        ),
        OverlayQuickCommand(
            id: "rewrite-concise",
            titleKey: "Make Concise",
            systemImage: "wand.and.stars",
            promptTemplate: "Rewrite concisely in {{language}}:\n\n{{clipboard}}"
        ),
    ]
}
