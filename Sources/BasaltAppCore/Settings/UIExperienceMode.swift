import Foundation

public enum UIExperienceMode: String, CaseIterable, Codable, Sendable {
    case simple, advanced, pro, labs

    public var policy: ModeCapabilityPolicy { ModeCapabilityPolicy(mode: self) }

    public static func restored(scene: String?, preference: String?) -> Self {
        scene.flatMap(Self.init(rawValue:)) ?? preference.flatMap(Self.init(rawValue:)) ?? .simple
    }
}

public struct ModeCapabilityPolicy: Sendable {
    public enum Capability: Sendable, CaseIterable {
        case chat, launcher, studio, monitor, inspector, observatory, rawCompose, labsPreview
    }

    public let mode: UIExperienceMode

    public func allows(_ capability: Capability) -> Bool {
        switch capability {
        case .chat, .launcher: mode != .labs
        case .studio, .monitor: mode == .advanced || mode == .pro
        case .inspector, .observatory, .rawCompose: mode == .pro
        case .labsPreview: mode == .labs
        }
    }
}

extension AppSettings {
    public static let workspaceKey = "workspaceMode"

    public static func workspaceMode(scene: String? = nil, in defaults: UserDefaults = .standard) -> UIExperienceMode {
        .restored(scene: scene, preference: defaults.string(forKey: workspaceKey))
    }

    public static func setWorkspaceMode(_ mode: UIExperienceMode, in defaults: UserDefaults = .standard) {
        defaults.set(mode.rawValue, forKey: workspaceKey)
    }
}
