import AppKit
import BasaltAppCore
import SwiftUI

public enum ComposerGlassID: Hashable, Sendable {
    case attach
    case imageMode
    case field
    case submitOrStop
    case attachmentChip(UUID)
}

public enum QuickAskGlassID: Hashable, Sendable {
    case promptBar
    case answerBody
    case statusFooter
}

private struct GlassPolicyOverrideKey: EnvironmentKey {
    static let defaultValue: GlassSurfacePolicy? = nil
}

public extension EnvironmentValues {
    var glassPolicyOverride: GlassSurfacePolicy? {
        get { self[GlassPolicyOverrideKey.self] }
        set { self[GlassPolicyOverrideKey.self] = newValue }
    }

    var glassSurfacePolicy: GlassSurfacePolicy {
        if let override = glassPolicyOverride {
            return override
        }
        return GlassSurfacePolicy(
            reduceTransparency: accessibilityReduceTransparency,
            reduceMotion: accessibilityReduceMotion,
            increaseContrast: colorSchemeContrast == .increased
        )
    }
}

public struct AdaptiveGlassModifier<S: InsettableShape>: ViewModifier {
    let elevation: GlassElevation
    let shape: S
    @Environment(\.glassSurfacePolicy) private var policy
    @Environment(\.colorScheme) private var colorScheme

    public init(elevation: GlassElevation, shape: S) {
        self.elevation = elevation
        self.shape = shape
    }

    public func body(content: Content) -> some View {
        let labelColor = colorScheme.glassLabel
        if policy.usesLiquidGlass {
            content
                .foregroundStyle(labelColor)
                .background {
                    shape.fill(colorScheme == .dark ? Color.white.opacity(0.06) : Color.white.opacity(0.55))
                }
                .glassEffect(glassSpec, in: shape)
                .overlay {
                    shape.strokeBorder(
                        labelColor.opacity(policy.strokeOpacity),
                        lineWidth: policy.increaseContrast ? 1.25 : 0.75
                    )
                }
        } else {
            content
                .foregroundStyle(labelColor)
                .background {
                    shape.fill(opaqueFill)
                }
                .overlay {
                    shape.strokeBorder(
                        labelColor.opacity(policy.strokeOpacity),
                        lineWidth: policy.increaseContrast ? 1.5 : 1.0
                    )
                }
        }
    }

    private var glassSpec: Glass {
        switch elevation {
        case .chromeRegular: .regular
        case .chromeInteractive: .regular.interactive()
        case .subtleClear: .clear
        case .prominentAction: .regular.tint(.accentColor).interactive()
        }
    }

    private var opaqueFill: AnyShapeStyle {
        switch elevation {
        case .prominentAction:
            AnyShapeStyle(Color.accentColor)
        case .chromeRegular, .chromeInteractive:
            AnyShapeStyle(Color(nsColor: .controlBackgroundColor))
        case .subtleClear:
            AnyShapeStyle(Color(nsColor: .windowBackgroundColor))
        }
    }
}

private extension ColorScheme {
    var glassLabel: Color {
        self == .dark ? Color.white.opacity(0.94) : Color.black.opacity(0.88)
    }
}

struct WorkspaceActionStyle: ButtonStyle {
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.isEnabled) private var isEnabled
    var prominent = false
    private static let lightDanger = OKLCHThemeGenerator.lightPalette(from: OKLCHThemeSeed.presets[0]).danger.swiftUIColor
    private static let darkDanger = OKLCHThemeGenerator.darkPalette(derivedFrom: OKLCHThemeSeed.presets[0]).danger.swiftUIColor
    private static let lightWarning = OKLCHThemeGenerator.lightPalette(from: OKLCHThemeSeed.presets[0]).warning.swiftUIColor
    private static let darkWarning = OKLCHThemeGenerator.darkPalette(derivedFrom: OKLCHThemeSeed.presets[0]).warning.swiftUIColor

    static func danger(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? darkDanger : lightDanger
    }

    static func warning(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? darkWarning : lightWarning
    }

    func makeBody(configuration: Configuration) -> some View {
        let emphasized = isEnabled && prominent
        let label = configuration.role == .destructive ? Self.danger(colorScheme) : colorScheme.glassLabel
        let fill = emphasized ? Color.accentColor : colorScheme.glassLabel
        configuration.label
            .symbolRenderingMode(.monochrome)
            .foregroundStyle(label)
            .tint(label)
            .fontWeight(emphasized ? .semibold : .regular)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(fill.opacity(configuration.isPressed ? 0.28 : emphasized ? 0.18 : 0.08), in: .capsule)
            .contentShape(.capsule)
            .opacity(isEnabled ? 1 : 0.55)
    }
}

public struct AdaptiveGlassButtonModifier: ViewModifier {
    let prominent: Bool
    @Environment(\.glassSurfacePolicy) private var policy
    @Environment(\.colorScheme) private var colorScheme

    public func body(content: Content) -> some View {
        let labelColor = colorScheme.glassLabel
        if policy.usesLiquidGlass {
            if prominent {
                content.buttonStyle(.glassProminent)
            } else {
                content.foregroundStyle(labelColor).buttonStyle(.glass)
            }
        } else {
            if prominent {
                content.buttonStyle(.borderedProminent)
            } else {
                content.foregroundStyle(labelColor).buttonStyle(.bordered)
            }
        }
    }
}

public extension View {
    func adaptiveGlass<S: InsettableShape>(_ elevation: GlassElevation, in shape: S) -> some View {
        modifier(AdaptiveGlassModifier(elevation: elevation, shape: shape))
    }

    func adaptiveGlassButton(prominent: Bool = false) -> some View {
        modifier(AdaptiveGlassButtonModifier(prominent: prominent))
    }
}
