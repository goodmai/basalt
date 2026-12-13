import BasaltAppCore
import Observation
import SwiftUI

extension SRGBColor {
    public var swiftUIColor: Color {
        Color(.sRGB, red: red, green: green, blue: blue, opacity: 1)
    }
}

@Observable @MainActor
public final class OKLCHThemeStudioModel {
    public var seed: OKLCHThemeSeed
    public private(set) var darkDerivedCount = 0

    public init(seed: OKLCHThemeSeed = OKLCHThemeSeed.presets[0]) {
        self.seed = seed
    }

    public var lightPalette: OKLCHThemePalette {
        OKLCHThemeGenerator.lightPalette(from: seed)
    }

    public var darkPalette: OKLCHThemePalette {
        OKLCHThemeGenerator.darkPalette(derivedFrom: seed)
    }

    public func selectPreset(_ preset: OKLCHThemeSeed) {
        let readability = seed.enhancedReadability
        var next = preset
        next.enhancedReadability = readability
        seed = next
    }

    public func generateDarkFromLight() {
        seed = OKLCHThemeSeed(
            id: seed.id,
            nameKey: seed.nameKey,
            accentLightness: min(0.62, max(0.46, seed.accentLightness)),
            accentChroma: min(0.22, max(0.10, seed.accentChroma)),
            accentHue: seed.accentHue,
            enhancedReadability: seed.enhancedReadability
        )
        darkDerivedCount += 1
    }

    public func reset() {
        seed = OKLCHThemeSeed.presets[0]
    }
}

public struct OKLCHThemeStudioView: View {
    @Bindable var model: OKLCHThemeStudioModel
    let onApply: (OKLCHThemeSeed) -> Void

    public init(
        model: OKLCHThemeStudioModel,
        onApply: @escaping (OKLCHThemeSeed) -> Void = { _ in }
    ) {
        self.model = model
        self.onApply = onApply
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            headerBar
            presetRow
            controlsCard
            HStack(spacing: 12) {
                palettePreviewCard(title: "Light Palette", palette: model.lightPalette)
                palettePreviewCard(title: "Dark Palette (OKLCH Derived)", palette: model.darkPalette)
            }
            footerBar
        }
        .padding(18)
        .frame(width: 680)
    }

    private var headerBar: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("OKLCH Theme Studio")
                    .font(.title3.weight(.semibold))
                Text("Perceptually uniform Light & Dark palettes with live WCAG contrast verification.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button {
                model.generateDarkFromLight()
            } label: {
                Label("Generate Dark from Light", systemImage: "moon.stars.fill")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(Color.accentColor, in: .capsule)
            }
            .buttonStyle(.plain)
        }
    }

    private var presetRow: some View {
        HStack(spacing: 8) {
            ForEach(OKLCHThemeSeed.presets) { preset in
                let accent = OKLCHThemeGenerator.lightPalette(from: preset).accent.swiftUIColor
                let isSelected = model.seed.id == preset.id
                Button {
                    model.selectPreset(preset)
                } label: {
                    HStack(spacing: 6) {
                        Circle().fill(accent).frame(width: 12, height: 12)
                        Text(LocalizedStringKey(preset.nameKey))
                            .font(.caption.weight(isSelected ? .semibold : .regular))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(
                        isSelected ? accent.opacity(0.18) : Color.secondary.opacity(0.10),
                        in: .capsule
                    )
                }
                .buttonStyle(.plain)
            }
            Spacer()
            Toggle("Enhanced Readability (≥ 12pt)", isOn: $model.seed.enhancedReadability)
                .toggleStyle(.switch)
                .controlSize(.small)
                .font(.caption)
        }
    }

    private var controlsCard: some View {
        VStack(spacing: 8) {
            sliderRow(
                label: "Lightness (L)",
                valueText: String(format: "%.2f", model.seed.accentLightness),
                value: $model.seed.accentLightness,
                range: 0.30...0.78
            )
            sliderRow(
                label: "Chroma (C)",
                valueText: String(format: "%.2f", model.seed.accentChroma),
                value: $model.seed.accentChroma,
                range: 0.04...0.26
            )
            sliderRow(
                label: "Hue (H)",
                valueText: String(format: "%.0f°", model.seed.accentHue),
                value: $model.seed.accentHue,
                range: 0...359
            )
        }
        .padding(12)
        .background(.quaternary.opacity(0.45), in: .rect(cornerRadius: 12))
    }

    private func sliderRow(
        label: LocalizedStringKey,
        valueText: String,
        value: Binding<Double>,
        range: ClosedRange<Double>
    ) -> some View {
        HStack(spacing: 10) {
            Text(label)
                .font(.caption.weight(.medium))
                .frame(width: 96, alignment: .leading)
            Slider(value: value, in: range)
            Text(verbatim: valueText)
                .font(.caption.monospacedDigit())
                .frame(width: 46, alignment: .trailing)
        }
    }
}

extension OKLCHThemeStudioView {
    private func palettePreviewCard(title: LocalizedStringKey, palette: OKLCHThemePalette) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(palette.textPrimary.swiftUIColor)
                Spacer()
                Text(verbatim: palette.passesAllWCAG ? "WCAG PASS" : "WCAG CHECK")
                    .font(.system(size: palette.captionMinPointSize, weight: .bold))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(
                        (palette.passesAllWCAG ? palette.success : palette.danger).swiftUIColor.opacity(0.20),
                        in: .capsule
                    )
                    .foregroundStyle((palette.passesAllWCAG ? palette.success : palette.danger).swiftUIColor)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Primary Surface Headline")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(palette.textPrimary.swiftUIColor)
                Text("Secondary telemetry caption text")
                    .font(.system(size: palette.captionMinPointSize))
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
                HStack(spacing: 6) {
                    Text("Primary Action")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(palette.accentForeground.swiftUIColor)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(palette.accent.swiftUIColor, in: .capsule)
                    Spacer()
                    swatchDot(palette.success)
                    swatchDot(palette.warning)
                    swatchDot(palette.danger)
                    swatchDot(palette.info)
                }
            }
            .padding(10)
            .background(palette.bgSurface.swiftUIColor, in: .rect(cornerRadius: 10))
            .overlay {
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(palette.border.swiftUIColor, lineWidth: 1)
            }

            contrastRow(label: "Text", ratio: palette.primaryTextContrast, palette: palette)
            contrastRow(label: "Secondary", ratio: palette.secondaryTextContrast, palette: palette)
            contrastRow(label: "Accent", ratio: palette.accentControlContrast, palette: palette)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(palette.bgPrimary.swiftUIColor, in: .rect(cornerRadius: 14))
        .overlay {
            RoundedRectangle(cornerRadius: 14)
                .strokeBorder(palette.border.swiftUIColor, lineWidth: 1)
        }
    }

    private func swatchDot(_ color: SRGBColor) -> some View {
        Circle().fill(color.swiftUIColor).frame(width: 10, height: 10)
    }

    private func contrastRow(label: LocalizedStringKey, ratio: Double, palette: OKLCHThemePalette) -> some View {
        let level = OKLCHMath.wcagLevel(ratio: ratio)
        return HStack {
            Text(label)
                .font(.system(size: palette.captionMinPointSize))
                .foregroundStyle(palette.textSecondary.swiftUIColor)
            Spacer()
            Text(verbatim: String(format: "%.1f:1 · %@", ratio, level.rawValue))
                .font(.system(size: palette.captionMinPointSize, design: .monospaced).weight(.semibold))
                .foregroundStyle(palette.textPrimary.swiftUIColor)
        }
    }

    private var footerBar: some View {
        HStack {
            Text(verbatim: "Accent \(model.lightPalette.accent.hexString) / \(model.darkPalette.accent.hexString)")
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
            Spacer()
            Button("Reset") { model.reset() }
                .controlSize(.small)
                .buttonStyle(.bordered)
            Button {
                onApply(model.seed)
            } label: {
                Text("Apply Theme")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
                    .background(Color.accentColor, in: .capsule)
            }
            .buttonStyle(.plain)
        }
    }
}
