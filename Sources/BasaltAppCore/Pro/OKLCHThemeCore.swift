import Foundation

public struct OKLCHColor: Codable, Sendable, Equatable, Hashable {
    public let lightness: Double
    public let chroma: Double
    public let hue: Double

    public init(lightness: Double, chroma: Double, hue: Double) {
        self.lightness = min(max(0, lightness), 1)
        self.chroma = min(max(0, chroma), 0.4)
        let wrapped = hue.truncatingRemainder(dividingBy: 360)
        self.hue = wrapped < 0 ? wrapped + 360 : wrapped
    }
}

public struct SRGBColor: Codable, Sendable, Equatable, Hashable {
    public let red: Double
    public let green: Double
    public let blue: Double

    public init(red: Double, green: Double, blue: Double) {
        self.red = min(max(0, red), 1)
        self.green = min(max(0, green), 1)
        self.blue = min(max(0, blue), 1)
    }

    public var hexString: String {
        let r = Int((red * 255).rounded())
        let g = Int((green * 255).rounded())
        let b = Int((blue * 255).rounded())
        return String(format: "#%02X%02X%02X", r, g, b)
    }

    public var relativeLuminance: Double {
        0.2126 * Self.toLinear(red) + 0.7152 * Self.toLinear(green) + 0.0722 * Self.toLinear(blue)
    }

    public static func toLinear(_ channel: Double) -> Double {
        channel <= 0.04045 ? channel / 12.92 : pow((channel + 0.055) / 1.055, 2.4)
    }

    public static func fromLinear(_ linear: Double) -> Double {
        let c = min(max(0, linear), 1)
        return c <= 0.0031308 ? 12.92 * c : 1.055 * pow(c, 1.0 / 2.4) - 0.055
    }
}

public enum WCAGContrastLevel: String, Sendable, Equatable {
    case aaa = "AAA"
    case aa = "AA"
    case aaControl = "AA-3:1"
    case fail = "Fail"

    public var passesText: Bool {
        self == .aaa || self == .aa
    }

    public var passesControl: Bool {
        self != .fail
    }
}

public enum OKLCHMath {
    public static func contrastRatio(foreground: SRGBColor, background: SRGBColor) -> Double {
        let l1 = foreground.relativeLuminance
        let l2 = background.relativeLuminance
        let lighter = max(l1, l2)
        let darker = min(l1, l2)
        return (lighter + 0.05) / (darker + 0.05)
    }

    public static func wcagLevel(ratio: Double) -> WCAGContrastLevel {
        if ratio >= 7.0 { return .aaa }
        if ratio >= 4.5 { return .aa }
        if ratio >= 3.0 { return .aaControl }
        return .fail
    }

    public static func toSRGB(_ oklch: OKLCHColor) -> SRGBColor {
        let raw = linearSRGB(l: oklch.lightness, c: oklch.chroma, hDeg: oklch.hue)
        if inGamut(raw) {
            return SRGBColor(
                red: SRGBColor.fromLinear(raw.r),
                green: SRGBColor.fromLinear(raw.g),
                blue: SRGBColor.fromLinear(raw.b)
            )
        }
        var lo = 0.0
        var hi = oklch.chroma
        for _ in 0..<18 {
            let mid = (lo + hi) * 0.5
            let probe = linearSRGB(l: oklch.lightness, c: mid, hDeg: oklch.hue)
            if inGamut(probe) { lo = mid } else { hi = mid }
        }
        let fitted = linearSRGB(l: oklch.lightness, c: lo, hDeg: oklch.hue)
        return SRGBColor(
            red: SRGBColor.fromLinear(fitted.r),
            green: SRGBColor.fromLinear(fitted.g),
            blue: SRGBColor.fromLinear(fitted.b)
        )
    }

    public static func fromSRGB(_ srgb: SRGBColor) -> OKLCHColor {
        let r = SRGBColor.toLinear(srgb.red)
        let g = SRGBColor.toLinear(srgb.green)
        let b = SRGBColor.toLinear(srgb.blue)
        let l = cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
        let m = cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
        let s = cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
        let okL = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
        let okA = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
        let okB = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
        let c = hypot(okA, okB)
        let h = atan2(okB, okA) * 180.0 / .pi
        return OKLCHColor(lightness: okL, chroma: c, hue: h)
    }

    public static func ensureContrast(
        foreground: OKLCHColor,
        against background: SRGBColor,
        minimumRatio: Double,
        preferLighter: Bool
    ) -> SRGBColor {
        let initial = toSRGB(foreground)
        if contrastRatio(foreground: initial, background: background) >= minimumRatio {
            return initial
        }
        var l = foreground.lightness
        let step = preferLighter ? 0.02 : -0.02
        for _ in 0..<50 {
            l = min(max(0, l + step), 1)
            let candidate = toSRGB(OKLCHColor(lightness: l, chroma: foreground.chroma, hue: foreground.hue))
            if contrastRatio(foreground: candidate, background: background) >= minimumRatio {
                return candidate
            }
        }
        return preferLighter ? SRGBColor(red: 0.98, green: 0.98, blue: 0.99) : SRGBColor(red: 0.05, green: 0.06, blue: 0.08)
    }

    private static func linearSRGB(l: Double, c: Double, hDeg: Double) -> (r: Double, g: Double, b: Double) {
        let rad = hDeg * .pi / 180.0
        let a = c * cos(rad)
        let b = c * sin(rad)
        let lComp = l + 0.3963377774 * a + 0.2158037573 * b
        let mComp = l - 0.1055613458 * a - 0.0638541728 * b
        let sComp = l - 0.0894841775 * a - 1.2914855480 * b
        let l3 = lComp * lComp * lComp
        let m3 = mComp * mComp * mComp
        let s3 = sComp * sComp * sComp
        let r = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
        let g = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
        let bl = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3
        return (r, g, bl)
    }

    private static func inGamut(_ rgb: (r: Double, g: Double, b: Double)) -> Bool {
        let eps = 0.0005
        return rgb.r >= -eps && rgb.r <= 1 + eps &&
            rgb.g >= -eps && rgb.g <= 1 + eps &&
            rgb.b >= -eps && rgb.b <= 1 + eps
    }
}

public struct OKLCHThemeSeed: Codable, Sendable, Equatable, Hashable, Identifiable {
    public let id: String
    public var nameKey: String
    public var accentLightness: Double
    public var accentChroma: Double
    public var accentHue: Double
    public var enhancedReadability: Bool

    public init(
        id: String = "custom",
        nameKey: String = "Custom",
        accentLightness: Double = 0.56,
        accentChroma: Double = 0.18,
        accentHue: Double = 258,
        enhancedReadability: Bool = false
    ) {
        self.id = id
        self.nameKey = nameKey
        self.accentLightness = min(max(0.25, accentLightness), 0.85)
        self.accentChroma = min(max(0.02, accentChroma), 0.30)
        let wrapped = accentHue.truncatingRemainder(dividingBy: 360)
        self.accentHue = wrapped < 0 ? wrapped + 360 : wrapped
        self.enhancedReadability = enhancedReadability
    }

    public static let presets: [OKLCHThemeSeed] = [
        OKLCHThemeSeed(id: "basalt-indigo", nameKey: "Basalt Indigo", accentLightness: 0.54, accentChroma: 0.19, accentHue: 262),
        OKLCHThemeSeed(id: "obsidian-emerald", nameKey: "Obsidian Emerald", accentLightness: 0.52, accentChroma: 0.15, accentHue: 158),
        OKLCHThemeSeed(id: "copper-dusk", nameKey: "Copper Dusk", accentLightness: 0.55, accentChroma: 0.16, accentHue: 42),
        OKLCHThemeSeed(id: "glacier-cyan", nameKey: "Glacier Cyan", accentLightness: 0.54, accentChroma: 0.14, accentHue: 220),
    ]
}

public struct OKLCHThemePalette: Sendable, Equatable {
    public let isDark: Bool
    public let bgPrimary: SRGBColor
    public let bgSurface: SRGBColor
    public let textPrimary: SRGBColor
    public let textSecondary: SRGBColor
    public let accent: SRGBColor
    public let accentForeground: SRGBColor
    public let border: SRGBColor
    public let success: SRGBColor
    public let warning: SRGBColor
    public let danger: SRGBColor
    public let info: SRGBColor
    public let captionMinPointSize: Double

    public var primaryTextContrast: Double {
        OKLCHMath.contrastRatio(foreground: textPrimary, background: bgPrimary)
    }

    public var secondaryTextContrast: Double {
        OKLCHMath.contrastRatio(foreground: textSecondary, background: bgSurface)
    }

    public var accentControlContrast: Double {
        OKLCHMath.contrastRatio(foreground: accent, background: bgSurface)
    }

    public var accentButtonContrast: Double {
        OKLCHMath.contrastRatio(foreground: accentForeground, background: accent)
    }

    public var passesAllWCAG: Bool {
        primaryTextContrast >= 4.5 &&
            secondaryTextContrast >= 4.5 &&
            accentControlContrast >= 3.0 &&
            accentButtonContrast >= 4.5
    }
}

public enum OKLCHThemeGenerator {
    public static func lightPalette(from seed: OKLCHThemeSeed) -> OKLCHThemePalette {
        let bgPrimary = OKLCHMath.toSRGB(OKLCHColor(lightness: 0.985, chroma: 0.006, hue: seed.accentHue))
        let bgSurface = OKLCHMath.toSRGB(OKLCHColor(lightness: 0.955, chroma: 0.012, hue: seed.accentHue))
        let textPrimary = OKLCHMath.ensureContrast(
            foreground: OKLCHColor(lightness: 0.21, chroma: 0.02, hue: seed.accentHue),
            against: bgPrimary, minimumRatio: 7.0, preferLighter: false
        )
        let textSecondary = OKLCHMath.ensureContrast(
            foreground: OKLCHColor(lightness: 0.43, chroma: 0.025, hue: seed.accentHue),
            against: bgSurface, minimumRatio: 4.6, preferLighter: false
        )
        let accent = OKLCHMath.ensureContrast(
            foreground: OKLCHColor(lightness: seed.accentLightness, chroma: seed.accentChroma, hue: seed.accentHue),
            against: bgSurface, minimumRatio: 3.2, preferLighter: false
        )
        let accentForeground = bestButtonForeground(on: accent)
        let border = OKLCHMath.toSRGB(OKLCHColor(lightness: seed.enhancedReadability ? 0.68 : 0.84, chroma: 0.02, hue: seed.accentHue))
        return OKLCHThemePalette(
            isDark: false,
            bgPrimary: bgPrimary,
            bgSurface: bgSurface,
            textPrimary: textPrimary,
            textSecondary: textSecondary,
            accent: accent,
            accentForeground: accentForeground,
            border: border,
            success: OKLCHMath.ensureContrast(foreground: OKLCHColor(lightness: 0.50, chroma: 0.15, hue: 148), against: bgSurface, minimumRatio: 3.5, preferLighter: false),
            warning: OKLCHMath.ensureContrast(foreground: OKLCHColor(lightness: 0.56, chroma: 0.15, hue: 72), against: bgSurface, minimumRatio: 3.5, preferLighter: false),
            danger: OKLCHMath.ensureContrast(foreground: OKLCHColor(lightness: 0.52, chroma: 0.20, hue: 26), against: bgSurface, minimumRatio: 4.5, preferLighter: false),
            info: OKLCHMath.ensureContrast(foreground: OKLCHColor(lightness: 0.52, chroma: 0.16, hue: 245), against: bgSurface, minimumRatio: 4.5, preferLighter: false),
            captionMinPointSize: seed.enhancedReadability ? 12.0 : 11.0
        )
    }

    public static func darkPalette(derivedFrom lightSeed: OKLCHThemeSeed) -> OKLCHThemePalette {
        let bgPrimary = OKLCHMath.toSRGB(OKLCHColor(lightness: 0.17, chroma: 0.014, hue: lightSeed.accentHue))
        let bgSurface = OKLCHMath.toSRGB(OKLCHColor(lightness: 0.23, chroma: 0.018, hue: lightSeed.accentHue))
        let textPrimary = OKLCHMath.ensureContrast(
            foreground: OKLCHColor(lightness: 0.94, chroma: 0.012, hue: lightSeed.accentHue),
            against: bgPrimary, minimumRatio: 7.0, preferLighter: true
        )
        let textSecondary = OKLCHMath.ensureContrast(
            foreground: OKLCHColor(lightness: 0.75, chroma: 0.022, hue: lightSeed.accentHue),
            against: bgSurface, minimumRatio: 4.6, preferLighter: true
        )
        let darkAccentL = min(0.80, max(0.66, 1.24 - lightSeed.accentLightness))
        let accent = OKLCHMath.ensureContrast(
            foreground: OKLCHColor(lightness: darkAccentL, chroma: min(lightSeed.accentChroma, 0.22), hue: lightSeed.accentHue),
            against: bgSurface, minimumRatio: 3.4, preferLighter: true
        )
        let accentForeground = bestButtonForeground(on: accent)
        let border = OKLCHMath.toSRGB(OKLCHColor(lightness: lightSeed.enhancedReadability ? 0.50 : 0.36, chroma: 0.025, hue: lightSeed.accentHue))
        return OKLCHThemePalette(
            isDark: true,
            bgPrimary: bgPrimary,
            bgSurface: bgSurface,
            textPrimary: textPrimary,
            textSecondary: textSecondary,
            accent: accent,
            accentForeground: accentForeground,
            border: border,
            success: OKLCHMath.ensureContrast(foreground: OKLCHColor(lightness: 0.74, chroma: 0.15, hue: 148), against: bgSurface, minimumRatio: 4.5, preferLighter: true),
            warning: OKLCHMath.ensureContrast(foreground: OKLCHColor(lightness: 0.78, chroma: 0.15, hue: 78), against: bgSurface, minimumRatio: 4.5, preferLighter: true),
            danger: OKLCHMath.ensureContrast(foreground: OKLCHColor(lightness: 0.70, chroma: 0.19, hue: 26), against: bgSurface, minimumRatio: 4.5, preferLighter: true),
            info: OKLCHMath.ensureContrast(foreground: OKLCHColor(lightness: 0.74, chroma: 0.15, hue: 245), against: bgSurface, minimumRatio: 4.5, preferLighter: true),
            captionMinPointSize: lightSeed.enhancedReadability ? 12.0 : 11.0
        )
    }

    private static func bestButtonForeground(on background: SRGBColor) -> SRGBColor {
        let white = SRGBColor(red: 0.99, green: 0.99, blue: 1.0)
        let ink = SRGBColor(red: 0.07, green: 0.08, blue: 0.11)
        return OKLCHMath.contrastRatio(foreground: white, background: background) >=
            OKLCHMath.contrastRatio(foreground: ink, background: background) ? white : ink
    }
}
