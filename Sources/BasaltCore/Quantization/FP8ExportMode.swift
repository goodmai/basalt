package enum FP8ExportMode: String, Sendable, Equatable, CaseIterable {
    case fp8E4M3 = "fp8_e4m3"
    case fp8E5M2 = "fp8_e5m2"
    case mxfp8 = "mxfp8"

    package static let metadataKey = "basalt_fp8_mode"

    package var format: FP8Format {
        switch self {
        case .fp8E4M3, .mxfp8: .e4m3fn
        case .fp8E5M2: .e5m2
        }
    }

    package var isMXFP8: Bool { self == .mxfp8 }

    package var quantMethodName: String {
        isMXFP8 ? "mxfp8" : "fp8"
    }

    package var effectiveBitsPerWeight: Double {
        isMXFP8 ? 8.25 : 8.0
    }
}
