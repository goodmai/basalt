import Foundation

struct GaugeRoPELayout: Sendable, Equatable {
    static let defaultCalibrationTokens = 512
    static let defaultCarrierRank = 2
    static let qwen35PartialRotaryFactor = 0.25

    let rotaryDims: Int
    let ropeBase: Float
    let calibrationTokens: Int
    let carrierRank: Int
    let codeRank: Int?

    init(
        rotaryDims: Int, ropeBase: Float, calibrationTokens: Int = GaugeRoPELayout.defaultCalibrationTokens,
        carrierRank: Int = GaugeRoPELayout.defaultCarrierRank, codeRank: Int? = nil
    ) {
        self.rotaryDims = rotaryDims
        self.ropeBase = ropeBase
        self.calibrationTokens = max(1, calibrationTokens)
        self.carrierRank = carrierRank
        self.codeRank = codeRank
    }

    init?(config root: [String: Any]) {
        let text = root["text_config"] as? [String: Any] ?? root
        let params = text["rope_parameters"] as? [String: Any] ?? text
        let kind = params["rope_type"] as? String ?? params["type"] as? String ?? "default"
        let factor = params["partial_rotary_factor"] ?? Self.qwen35PartialRotaryFactor
        guard kind == "default", let theta = RotaryDimensions.positiveFloat(params["rope_theta"]),
              let rotary = RotaryDimensions.count(text: text, factor: factor) else { return nil }
        self.init(rotaryDims: rotary, ropeBase: theta)
    }
}
