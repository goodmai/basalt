import BasaltCore
import Foundation

enum RotaryDimensions {
    static func count(headDim: Int, factor: Float) -> Int? {
        guard headDim > 0, headDim <= Int32.max, factor > 0, factor <= 1,
              let width = Int(exactly: (Float(headDim) * factor).rounded(.towardZero)),
              width > 0, width <= headDim, width.isMultiple(of: 2) else { return nil }
        return width
    }

    static func count(text: [String: Any], factor: Any?) -> Int? {
        guard let heads = dimension(text["num_attention_heads"]), let fraction = positiveFloat(factor) else { return nil }
        if let explicit = text["head_dim"] {
            guard let headDim = dimension(explicit) else { return nil }
            return count(headDim: headDim, factor: fraction)
        }
        guard let hidden = dimension(text["hidden_size"]), hidden.isMultiple(of: heads) else { return nil }
        return count(headDim: hidden / heads, factor: fraction)
    }

    static func positiveFloat(_ raw: Any?) -> Float? {
        guard let number = raw as? NSNumber else { return nil }
        let value: Float
        switch JSONNumber(number) {
        case .boolean: return nil
        case .integer(let integer): value = Float(integer)
        case .floating(let double): value = Float(double)
        }
        return value.isFinite && value > 0 ? value : nil
    }

    private static func dimension(_ raw: Any?) -> Int? {
        guard let number = raw as? NSNumber, case .integer(let value) = JSONNumber(number),
              value > 0, value <= Int32.max else { return nil }
        return value
    }
}
