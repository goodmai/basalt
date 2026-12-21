import Foundation

package enum ScultaScene {
    package static let planLimit = 16_384
    package static let schema = """
    {"type":"object","properties":{"parts":{"type":"array","minItems":1,"maxItems":32,\
    "items":{"type":"array","minItems":7,"maxItems":7,"items":{"type":"integer"}}}},\
    "required":["parts"],"additionalProperties":false}
    """

    package static func render(_ plan: Data) throws(BasaltError) -> String {
        guard plan.count <= planLimit, case .object(let fields) = OrderedJSON.parse(plan),
              fields.count == 1, let parts = fields.first, parts.key == "parts",
              case .array(let rows) = parts.value, (1...32).contains(rows.count) else {
            throw .invalidRequestStructure(details: "Expected a Sculta plan with only parts (1...32) within 16 KiB")
        }
        var result = "units(\"mm\")\n"
        for (index, row) in rows.enumerated() {
            result += try part(row, index: index)
        }
        return result
    }

    private static func part(_ row: OrderedJSON, index: Int) throws(BasaltError) -> String {
        let invalid = BasaltError.invalidRequestStructure(
            details: "Part \(index) needs [shape 0...2, three sizes 1...1000, three centres -10000...10000] in integer mm")
        guard case .array(let fields) = row, fields.count == 7 else { throw invalid }
        let v = fields.compactMap { field -> Int? in
            guard case .scalar(let token) = field else { return nil }
            return Int(token)
        }
        guard v.count == 7, v[1...3].allSatisfy({ (1...1000).contains($0) }),
              v[4...6].allSatisfy({ (-10000...10000).contains($0) }) else { throw invalid }
        let shape: String
        switch v[0] {
        case 0: shape = "box(1,1,1)"
        case 1: shape = "cyl(0.5,1)"
        case 2: shape = "sphere(0.5)"
        default: throw invalid
        }
        return "part\(index) = \(shape) | scale(\(v[1]),\(v[2]),\(v[3])) | move(\(v[4]),\(v[5]),\(v[6]))\n"
    }
}
