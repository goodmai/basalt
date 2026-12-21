import Foundation

package enum ScultaScene {
    package static let formatInstruction = """
        Respond with just a JSON object containing parts, a list of 1 to 32 solid primitives.
        Each part is exactly seven integers [kind,width,depth,height,x,y,z].
        Kind 0 is a box, 1 is a vertical cylinder, 2 is an ellipsoid.
        Dimensions are full extents in mm (1 to 1000). The last three values are centre coordinates
        in mm (-10000 to 10000). Z is up. Ground is z=0. Use the image as a reference if present.
        """
    package static let instruction = formatInstruction + "\n" + """
        Example of a round base: {"parts":[[1,40,40,6,0,0,3]]}
        """
    package static let planLimit = 16_384
    package static let schema = """
    {"type":"object","properties":{"parts":{"type":"array","minItems":1,"maxItems":32,\
    "items":{"type":"array","minItems":7,"maxItems":7,"items":{"type":"integer"}}}},\
    "required":["parts"],"additionalProperties":false}
    """

    package static func render(_ plan: Data) throws(BasaltError) -> String {
        try parse(plan).render()
    }

    package static func parse(_ plan: Data) throws(BasaltError) -> ScultaPlan {
        guard plan.count <= planLimit, case .object(let fields) = OrderedJSON.parse(plan),
              fields.count == 1, let parts = fields.first, parts.key == "parts",
              case .array(let rows) = parts.value, (1...32).contains(rows.count) else {
            throw .invalidRequestStructure(details: "Expected a Sculta plan with only parts (1...32) within 16 KiB")
        }
        var items = [ScultaPlan.Part]()
        for (index, row) in rows.enumerated() {
            items.append(try part(row, index: index))
        }
        return ScultaPlan(parts: items)
    }

    private static func part(_ row: OrderedJSON, index: Int) throws(BasaltError) -> ScultaPlan.Part {
        let invalid = BasaltError.invalidRequestStructure(
            details: "Part \(index) needs [shape 0...2, three sizes 1...1000, three centres -10000...10000] in integer mm")
        guard case .array(let fields) = row, fields.count == 7 else { throw invalid }
        let v = fields.compactMap { field -> Int? in
            guard case .scalar(let token) = field else { return nil }
            return Int(token)
        }
        guard v.count == 7, v[1...3].allSatisfy({ (1...1000).contains($0) }),
              v[4...6].allSatisfy({ (-10000...10000).contains($0) }) else { throw invalid }
        guard let kind = ScultaPlan.Kind(rawValue: v[0]) else { throw invalid }
        return ScultaPlan.Part(kind: kind, size: SIMD3(v[1], v[2], v[3]), center: SIMD3(v[4], v[5], v[6]))
    }
}

package struct ScultaPlan: Sendable, Equatable {
    package enum Kind: Int, Sendable {
        case box, cylinder, ellipsoid

        var source: String {
            switch self {
            case .box: "box(1,1,1)"
            case .cylinder: "cyl(0.5,1)"
            case .ellipsoid: "sphere(0.5)"
            }
        }
    }

    package struct Part: Sendable, Equatable {
        package let kind: Kind
        package let size: SIMD3<Int>
        package let center: SIMD3<Int>

        var dimensions: String { "\(size.x),\(size.y),\(size.z)" }
        var position: String { "\(center.x),\(center.y),\(center.z)" }
    }

    package let parts: [Part]

    package var json: String {
        let rows = parts.map { "[\($0.kind.rawValue),\($0.dimensions),\($0.position)]" }
        return "{\"parts\":[" + rows.joined(separator: ",") + "]}"
    }

    package func render() -> String {
        var result = "units(\"mm\")\n"
        for (index, part) in parts.enumerated() {
            result += "part\(index) = \(part.kind.source) | scale(\(part.dimensions)) | move(\(part.position))\n"
        }
        return result
    }
}
