import Foundation

extension OrderedJSON {
    package static func decodeExact<T: Codable>(
        _ type: T.Type, from data: Data, root: String = "",
        allowingNull: (String, String) -> Bool = { _, _ in false }
    ) -> T? {
        guard let input = OrderedJSON.parse(data), let value = try? JSONDecoder().decode(type, from: data),
              let encoded = try? JSONEncoder().encode(value), let expected = OrderedJSON.parse(encoded),
              exactFields(input, expected, parent: root, allowingNull) else { return nil }
        return value
    }

    private static func exactFields(
        _ input: OrderedJSON, _ expected: OrderedJSON, parent: String, _ allowingNull: (String, String) -> Bool
    ) -> Bool {
        switch (input, expected) {
        case (.scalar, .scalar): return true
        case (.array(let left), .array(let right)):
            return left.count == right.count && zip(left, right).allSatisfy { exactFields($0.0, $0.1, parent: parent, allowingNull) }
        case (.object(let members), .object(let fields)):
            let index = Dictionary(fields.lazy.map { ($0.key, $0.value) }, uniquingKeysWith: { first, _ in first })
            guard index.count == fields.count else { return false }
            var seen: Set<String> = []
            for member in members {
                guard seen.insert(member.key).inserted else { return false }
                if let value = index[member.key] {
                    guard exactFields(member.value, value, parent: member.key, allowingNull) else { return false }
                } else {
                    guard member.value == .scalar("null"), allowingNull(member.key, parent) else { return false }
                }
            }
            return fields.allSatisfy { seen.contains($0.key) }
        default: return false
        }
    }
}
