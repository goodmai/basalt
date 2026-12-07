import Foundation

enum RubricJSONSchemaValidator {
    static func matches(candidateJSON: String, schemaJSON: String) -> Bool {
        let candidateSpan = candidateJSON.utf8Span
        let schemaSpan = schemaJSON.utf8Span
        guard let instance = OrderedJSON.parse(candidateSpan.span),
              let rootSchema = OrderedJSON.parse(schemaSpan.span) else {
            return false
        }
        return validate(instance, against: rootSchema, rootSchema: rootSchema, depth: 0)
    }

    static func validate(
        _ value: OrderedJSON,
        against schema: OrderedJSON,
        rootSchema: OrderedJSON,
        depth: Int
    ) -> Bool {
        guard depth <= 64 else { return false }
        if case .scalar(let s) = schema { return s == "true" }
        guard case .object = schema else { return false }
        guard checkRef(value, schema: schema, root: rootSchema, depth: depth),
              checkCombinators(value, schema: schema, root: rootSchema, depth: depth),
              checkLiterals(value, schema: schema),
              checkType(value, schema: schema) else {
            return false
        }
        return switch value {
        case .object(let members): validateObject(members, schema: schema, root: rootSchema, depth: depth)
        case .array(let items): validateArray(items, schema: schema, root: rootSchema, depth: depth)
        case .scalar(let raw): validateScalar(raw, schema: schema)
        }
    }

    private static func checkRef(
        _ value: OrderedJSON,
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int
    ) -> Bool {
        guard case .scalar(let rawRef)? = schema["$ref"] else { return true }
        let pointer = OrderedJSON.Reader.decoded(rawRef)
        guard let target = resolvePointer(pointer, in: root) else { return false }
        return validate(value, against: target, rootSchema: root, depth: depth + 1)
    }

    private static func checkCombinators(
        _ value: OrderedJSON,
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int
    ) -> Bool {
        if case .array(let list)? = schema["allOf"] {
            guard list.allSatisfy({ validate(value, against: $0, rootSchema: root, depth: depth + 1) }) else {
                return false
            }
        }
        if case .array(let list)? = schema["anyOf"] {
            guard list.contains(where: { validate(value, against: $0, rootSchema: root, depth: depth + 1) }) else {
                return false
            }
        }
        if case .array(let list)? = schema["oneOf"] {
            let matches = list.filter { validate(value, against: $0, rootSchema: root, depth: depth + 1) }.count
            guard matches == 1 else { return false }
        }
        return true
    }

    private static func checkLiterals(_ value: OrderedJSON, schema: OrderedJSON) -> Bool {
        if let constant = schema["const"], !equalJSON(value, constant) {
            return false
        }
        if case .array(let options)? = schema["enum"] {
            guard options.contains(where: { equalJSON(value, $0) }) else { return false }
        }
        return true
    }

    private static func checkType(_ value: OrderedJSON, schema: OrderedJSON) -> Bool {
        guard let rawType = schema["type"] else { return true }
        let allowed: [String] = switch rawType {
        case .scalar(let s): [OrderedJSON.Reader.decoded(s)]
        case .array(let list): list.compactMap { if case .scalar(let s) = $0 { OrderedJSON.Reader.decoded(s) } else { nil } }
        case .object: []
        }
        guard !allowed.isEmpty else { return false }
        return allowed.contains { isValue(value, ofType: $0) }
    }

    private static func validateObject(
        _ members: [OrderedJSON.Member],
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int
    ) -> Bool {
        if let minP = numberValue(schema["minProperties"]), Double(members.count) < minP { return false }
        if let maxP = numberValue(schema["maxProperties"]), Double(members.count) > maxP { return false }
        let byKey = Dictionary(members.map { ($0.key, $0.value) }, uniquingKeysWith: { _, latest in latest })
        guard checkRequiredKeys(in: byKey, schema: schema) else { return false }
        return checkProperties(in: byKey, schema: schema, root: root, depth: depth)
    }

    private static func checkRequiredKeys(in byKey: [String: OrderedJSON], schema: OrderedJSON) -> Bool {
        guard case .array(let req)? = schema["required"] else { return true }
        return req.allSatisfy { item in
            guard case .scalar(let quoted) = item else { return false }
            return byKey[OrderedJSON.Reader.decoded(quoted)] != nil
        }
    }

    private static func checkProperties(
        in byKey: [String: OrderedJSON],
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int
    ) -> Bool {
        let propMap: [String: OrderedJSON] = if case .object(let props)? = schema["properties"] {
            Dictionary(uniqueKeysWithValues: props.map { ($0.key, $0.value) })
        } else {
            [:]
        }
        for (key, propSchema) in propMap {
            if let propValue = byKey[key], !validate(propValue, against: propSchema, rootSchema: root, depth: depth + 1) {
                return false
            }
        }
        guard let additional = schema["additionalProperties"] else { return true }
        return byKey.allSatisfy { key, propValue in
            propMap[key] != nil || validate(propValue, against: additional, rootSchema: root, depth: depth + 1)
        }
    }

    private static func validateArray(
        _ items: [OrderedJSON],
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int
    ) -> Bool {
        if let minItems = numberValue(schema["minItems"]), Double(items.count) < minItems { return false }
        if let maxItems = numberValue(schema["maxItems"]), Double(items.count) > maxItems { return false }
        if let itemSchema = schema["items"] {
            for item in items where !validate(item, against: itemSchema, rootSchema: root, depth: depth + 1) {
                return false
            }
        }
        return true
    }
}

private extension RubricJSONSchemaValidator {
    static func validateScalar(_ raw: String, schema: OrderedJSON) -> Bool {
        if raw.hasPrefix("\"") {
            let text = OrderedJSON.Reader.decoded(raw)
            if let minLen = numberValue(schema["minLength"]), Double(text.count) < minLen { return false }
            if let maxLen = numberValue(schema["maxLength"]), Double(text.count) > maxLen { return false }
            if case .scalar(let patternQuoted)? = schema["pattern"] {
                let pattern = OrderedJSON.Reader.decoded(patternQuoted)
                guard let regex = try? NSRegularExpression(pattern: pattern) else { return false }
                let range = NSRange(text.startIndex ..< text.endIndex, in: text)
                if regex.firstMatch(in: text, range: range) == nil { return false }
            }
            return true
        }
        if raw != "true", raw != "false", raw != "null", let num = Double(raw), num.isFinite {
            if let lo = numberValue(schema["minimum"]), num < lo { return false }
            if let hi = numberValue(schema["maximum"]), num > hi { return false }
            if let loEx = numberValue(schema["exclusiveMinimum"]), num <= loEx { return false }
            if let hiEx = numberValue(schema["exclusiveMaximum"]), num >= hiEx { return false }
        }
        return true
    }

    static func isValue(_ value: OrderedJSON, ofType type: String) -> Bool {
        switch (value, type) {
        case (.object, "object"), (.array, "array"): return true
        case (.scalar(let raw), _):
            switch type {
            case "string": return raw.hasPrefix("\"")
            case "boolean": return raw == "true" || raw == "false"
            case "null": return raw == "null"
            case "number": return Double(raw)?.isFinite == true && raw != "true" && raw != "false"
            case "integer":
                guard let d = Double(raw), d.isFinite, raw != "true", raw != "false" else { return false }
                return d.rounded() == d
            default: return false
            }
        default: return false
        }
    }

    static func numberValue(_ node: OrderedJSON?) -> Double? {
        guard case .scalar(let raw)? = node, !raw.hasPrefix("\""), raw != "true", raw != "false" else { return nil }
        return Double(raw)
    }

    static func equalJSON(_ lhs: OrderedJSON, _ rhs: OrderedJSON) -> Bool {
        switch (lhs, rhs) {
        case (.scalar(let a), .scalar(let b)):
            if a == b { return true }
            if a.hasPrefix("\"") && b.hasPrefix("\"") {
                return OrderedJSON.Reader.decoded(a) == OrderedJSON.Reader.decoded(b)
            }
            if !a.hasPrefix("\""), !b.hasPrefix("\""), let da = Double(a), let db = Double(b) {
                return da == db
            }
            return false
        case (.array(let a), .array(let b)):
            return a.count == b.count && zip(a, b).allSatisfy(equalJSON)
        case (.object(let a), .object(let b)):
            guard a.count == b.count else { return false }
            let mapA = Dictionary(uniqueKeysWithValues: a.map { ($0.key, $0.value) })
            let mapB = Dictionary(uniqueKeysWithValues: b.map { ($0.key, $0.value) })
            return mapA.count == mapB.count && mapA.allSatisfy { k, v in mapB[k].map { equalJSON(v, $0) } ?? false }
        default:
            return false
        }
    }

    static func resolvePointer(_ pointer: String, in root: OrderedJSON) -> OrderedJSON? {
        guard pointer == "#" || pointer.hasPrefix("#/") else { return nil }
        if pointer == "#" { return root }
        var current = root
        for part in pointer.dropFirst(2).split(separator: "/", omittingEmptySubsequences: false) {
            let key = part.replacingOccurrences(of: "~1", with: "/").replacingOccurrences(of: "~0", with: "~")
            if let next = current[key] {
                current = next
            } else if case .array(let list) = current, let idx = Int(key), list.indices.contains(idx) {
                current = list[idx]
            } else {
                return nil
            }
        }
        return current
    }
}
