import Foundation
import MLXLMCommon
import BasaltCore

enum XMLToolGrammar {
    enum ConstraintResolution: Equatable, Sendable {
        case none
        case constrained(format: ResponseFormat, forcedToolName: String?, rawJSONToolName: String?)
        case unconstrainedForced(toolName: String, reason: String)
    }

    private enum ValueKind: Equatable, Sendable {
        case text
        case integer
        case number
        case boolean
        case enumeration([String])
    }

    private enum AdditionalPolicy: Equatable, Sendable {
        case unspecified
        case allowed
        case forbidden
    }

    private struct ParameterRule: Equatable, Sendable {
        let name: String
        let valueKind: ValueKind
        let required: Bool
    }

    private struct ParsedTool: Equatable, Sendable {
        let name: String
        let parameters: [ParameterRule]
        let allowsAdditionalParameters: Bool
    }

    private struct HelperNeeds {
        var paramValue = false
        var anyParam = false
        var integer = false
        var number = false
        var boolean = false
    }

    static func forTool(_ tool: ToolDefinition) -> String? {
        guard let parsed = parseTool(tool) else { return nil }
        return renderGrammar(for: parsed)
    }

    static func responseFormat(for tool: ToolDefinition) -> ResponseFormat? {
        forTool(tool).map { .grammar($0) }
    }

    static func resolveConstraint(
        for request: GenerationRequest,
        toolCallFormat: ToolCallFormat?
    ) -> ConstraintResolution {
        let forcedTool = request.toolChoice?.forcedTool.flatMap { name in
            request.tools?.first { $0.name == name }
        }
        guard let forcedTool else {
            guard let format = request.responseFormat else { return .none }
            return .constrained(format: format, forcedToolName: nil, rawJSONToolName: nil)
        }
        guard toolCallFormat == .xmlFunction else {
            let format = forcedTool.parametersJSON.map { ResponseFormat.jsonSchema($0) } ?? .jsonObject
            return .constrained(format: format, forcedToolName: forcedTool.name, rawJSONToolName: forcedTool.name)
        }
        guard let grammar = forTool(forcedTool) else {
            return .unconstrainedForced(
                toolName: forcedTool.name,
                reason: "the tool parameters cannot be compiled into an XML tool grammar")
        }
        return .constrained(format: .grammar(grammar), forcedToolName: forcedTool.name, rawJSONToolName: nil)
    }

    static func escapeLiteral(_ text: String) -> String {
        var escaped = ""
        escaped.reserveCapacity(text.utf8.count)
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x5C: escaped += "\\\\"
            case 0x22: escaped += "\\\""
            case 0x0A: escaped += "\\n"
            case 0x0D: escaped += "\\r"
            case 0x09: escaped += "\\t"
            case 0x00: escaped += "\\0"
            case 0x01 ... 0x1F, 0x7F:
                let hex = String(scalar.value, radix: 16, uppercase: true)
                escaped += "\\u" + String(repeating: "0", count: 4 - hex.count) + hex
            default:
                escaped.unicodeScalars.append(scalar)
            }
        }
        return escaped
    }
}

extension XMLToolGrammar {
    private static func parseTool(_ tool: ToolDefinition) -> ParsedTool? {
        guard !tool.name.isEmpty else { return nil }
        guard let json = tool.parametersJSON else {
            return ParsedTool(name: tool.name, parameters: [], allowsAdditionalParameters: true)
        }
        guard let value = try? JSONDecoder().decode(JSONValue.self, from: Data(json.utf8)),
              case .object(let schema) = value,
              schema["$ref"] == nil else {
            return nil
        }
        if let typeValue = schema["type"], typeValue != .string("object") {
            return nil
        }
        guard let requiredList = parseRequired(schema["required"]),
              let additional = parseAdditionalProperties(schema["additionalProperties"]) else {
            return nil
        }
        return parseParameters(
            toolName: tool.name,
            propertiesValue: schema["properties"],
            propertyOrder: orderedPropertyNames(in: json),
            requiredOrder: requiredList,
            additional: additional)
    }

    private static func parseRequired(_ value: JSONValue?) -> [String]? {
        guard let value else { return [] }
        guard case .array(let items) = value else { return nil }
        var required: [String] = []
        var seen: Set<String> = []
        for item in items {
            guard case .string(let name) = item, !name.isEmpty else { return nil }
            if seen.insert(name).inserted { required.append(name) }
        }
        return required
    }

    private static func parseAdditionalProperties(_ value: JSONValue?) -> AdditionalPolicy? {
        guard let value else { return .unspecified }
        switch value {
        case .bool(true), .object: return .allowed
        case .bool(false): return .forbidden
        default: return nil
        }
    }

    private static func parseParameters(
        toolName: String,
        propertiesValue: JSONValue?,
        propertyOrder: [String],
        requiredOrder: [String],
        additional: AdditionalPolicy
    ) -> ParsedTool? {
        guard let propertiesValue else {
            let params = requiredOrder.map { ParameterRule(name: $0, valueKind: .text, required: true) }
            return ParsedTool(
                name: toolName,
                parameters: params,
                allowsAdditionalParameters: additional != .forbidden)
        }
        guard case .object(let properties) = propertiesValue else { return nil }
        let requiredSet = Set(requiredOrder)
        let names = mergedParameterOrder(properties: properties, declared: propertyOrder, required: requiredOrder)
        var params: [ParameterRule] = []
        params.reserveCapacity(names.count)
        for name in names {
            guard !name.isEmpty else { return nil }
            params.append(ParameterRule(
                name: name,
                valueKind: parseValueKind(properties[name]),
                required: requiredSet.contains(name)))
        }
        return ParsedTool(
            name: toolName,
            parameters: params,
            allowsAdditionalParameters: additional == .allowed)
    }

    private static func mergedParameterOrder(
        properties: [String: JSONValue],
        declared: [String],
        required: [String]
    ) -> [String] {
        var ordered: [String] = []
        var seen: Set<String> = []
        for name in declared where properties[name] != nil && seen.insert(name).inserted {
            ordered.append(name)
        }
        for name in properties.keys.sorted() where seen.insert(name).inserted {
            ordered.append(name)
        }
        for name in required where seen.insert(name).inserted {
            ordered.append(name)
        }
        return ordered
    }

    private static func parseValueKind(_ schema: JSONValue?) -> ValueKind {
        guard case .object(let dict) = schema else { return .text }
        if case .array(let items) = dict["enum"], !items.isEmpty,
           let literals = parseEnumLiterals(items) {
            return .enumeration(literals)
        }
        guard case .string(let type) = dict["type"] else { return .text }
        switch type {
        case "integer": return .integer
        case "number": return .number
        case "boolean": return .boolean
        default: return .text
        }
    }

    private static func parseEnumLiterals(_ items: [JSONValue]) -> [String]? {
        var literals: [String] = []
        var seen: Set<String> = []
        for item in items {
            let text: String
            switch item {
            case .string(let value):
                guard !value.contains("</parameter>") else { return nil }
                text = value
            case .int(let value):
                text = String(value)
            case .double(let value):
                guard value.isFinite else { return nil }
                text = String(value)
            case .bool(let value):
                text = value ? "true" : "false"
            case .null, .array, .object:
                return nil
            }
            if seen.insert(text).inserted { literals.append(text) }
        }
        return literals
    }
}

extension XMLToolGrammar {
    static func orderedPropertyNames(in json: String) -> [String] {
        let bytes = Array(json.utf8)
        var cursor = 0
        skipWhitespace(bytes, &cursor)
        guard cursor < bytes.count, bytes[cursor] == 0x7B else { return [] }
        cursor += 1
        while cursor < bytes.count {
            skipWhitespace(bytes, &cursor)
            if cursor >= bytes.count || bytes[cursor] == 0x7D { return [] }
            guard let key = readJSONString(bytes, &cursor) else { return [] }
            skipWhitespace(bytes, &cursor)
            guard cursor < bytes.count, bytes[cursor] == 0x3A else { return [] }
            cursor += 1
            skipWhitespace(bytes, &cursor)
            if key == "properties", cursor < bytes.count, bytes[cursor] == 0x7B {
                return readObjectKeys(bytes, &cursor)
            }
            guard skipJSONValue(bytes, &cursor) else { return [] }
            skipWhitespace(bytes, &cursor)
            if cursor < bytes.count, bytes[cursor] == 0x2C { cursor += 1 }
        }
        return []
    }

    private static func readObjectKeys(_ bytes: [UInt8], _ cursor: inout Int) -> [String] {
        guard cursor < bytes.count, bytes[cursor] == 0x7B else { return [] }
        cursor += 1
        var keys: [String] = []
        while cursor < bytes.count {
            skipWhitespace(bytes, &cursor)
            if cursor >= bytes.count || bytes[cursor] == 0x7D { return keys }
            guard let key = readJSONString(bytes, &cursor) else { return keys }
            skipWhitespace(bytes, &cursor)
            guard cursor < bytes.count, bytes[cursor] == 0x3A else { return keys }
            cursor += 1
            keys.append(key)
            guard skipJSONValue(bytes, &cursor) else { return keys }
            skipWhitespace(bytes, &cursor)
            if cursor < bytes.count, bytes[cursor] == 0x2C { cursor += 1 }
        }
        return keys
    }

    private static func skipWhitespace(_ bytes: [UInt8], _ cursor: inout Int) {
        while cursor < bytes.count {
            let byte = bytes[cursor]
            if byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D {
                cursor += 1
            } else {
                break
            }
        }
    }

    private static func readJSONString(_ bytes: [UInt8], _ cursor: inout Int) -> String? {
        guard cursor < bytes.count, bytes[cursor] == 0x22 else { return nil }
        let start = cursor
        cursor += 1
        while cursor < bytes.count {
            let byte = bytes[cursor]
            if byte == 0x5C {
                cursor += 2
            } else if byte == 0x22 {
                cursor += 1
                return try? JSONDecoder().decode(String.self, from: Data(bytes[start ..< cursor]))
            } else {
                cursor += 1
            }
        }
        return nil
    }

    private static func skipJSONValue(_ bytes: [UInt8], _ cursor: inout Int) -> Bool {
        skipWhitespace(bytes, &cursor)
        guard cursor < bytes.count else { return false }
        let first = bytes[cursor]
        if first == 0x22 { return readJSONString(bytes, &cursor) != nil }
        if first == 0x7B || first == 0x5B { return skipJSONContainer(bytes, &cursor) }
        while cursor < bytes.count {
            let byte = bytes[cursor]
            if byte == 0x2C || byte == 0x7D || byte == 0x5D
                || byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D {
                return true
            }
            cursor += 1
        }
        return true
    }

    private static func skipJSONContainer(_ bytes: [UInt8], _ cursor: inout Int) -> Bool {
        var depth = 0
        while cursor < bytes.count {
            let byte = bytes[cursor]
            if byte == 0x22 {
                guard readJSONString(bytes, &cursor) != nil else { return false }
                continue
            }
            if byte == 0x7B || byte == 0x5B {
                depth += 1
            } else if byte == 0x7D || byte == 0x5D {
                depth -= 1
                if depth == 0 {
                    cursor += 1
                    return true
                }
            }
            cursor += 1
        }
        return false
    }
}

extension XMLToolGrammar {
    private static func renderGrammar(for tool: ParsedTool) -> String {
        var lines: [String] = []
        var helpers = HelperNeeds()
        lines.append(#"root ::= "<tool_call>\n<function=" tool_0 "</function>\n</tool_call>""#)
        appendToolRules(tool, into: &lines, helpers: &helpers)
        appendHelperRules(helpers, into: &lines)
        return lines.joined(separator: "\n")
    }

    private static func appendToolRules(
        _ tool: ParsedTool,
        into lines: inout [String],
        helpers: inout HelperNeeds
    ) {
        var parts = ["\"\(escapeLiteral(tool.name))>\\n\""]
        var paramLines: [String] = []
        for (paramIndex, param) in tool.parameters.enumerated() {
            let ruleName = "tool_0_p\(paramIndex)"
            parts.append(param.required ? ruleName : "\(ruleName)?")
            paramLines.append(parameterRuleLine(ruleName: ruleName, parameter: param, helpers: &helpers))
        }
        if tool.allowsAdditionalParameters {
            parts.append("xml_any_param*")
            helpers.anyParam = true
            helpers.paramValue = true
        }
        lines.append("tool_0 ::= " + parts.joined(separator: " "))
        lines.append(contentsOf: paramLines)
    }

    private static func parameterRuleLine(
        ruleName: String,
        parameter: ParameterRule,
        helpers: inout HelperNeeds
    ) -> String {
        let header = "\"<parameter=\(escapeLiteral(parameter.name))>\\n\""
        switch parameter.valueKind {
        case .text:
            helpers.paramValue = true
            return "\(ruleName) ::= \(header) xml_param_value \"\\n\""
        case .integer:
            helpers.integer = true
            return "\(ruleName) ::= \(header) xml_integer \"\\n\"? \"</parameter>\\n\""
        case .number:
            helpers.number = true
            return "\(ruleName) ::= \(header) xml_number \"\\n\"? \"</parameter>\\n\""
        case .boolean:
            helpers.boolean = true
            return "\(ruleName) ::= \(header) xml_boolean \"\\n\"? \"</parameter>\\n\""
        case .enumeration(let values):
            let choices = values.map { "\"\(escapeLiteral($0))\"" }
            let body = choices.count == 1 ? choices[0] : "(" + choices.joined(separator: " | ") + ")"
            return "\(ruleName) ::= \(header) \(body) \"\\n\"? \"</parameter>\\n\""
        }
    }

    private static func appendHelperRules(_ helpers: HelperNeeds, into lines: inout [String]) {
        if helpers.integer {
            lines.append(#"xml_integer ::= "-"? ("0" | [1-9] [0-9]*)"#)
        }
        if helpers.number {
            lines.append(#"xml_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? (("e" | "E") ("+" | "-")? [0-9]+)?"#)
        }
        if helpers.boolean {
            lines.append(#"xml_boolean ::= "true" | "false""#)
        }
        if helpers.anyParam {
            lines.append(#"xml_any_param ::= "<parameter=" xml_param_name ">\n" xml_param_value "\n""#)
            lines.append(#"xml_param_name ::= [A-Za-z0-9_.-]+"#)
        }
        if helpers.paramValue {
            lines.append(#"xml_param_value ::= TagDispatch(stop_eos=false, stop_str=("</parameter>"), loop_after_dispatch=false)"#)
        }
    }
}
