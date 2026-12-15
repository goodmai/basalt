import Foundation

public enum BoundedToolCallGrammar {
    public enum Mode: String, Codable, Sendable, Equatable {
        case auto
        case required
    }

    public enum Syntax: String, Codable, Sendable, Equatable {
        case xmlFunction
        case jsonObject
    }

    public static func build(
        toolNames: [String],
        maxCalls: Int,
        mode: Mode,
        syntax: Syntax = .xmlFunction
    ) -> String? {
        let defs = toolNames.filter { !$0.isEmpty }.map { ToolDefinition(name: $0) }
        return build(tools: defs, maxCalls: maxCalls, mode: mode, syntax: syntax)
    }

    public static func build(
        tools: [ToolDefinition],
        maxCalls: Int,
        mode: Mode,
        syntax: Syntax = .xmlFunction
    ) -> String? {
        let validTools = tools.filter { !$0.name.isEmpty }
        guard !validTools.isEmpty, maxCalls >= 0 else { return nil }
        if maxCalls == 0 {
            return mode == .auto ? zeroCallsGrammar(syntax: syntax) : nil
        }
        var lines: [String] = []
        switch (mode, syntax) {
        case (.required, .xmlFunction):
            lines.append("root ::= ws call_1 ws")
        case (.auto, .xmlFunction):
            lines.append("root ::= xml_prose | xml_prose call_1 ws")
            appendXMLProseRules(rootRule: "xml_prose", into: &lines)
        case (.required, .jsonObject):
            lines.append("root ::= ws call_1 ws")
        case (.auto, .jsonObject):
            lines.append("root ::= json_prose | json_prose call_1 ws")
            appendJSONProseRules(rootRule: "json_prose", into: &lines)
        }
        appendCountdownChain(maxCalls: maxCalls, into: &lines)
        let ruleNames = validTools.indices.map { "tool_\($0)" }
        lines.append("tool_any ::= " + ruleNames.joined(separator: " | "))
        switch syntax {
        case .xmlFunction:
            appendXMLTools(validTools, into: &lines)
        case .jsonObject:
            appendJSONTools(validTools, into: &lines)
        }
        lines.append(#"ws ::= [ \t\n\r]*"#)
        return lines.joined(separator: "\n")
    }

    public static func escapeLiteral(_ text: String) -> String {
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

extension BoundedToolCallGrammar {
    private static func zeroCallsGrammar(syntax: Syntax) -> String {
        var lines: [String] = []
        switch syntax {
        case .xmlFunction:
            appendXMLProseRules(rootRule: "root", into: &lines)
        case .jsonObject:
            appendJSONProseRules(rootRule: "root", into: &lines)
        }
        return lines.joined(separator: "\n")
    }

    private static func appendXMLProseRules(rootRule: String, into lines: inout [String]) {
        lines.append(#"\#(rootRule) ::= ([^<] | "<" xml_after_lt)*"#)
        lines.append(#"xml_after_lt ::= [^<t] | "<" xml_after_lt | "t" xml_after_t"#)
        lines.append(#"xml_after_t ::= [^<o] | "<" xml_after_lt | "o" xml_after_to"#)
        lines.append(#"xml_after_to ::= [^<o] | "<" xml_after_lt | "o" xml_after_too"#)
        lines.append(#"xml_after_too ::= [^<l] | "<" xml_after_lt | "l" xml_after_tool"#)
        lines.append(#"xml_after_tool ::= [^<_] | "<" xml_after_lt | "_" xml_after_tool_"#)
        lines.append(#"xml_after_tool_ ::= [^<c] | "<" xml_after_lt"#)
    }

    private static func appendJSONProseRules(rootRule: String, into lines: inout [String]) {
        lines.append(#"\#(rootRule) ::= ([^\x7B] | "\x7B" json_after_lb)*"#)
        lines.append(#"json_after_lb ::= [^\x7B\x22 \t\n\r] | "\x7B" json_after_lb"#)
    }

    private static func appendCountdownChain(maxCalls: Int, into lines: inout [String]) {
        for index in 1 ... maxCalls {
            if index < maxCalls {
                lines.append("call_\(index) ::= tool_any | tool_any ws call_\(index + 1)")
            } else {
                lines.append("call_\(index) ::= tool_any")
            }
        }
    }

    private static func appendXMLTools(_ tools: [ToolDefinition], into lines: inout [String]) {
        var needsAnyParam = false
        var needsParamValue = false
        for (index, tool) in tools.enumerated() {
            let escapedName = escapeLiteral(tool.name)
            let paramRule = xmlParameterBody(for: tool, index: index, lines: &lines, needsAny: &needsAnyParam, needsValue: &needsParamValue)
            lines.append(#"tool_\#(index) ::= "<tool_call>\n<function=\#(escapedName)>\n"\#(paramRule)"</function>\n</tool_call>""#)
        }
        if needsAnyParam {
            lines.append(#"xml_any_param ::= "<parameter=" xml_param_name ">\n" xml_param_value "\n</parameter>\n""#)
            lines.append(#"xml_param_name ::= [A-Za-z0-9_.-]+"#)
        }
        if needsParamValue {
            lines.append(#"xml_param_value ::= ([^<] | "<" xml_pv_lt)*"#)
            lines.append(#"xml_pv_lt ::= [^</] | "<" xml_pv_lt | "/" xml_pv_slash"#)
            lines.append(#"xml_pv_slash ::= [^<p] | "<" xml_pv_lt | "p" xml_pv_p"#)
            lines.append(#"xml_pv_p ::= [^<a] | "<" xml_pv_lt"#)
        }
    }

    private static func xmlParameterBody(
        for tool: ToolDefinition,
        index: Int,
        lines: inout [String],
        needsAny: inout Bool,
        needsValue: inout Bool
    ) -> String {
        guard let json = tool.parametersJSON,
              let obj = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any] else {
            needsAny = true
            needsValue = true
            return " xml_any_param* "
        }
        guard let props = obj["properties"] as? [String: Any] else {
            if (obj["additionalProperties"] as? Bool) == false {
                return " "
            }
            needsAny = true
            needsValue = true
            return " xml_any_param* "
        }
        let required = Set((obj["required"] as? [String]) ?? [])
        let names = Set(props.keys).union(required).sorted()
        let allowExtra = (obj["additionalProperties"] as? Bool) != false
        guard !names.isEmpty else {
            if allowExtra { needsAny = true; needsValue = true; return " xml_any_param* " }
            return " "
        }
        var refs: [String] = []
        for (pIndex, name) in names.enumerated() {
            let rule = "tool_\(index)_p\(pIndex)"
            needsValue = true
            let escapedParam = escapeLiteral(name)
            lines.append(#"\#(rule) ::= "<parameter=\#(escapedParam)>\n" xml_param_value "\n</parameter>\n""#)
            refs.append(required.contains(name) ? rule : "\(rule)?")
        }
        if allowExtra {
            needsAny = true
            needsValue = true
            refs.append("xml_any_param*")
        }
        return " " + refs.joined(separator: " ") + " "
    }

    private static func appendJSONTools(_ tools: [ToolDefinition], into lines: inout [String]) {
        for (index, tool) in tools.enumerated() {
            let doubleEscapedName = escapeLiteral(escapeLiteral(tool.name))
            lines.append(#"tool_\#(index) ::= "{" ws "\"name\"" ws ":" ws "\"\#(doubleEscapedName)\"" ws "," ws "\"arguments\"" ws ":" ws json_obj ws "}""#)
        }
        lines.append(#"json_obj ::= "{" ws (json_pair (ws "," ws json_pair)*)? ws "}""#)
        lines.append(#"json_pair ::= json_str ws ":" ws json_val"#)
        lines.append(#"json_arr ::= "[" ws (json_val (ws "," ws json_val)*)? ws "]""#)
        lines.append(#"json_val ::= json_str | json_num | json_obj | json_arr | "true" | "false" | "null""#)
        lines.append(#"json_escape ::= ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]"#)
        lines.append(#"json_str ::= "\x22" ([^\x22\\\x00-\x1F] | "\\" json_escape)* "\x22""#)
        lines.append(#"json_num ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?"#)
    }
}
