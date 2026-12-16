import Foundation
import Hummingbird
import NIOCore
import yyjson
import BasaltCore

struct RequestToolStopControls: Sendable, Equatable {
    var maxToolCalls: Int?
    var stopStrings: [String]?
    var toolChoiceRequired = false
}

extension ChatPipeline {
    func toolStopControls(in buffer: ByteBuffer) throws -> RequestToolStopControls {
        do {
            return try Self.parseToolStopControls(bytes: buffer.readableBytesSpan)
        } catch {
            throw rejection(.badRequest, error.localizedDescription)
        }
    }

    func toolStopControls(in object: [String: Any]?) throws -> RequestToolStopControls {
        do {
            return try Self.parseToolStopControls(object: object)
        } catch {
            throw rejection(.badRequest, error.localizedDescription)
        }
    }

    static func mergingRequired(
        _ choice: ToolChoice?,
        required: Bool,
        hasTools: Bool
    ) -> ToolChoice? {
        guard required, hasTools else { return choice }
        if let choice {
            guard !choice.callsDisabled, choice.forcedTool == nil else { return choice }
            return ToolChoice(forcedTool: nil, parallel: choice.parallel, callsDisabled: false, required: true)
        }
        return ToolChoice(required: true)
    }
}

extension ChatPipeline {
    private struct ControlError: Error, LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    private static func parseToolStopControls(bytes: RawSpan) throws -> RequestToolStopControls {
        return try bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, raw.count > 0 else { return RequestToolStopControls() }
            var err = yyjson_read_err()
            let ptr = UnsafeMutableRawPointer(mutating: base).assumingMemoryBound(to: CChar.self)
            guard let doc = yyjson_read_opts(ptr, raw.count, YYJSON_READ_ALLOW_BOM, nil, &err) else {
                return RequestToolStopControls()
            }
            defer { yyjson_doc_free(doc) }
            guard let root = yyjson_doc_get_root(doc), yyjson_is_obj(root) else {
                return RequestToolStopControls()
            }
            return try parseYYJSONControls(root)
        }
    }

    private static func parseYYJSONControls(_ root: UnsafeMutablePointer<yyjson_val>) throws -> RequestToolStopControls {
        var controls = RequestToolStopControls()
        if let maxVal = yyjsonField(root, "max_tool_calls"), !yyjson_is_null(maxVal) {
            guard yyjson_is_int(maxVal) else {
                throw ControlError(message: "max_tool_calls must be an integer")
            }
            let rawInt: Int
            if yyjson_is_sint(maxVal) {
                rawInt = Int(yyjson_get_sint(maxVal))
            } else {
                let rawUInt = yyjson_get_uint(maxVal)
                guard let exact = Int(exactly: rawUInt) else {
                    throw ControlError(message: "max_tool_calls is out of range")
                }
                rawInt = exact
            }
            guard rawInt >= 0 else {
                throw ControlError(message: "max_tool_calls must be >= 0")
            }
            controls.maxToolCalls = rawInt
        }
        if let choiceVal = yyjsonField(root, "tool_choice"), !yyjson_is_null(choiceVal) {
            if yyjson_is_str(choiceVal), let ptr = yyjson_get_str(choiceVal) {
                let text = String(decoding: UnsafeRawBufferPointer(start: ptr, count: yyjson_get_len(choiceVal)), as: UTF8.self)
                controls.toolChoiceRequired = (text == "required" || text == "any")
            } else if yyjson_is_obj(choiceVal), let typeVal = yyjsonField(choiceVal, "type"),
                      yyjson_is_str(typeVal), let ptr = yyjson_get_str(typeVal) {
                let text = String(decoding: UnsafeRawBufferPointer(start: ptr, count: yyjson_get_len(typeVal)), as: UTF8.self)
                controls.toolChoiceRequired = (text == "required" || text == "any")
            }
        }
        controls.stopStrings = parseYYJSONStops(root)
        return controls
    }

    private static func parseYYJSONStops(_ root: UnsafeMutablePointer<yyjson_val>) -> [String]? {
        guard let val = yyjsonField(root, "stop") ?? yyjsonField(root, "stop_sequences"),
              !yyjson_is_null(val) else { return nil }
        if yyjson_is_str(val), let ptr = yyjson_get_str(val) {
            let s = String(decoding: UnsafeRawBufferPointer(start: ptr, count: yyjson_get_len(val)), as: UTF8.self)
            return s.isEmpty ? nil : [s]
        }
        guard yyjson_is_arr(val) else { return nil }
        var stops: [String] = []
        var iter = yyjson_arr_iter_with(val)
        while let elem = yyjson_arr_iter_next(&iter) {
            if yyjson_is_str(elem), let ptr = yyjson_get_str(elem) {
                let s = String(decoding: UnsafeRawBufferPointer(start: ptr, count: yyjson_get_len(elem)), as: UTF8.self)
                if !s.isEmpty { stops.append(s) }
            }
        }
        return stops.isEmpty ? nil : stops
    }

    private static func yyjsonField(
        _ obj: UnsafeMutablePointer<yyjson_val>,
        _ key: StaticString
    ) -> UnsafeMutablePointer<yyjson_val>? {
        let ptr = UnsafeRawPointer(key.utf8Start).assumingMemoryBound(to: CChar.self)
        return yyjson_obj_getn(obj, ptr, key.utf8CodeUnitCount)
    }

    private static func parseToolStopControls(object: [String: Any]?) throws -> RequestToolStopControls {
        guard let object else { return RequestToolStopControls() }
        var controls = RequestToolStopControls()
        if let rawMax = object["max_tool_calls"], !(rawMax is NSNull) {
            guard let maxInt = rawMax as? Int, !(rawMax is Bool), maxInt >= 0 else {
                throw ControlError(message: "max_tool_calls must be a non-negative integer")
            }
            controls.maxToolCalls = maxInt
        }
        if let str = object["tool_choice"] as? String {
            controls.toolChoiceRequired = (str == "required" || str == "any")
        } else if let dict = object["tool_choice"] as? [String: Any],
                  let type = dict["type"] as? String {
            controls.toolChoiceRequired = (type == "required" || type == "any")
        }
        if let single = (object["stop"] ?? object["stop_sequences"]) as? String, !single.isEmpty {
            controls.stopStrings = [single]
        } else if let many = (object["stop"] ?? object["stop_sequences"]) as? [String] {
            let filtered = many.filter { !$0.isEmpty }
            controls.stopStrings = filtered.isEmpty ? nil : filtered
        }
        return controls
    }
}
