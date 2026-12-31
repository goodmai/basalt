import BasaltCore
import CoreFoundation
import Foundation
import Hummingbird
import NIOCore

extension ChatPipeline {
    func parseMarlinMemory(in buffer: ByteBuffer) throws -> MarlinLoopedMemoryConfig? {
        let data = Self.data(of: buffer, zeroCopy: zeroCopyBody)
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        var config = try decodeMarlinObject(obj)
        config = try applyingFlatMarlinFields(obj, to: config)
        guard let candidate = config else { return nil }
        return try parsed { () throws(BasaltError) in
            try candidate.validated()
        }
    }

    private func decodeMarlinObject(_ obj: [String: Any]) throws -> MarlinLoopedMemoryConfig? {
        guard let rawObject = obj["marlin_memory"], !(rawObject is NSNull) else { return nil }
        guard let fields = rawObject as? [String: Any] else {
            throw rejection(.badRequest, "marlin_memory must be a JSON object")
        }
        for key in ["loops", "virtual_slots", "top_k", "bos_count", "bounded_thinking_budget"] {
            _ = try parseOptionalInt(fields, key: key)
        }
        guard let encoded = try? JSONSerialization.data(withJSONObject: fields),
              let decoded = try? JSONDecoder().decode(MarlinLoopedMemoryConfig.self, from: encoded)
        else {
            throw rejection(.badRequest, "marlin_memory must be a valid JSON object")
        }
        return decoded
    }

    private func applyingFlatMarlinFields(
        _ obj: [String: Any],
        to base: MarlinLoopedMemoryConfig?
    ) throws -> MarlinLoopedMemoryConfig? {
        let loops = try parseOptionalInt(obj, key: "marlin_loops")
        let slots = try parseOptionalInt(obj, key: "marlin_slots")
        let topK = try parseOptionalInt(obj, key: "marlin_topk")
        let tau = try parseOptionalFloat(obj, key: "marlin_tau")
        let budget = try parseOptionalInt(obj, key: "marlin_thinking_budget")
        let anyFlat = [loops != nil, slots != nil, topK != nil, tau != nil, budget != nil].contains(true)
        guard anyFlat else { return base }
        var merged = base ?? MarlinLoopedMemoryConfig()
        if let loops { merged.loops = loops }
        if let slots { merged.virtualSlots = slots }
        if let topK { merged.topK = topK }
        if let tau { merged.temperature = tau }
        if let budget { merged.boundedThinkingBudget = budget }
        return merged
    }

    private func parseOptionalInt(_ obj: [String: Any], key: String) throws -> Int? {
        guard let raw = obj[key], !(raw is NSNull) else { return nil }
        if let num = raw as? NSNumber,
           CFGetTypeID(num) != CFBooleanGetTypeID(),
           let value = Int(exactly: num), num.decimalValue == Decimal(value)
        {
            return value
        }
        throw rejection(.badRequest, "\(key) must be an integer")
    }

    private func parseOptionalFloat(_ obj: [String: Any], key: String) throws -> Float? {
        guard let raw = obj[key], !(raw is NSNull) else { return nil }
        if let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() {
            return num.floatValue
        }
        throw rejection(.badRequest, "\(key) must be a number")
    }
}
