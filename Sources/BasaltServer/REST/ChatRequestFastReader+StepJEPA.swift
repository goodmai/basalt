import BasaltCore
import yyjson

extension ChatRequestFastReader {
    static func decodeLatentReasoning(
        _ val: UnsafeMutablePointer<yyjson_val>?
    ) throws(DecodeError) -> LatentReasoningConfig? {
        guard let val else { return nil }
        guard yyjson_is_obj(val) else {
            throw DecodeError(message: "expected object for 'latent_reasoning'")
        }
        var cursor = ObjectCursor(val)
        return LatentReasoningConfig(
            enabled: try cursor.bool("enabled") ?? false,
            maxSteps: try cursor.int("max_steps") ?? 8,
            haltThreshold: (try cursor.double("halt_threshold")).map(Float.init) ?? 0.85,
            decodeSteps: try cursor.bool("decode_steps") ?? false)
    }
}
