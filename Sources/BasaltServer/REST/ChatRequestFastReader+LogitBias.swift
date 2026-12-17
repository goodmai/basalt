import BasaltCore
import Foundation
import Hummingbird
import NIOCore

extension ChatPipeline {
    func parseLogitBias(in buffer: ByteBuffer) throws -> ValidatedLogitBias? {
        let data = Self.data(of: buffer, zeroCopy: zeroCopyBody)
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawBias = obj["logit_bias"] else {
            return nil
        }
        return try parsed { () throws(BasaltError) in
            try ValidatedLogitBias.parse(rawBias)
        }
    }

    func samplingAndLoop(
        from dto: OpenAIController.ChatCompletionRequest,
        anti: AntiRepetition,
        in buffer: ByteBuffer
    ) throws -> (sampling: Sampling, loopRequest: LoopedRequestConfig?) {
        var sampling = dto.sampling(anti)
        sampling.logitBias = try parseLogitBias(in: buffer)
        return (sampling, try parseLoopRequest(in: buffer))
    }

    func parseLoopRequest(in buffer: ByteBuffer) throws -> LoopedRequestConfig? {
        let data = Self.data(of: buffer, zeroCopy: zeroCopyBody)
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        let passes = obj["loop_passes"] as? Int
        let omega = (obj["loop_cd_omega"] as? NSNumber)?.floatValue
        let thinking = obj["loop_cd_thinking"] as? Bool
        guard passes != nil || omega != nil || thinking != nil else { return nil }
        if let p = passes {
            try require((1 ... 8).contains(p), "loop_passes must be in [1, 8]")
        }
        if let o = omega {
            try require(o.isFinite && (0 ... 2).contains(o), "loop_cd_omega must be finite in [0, 2]")
        }
        return LoopedRequestConfig(loopPasses: passes, loopCDOmega: omega, loopCDThinking: thinking)
    }
}
