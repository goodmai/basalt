import Foundation
import Hummingbird
import BasaltCore

extension ModelsController {
    func previewPreset(_ name: String, memory: String) async -> Response {
        guard let preset = PipelinePreset(rawValue: name) else {
            return ProviderErrorResponse.response(status: .badRequest, message: "pipeline_preset must be one of \(PipelinePreset.names)", shape: .openAI)
        }
        guard let memory = PipelineMemory(rawValue: memory) else {
            return ProviderErrorResponse.response(status: .badRequest, message: "pipeline_memory must be resident, sequential or auto", shape: .openAI)
        }
        let plan = preset.plan(budgetBytes: await SystemProfiler().detectResources().gpuMemory, power: PowerSource.current(), memory: memory)
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        do {
            var buffer = ByteBuffer()
            try buffer.writeBytes(encoder.encode(plan))
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
        } catch {
            return ProviderErrorResponse.response(status: .internalServerError, message: "Failed to encode preset plan.", shape: .openAI)
        }
    }
}
