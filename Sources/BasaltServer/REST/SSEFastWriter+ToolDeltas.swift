import Foundation
import Hummingbird
import BasaltCore

extension SSEFastWriter {
    func toolCallDelta(_ delta: ToolCallStreamDelta) -> ByteBuffer {
        if delta.isInitial {
            let call = ToolCallOutput(
                id: delta.id ?? "",
                name: delta.name ?? "",
                arguments: delta.argumentsDelta
            )
            return toolCallDelta(index: delta.index, call: call)
        }
        var buffer = Self.allocator.buffer(capacity: prefixSizeEstimate + delta.argumentsDelta.utf8.count + 96)
        writeContinuationToolDelta(index: delta.index, argumentsDelta: delta.argumentsDelta, into: &buffer)
        return buffer
    }

    private var prefixSizeEstimate: Int {
        96 + id.utf8.count + model.utf8.count
    }

    private func writeContinuationToolDelta(
        index: Int,
        argumentsDelta: String,
        into buffer: inout ByteBuffer
    ) {
        buffer.writeStaticString("data: {\"id\":\"")
        Self.writeEscaped(id, into: &buffer)
        buffer.writeStaticString("\",\"object\":\"chat.completion.chunk\",\"created\":")
        Self.writeDecimal(created, into: &buffer)
        buffer.writeStaticString(",\"model\":\"")
        Self.writeEscaped(model, into: &buffer)
        buffer.writeStaticString("\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":")
        Self.writeDecimal(index, into: &buffer)
        buffer.writeStaticString(",\"function\":{\"arguments\":\"")
        Self.writeEscaped(argumentsDelta, into: &buffer)
        buffer.writeStaticString("\"}}]},\"finish_reason\":null}]}\n\n")
    }
}
