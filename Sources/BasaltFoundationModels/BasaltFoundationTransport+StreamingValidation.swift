import BasaltAppCore
import BasaltCore
import Foundation

public struct StreamingToolFieldObservation: Sendable, Equatable {
    public let toolCallID: String
    public let toolName: String
    public let fieldName: String
    public let value: StreamingToolFieldParser.FieldValue

    public init(
        toolCallID: String,
        toolName: String,
        fieldName: String,
        value: StreamingToolFieldParser.FieldValue
    ) {
        self.toolCallID = toolCallID
        self.toolName = toolName
        self.fieldName = fieldName
        self.value = value
    }
}

extension BasaltFoundationTransport {
    public func collect(
        _ request: BasaltFoundationRequest,
        onStreamingField: @Sendable (StreamingToolFieldObservation) async throws -> Void
    ) async throws -> BasaltFoundationResponse {
        var response = BasaltFoundationResponse()
        var parsers: [String: StreamingToolFieldParser] = [:]
        var names: [String: String] = [:]
        var fallbackIndex = 0
        for try await delta in stream(request) {
            apply(delta, into: &response)
            guard case .toolCall(let incoming) = delta else { continue }
            let key: String
            if !incoming.id.isEmpty {
                key = incoming.id
            } else if let last = response.toolCalls.last {
                key = last.id
            } else {
                key = "call_\(fallbackIndex)"
                fallbackIndex += 1
            }
            if !incoming.name.isEmpty { names[key] = incoming.name }
            let resolvedName = names[key] ?? response.toolCalls.first(where: { $0.id == key })?.name ?? ""
            var parser = parsers[key] ?? StreamingToolFieldParser()
            for event in parser.feed(incoming.arguments) {
                if case .completedField(let fieldName, let value) = event {
                    try await onStreamingField(StreamingToolFieldObservation(
                        toolCallID: key,
                        toolName: resolvedName,
                        fieldName: fieldName,
                        value: value
                    ))
                }
            }
            parsers[key] = parser
        }
        if response.toolCalls.isEmpty, !request.tools.isEmpty, request.toolChoice?.callsDisabled != true {
            let declared = Set(request.tools.map(\.name))
            let extracted = BasaltFoundationSchemaAdapter.parseEmbeddedToolCalls(
                from: response.text,
                declaredTools: declared
            )
            if !extracted.isEmpty {
                response.toolCalls = extracted
                response.text = ""
            }
        }
        return response
    }
}

extension BasaltFoundationModelProvider {
    public func executeToolLoop(
        messages: [ChatMessageInput],
        tools: [ToolDefinition],
        budget: ToolLoopBudget = .standard,
        onStreamingField: @escaping @Sendable (StreamingToolFieldObservation) async throws -> Void,
        handler: @Sendable (ToolCallOutput) async throws -> String
    ) async throws -> BasaltFoundationResponse {
        var history = messages
        var toolCallsExecuted = 0
        for _ in 0 ..< budget.maxRounds {
            try Task.checkCancellation()
            var turnRequest = BasaltFoundationRequest(messages: history, model: modelID)
            turnRequest.tools = tools
            let reply = try await transport.collect(turnRequest, onStreamingField: onStreamingField)
            guard !reply.toolCalls.isEmpty else { return reply }
            history.append(
                ChatMessageInput(role: .assistant, text: reply.text, toolCalls: reply.toolCalls)
            )
            for call in reply.toolCalls {
                let output: String
                if toolCallsExecuted < budget.maxToolCalls {
                    toolCallsExecuted += 1
                    output = try await handler(call)
                } else {
                    output = "tool call budget (\(budget.maxToolCalls)) reached; synthesize final answer"
                }
                history.append(
                    ChatMessageInput(
                        role: .tool,
                        text: output,
                        toolCallId: call.id,
                        toolName: call.name
                    )
                )
            }
            if toolCallsExecuted >= budget.maxToolCalls { break }
        }
        var finalRequest = BasaltFoundationRequest(messages: history, model: modelID)
        finalRequest.toolChoice = ToolChoice(callsDisabled: true)
        return try await transport.collect(finalRequest)
    }
}
