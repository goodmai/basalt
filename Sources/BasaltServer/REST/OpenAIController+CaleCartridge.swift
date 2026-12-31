import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore

extension OpenAIController {
    func buildChatInput(
        parsed: ChatRequestFastReader.Parsed,
        buffer: ByteBuffer,
        stream: Bool,
        pipeline: ChatPipeline
    ) throws -> (input: ChatPipeline.Input, anti: ChatPipeline.AntiRepetition) {
        let dto = parsed.dto
        var tools = try pipeline.tools(parsed.tools)
        let controls = try pipeline.toolStopControls(in: buffer)
        tools.choice = ChatPipeline.mergingRequired(
            tools.choice, required: controls.toolChoiceRequired, hasTools: tools.tools != nil
        )
        let format = try pipeline.responseFormat(parsed.responseFormat)
        let anti = try pipeline.antiRepetition(parsed.antiRepetition, bodyBytes: buffer.readableBytes)
        let chat = try pipeline.parsed { () throws(BasaltError) in try Self.chatMessages(dto.messages) }
        let detailBudget = try pipeline.parsed { () throws(BasaltError) in
            try Self.imageDetailBudget(dto.messages, overridden: dto.imageTokenBudget != nil)
        }
        let controlTokenPolicy = try pipeline.parsed { () throws(BasaltError) in
            try ControlTokenPolicy.parseREST(user: dto.controlTokensPolicy, system: dto.systemControlTokensPolicy)
        }
        let (sampling, loopRequest) = try pipeline.samplingAndLoop(from: dto, anti: anti, in: buffer)
        let marlinMemory = try pipeline.parseMarlinMemory(in: buffer)
        let input = ChatPipeline.Input(
            chat: chat, maxTokens: dto.maxTokens, sampling: sampling,
            reasoningEffort: dto.reasoningEffort, tools: tools, thinkingBudget: dto.thinkingBudget,
            responseFormat: format, model: dto.model, stream: stream,
            enableThinking: dto.thinkingSwitch, imageTokenBudget: dto.imageTokenBudget,
            imageDetailBudget: detailBudget, templateVerification: dto.chatTemplateKwargs?.verification,
            assistantPrefix: dto.assistantPrefix, controlTokenPolicy: controlTokenPolicy,
            latentReasoning: dto.latentReasoning, maxToolCalls: controls.maxToolCalls,
            stopStrings: controls.stopStrings, loopRequest: loopRequest, marlinMemory: marlinMemory
        )
        return (input, anti)
    }

    func resolveChatCartridge(
        _ requestedAlias: String?,
        request: Request,
        pipeline: ChatPipeline
    ) async throws -> String? {
        guard let alias = requestedAlias else {
            guard let control = caleCartridges else { return nil }
            return (try? await control.list())?.kvCacheFenceKey
        }
        try pipeline.parsed { () throws(BasaltError) in try CaleCartridgeCatalog.validateAlias(alias) }
        guard let control = caleCartridges else {
            throw pipeline.rejection(.serviceUnavailable, "CALE cartridge runtime is not configured on this server.")
        }
        let inventory: CaleCartridgeListRESTResponse
        do { inventory = try await control.list() }
        catch {
            throw pipeline.rejection(
                HTTPResponse.Status(code: error.httpStatus, reasonPhrase: ""),
                ModelsController.publicMessage(for: error)
            )
        }
        guard !inventory.isSwapping else {
            throw pipeline.rejection(.serviceUnavailable, "A CALE cartridge swap is in progress.")
        }
        if inventory.activeAlias == alias {
            return inventory.kvCacheFenceKey
        }
        if request.headers[APIKeyAuthenticator<BasicRequestContext>.budgetKeyHeader] != nil {
            throw pipeline.rejection(.forbidden, "Forbidden: virtual keys cannot switch the active CALE cartridge.")
        }
        do {
            let receipt = try await control.swap(CaleCartridgeSwapRESTRequest(alias: alias))
            return receipt.kvCacheFenceKey
        } catch {
            throw pipeline.rejection(
                HTTPResponse.Status(code: error.httpStatus, reasonPhrase: ""),
                ModelsController.publicMessage(for: error)
            )
        }
    }

    func applyCartridgeFence(_ fence: String?, to prepared: ChatPipeline.Prepared) -> ChatPipeline.Prepared {
        guard let fence else { return prepared }
        var request = prepared.request
        request.requiredCaleFence = CaleRequestFence(fence)
        request.cacheKey = request.cacheKey.map { "\($0)|cale:\(fence)" } ?? "cale:\(fence)"
        return ChatPipeline.Prepared(request: request, requestedModel: prepared.requestedModel)
    }
}
