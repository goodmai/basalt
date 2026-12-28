import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package actor ConversionCoordinator {
    private var activeJobId: UUID?

    package init() {}

    func tryBegin() -> UUID? {
        guard activeJobId == nil else { return nil }
        let id = UUID()
        activeJobId = id
        return id
    }

    func finish(_ id: UUID) {
        if activeJobId == id {
            activeJobId = nil
        }
    }
}

struct ModelsConvertController: Sendable {
    static let bodyLimit = 256 * 1024

    let operations: ModelHubOperations

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/models/convert/plan", use: planConversion)
        group.post("/models/convert", use: convertModel)
    }

    static let validRecipes = Set(QuantizationRecipe.allCases.map(\.rawValue))

    private static func isSupportedRecipe(_ raw: String?) -> Bool {
        guard let raw, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return true }
        return validRecipes.contains(raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }

    private static func parsedRecipe(_ raw: String?) -> QuantizationRecipe {
        let name = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "rtn"
        return QuantizationRecipe(rawValue: name) ?? .rtn
    }

    private static func validateQATRequest(_ req: ModelConversionRequest) -> String? {
        if req.qatRefine && !req.target.supportsQAT {
            return "qat_refine is not supported for target '\(req.target.specString)'."
        }
        if let steps = req.qatSteps, !(1 ... 1000).contains(steps) {
            return "qat_steps must be in 1...1000."
        }
        return nil
    }

    @Sendable
    func planConversion(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let converter = operations.converter else {
            return ProviderErrorResponse.response(
                status: .serviceUnavailable, message: "Model conversion service is not configured.", shape: .openAI)
        }
        guard let rawSource = request.uri.queryParameters.get("source"), !rawSource.isEmpty else {
            return ProviderErrorResponse.response(
                status: .badRequest, message: "Query parameter 'source' is required.", shape: .openAI)
        }
        let rawRecipe = request.uri.queryParameters.get("recipe").map { String($0) }
        if !Self.isSupportedRecipe(rawRecipe) {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Unsupported recipe '\(rawRecipe ?? "")'. Expected rtn, sinq, a-sinq, moe-rw, loftq, qpissa, ir-qlora, autoround, omniquant, or spinquant.",
                shape: .openAI)
        }
        let rawTarget = request.uri.queryParameters.get("target").map { String($0) } ?? "macaq:affine:4:64"
        let target: QuantizationTarget
        do {
            target = try QuantizationTarget.parse(rawTarget)
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: error.localizedDescription, shape: .openAI)
        }
        let recipe = Self.parsedRecipe(rawRecipe)
        guard recipe.supports(target: target) else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Recipe '\(recipe.rawValue)' is not supported for target '\(target.specString)'.",
                shape: .openAI)
        }
        let options: PlanQueryOptions
        switch Self.parsePlanQueryOptions(request: request, target: target) {
        case .success(let parsed): options = parsed
        case .failure(let err): return err.response
        }
        guard let sourceId = ModelsController.restModel(from: String(rawSource)).repoId else {
            return ProviderErrorResponse.response(
                status: .badRequest, message: ModelsController.repoIdRequired, shape: .openAI)
        }
        do {
            var plan = try await converter.plan(
                source: sourceId, target: target, budgetGB: options.budgetGB, pvTune: options.pvTune,
                qatRefine: options.qatRefine, cacheRoot: operations.cacheRoot)
            plan.containerFormat = options.containerFormat
            if options.textOnly {
                guard plan.supportsTextOnly != false else {
                    return Self.badRequest("text_only requires a Muse Glimmer checkpoint and a supported target.")
                }
                plan.warnings.append("Muse Glimmer text-only export strips vision weights and flattens text_config.")
            }
            let data = try JSONEncoder().encode(plan)
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: data)))
        } catch let err as BasaltError {
            let status: HTTPResponse.Status = if case .modelNotFound = err { .notFound } else { .unprocessableContent }
            return ProviderErrorResponse.response(status: status, message: ModelsController.publicMessage(for: err), shape: .openAI)
        } catch {
            return ProviderErrorResponse.response(status: .unprocessableContent, message: ModelsController.publicMessage(for: error), shape: .openAI)
        }
    }

    @Sendable
    func convertModel(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let converter = operations.converter else {
            return ProviderErrorResponse.response(
                status: .serviceUnavailable, message: "Model conversion service is not configured.", shape: .openAI)
        }
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        let data = Data(buffer.readableBytesView)
        let req: ModelConversionRequest
        do {
            req = try JSONDecoder().decode(ModelConversionRequest.self, from: data)
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest, message: "Invalid conversion request JSON: \(error.localizedDescription)", shape: .openAI)
        }
        let normalized: ModelConversionRequest
        switch Self.validateAndNormalize(req) {
        case .success(let valid): normalized = valid
        case .failure(let errorResponse): return errorResponse.response
        }
        guard let jobId = await operations.conversionCoordinator.tryBegin() else {
            return ProviderErrorResponse.response(
                status: .conflict, message: "Another model conversion is currently running.", shape: .openAI)
        }
        if !normalized.stream {
            return await runJSON(normalized, jobId: jobId, converter: converter)
        }
        return runStream(normalized, jobId: jobId, converter: converter)
    }

    private static func parseContainerFormat(_ raw: String?) -> Result<ModelContainerFormat, RejectionError> {
        guard let raw, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return .success(.safetensors)
        }
        let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let parsed = ModelContainerFormat(rawValue: cleaned) else {
            return .failure(RejectionError(response: badRequest("Unsupported container_format '\(raw)'. Expected safetensors, bslt, or strata.")))
        }
        return .success(parsed)
    }

    fileprivate struct RejectionError: Error {
        let response: Response
    }

    private static func validateAndNormalize(_ req: ModelConversionRequest) -> Result<ModelConversionRequest, RejectionError> {
        if let budget = req.budgetGB, ModelConversionRequest.budgetBytes(budget) == nil {
            return .failure(RejectionError(response: badRequest("budget_gb must fit a positive Int64 byte count.")))
        }
        if req.textOnly && !req.target.supportsGlimmerTextOnly {
            return .failure(RejectionError(response: badRequest("Unsupported target for text_only.")))
        }
        guard ModelsController.isRepoId(req.outputId) else {
            return .failure(RejectionError(response: badRequest("output_id must be a valid repo id (org/name), e.g. local/model-4bit.")))
        }
        guard isSupportedRecipe(req.recipe) else {
            return .failure(RejectionError(response: badRequest("Unsupported recipe '\(req.recipe ?? "")'. Expected rtn, sinq, a-sinq, moe-rw, loftq, qpissa, ir-qlora, autoround, omniquant, or spinquant.")))
        }
        let recipe = parsedRecipe(req.recipe)
        guard recipe.supports(target: req.target) else {
            return .failure(RejectionError(response: badRequest("Recipe '\(recipe.rawValue)' is not supported for target '\(req.target.specString)'.")))
        }
        if let msg = validateHiFloat4Request(req) ?? validateQATRequest(req) ?? validateQuantAlignedFields(req) ?? validateSurgeryRequest(req) ?? validateLAMQRequest(req) ?? validateMACaQV2Request(req) {
            return .failure(RejectionError(response: badRequest(msg)))
        }
        guard let sourceId = ModelsController.restModel(from: req.source).repoId else {
            return .failure(RejectionError(response: badRequest(ModelsController.repoIdRequired)))
        }
        var normalized = req
        normalized.source = sourceId
        if let rawTeacher = req.pvTeacher, !rawTeacher.isEmpty {
            guard let teacherId = ModelsController.restModel(from: rawTeacher).repoId else {
                return .failure(RejectionError(response: badRequest(ModelsController.repoIdRequired)))
            }
            normalized.pvTeacher = teacherId
        }
        if let rawAdapter = req.adapter, !rawAdapter.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let trimmed = rawAdapter.trimmingCharacters(in: .whitespacesAndNewlines)
            let stripped = trimmed.hasPrefix(ServedAdapterSource.repositoryPrefix)
                ? String(trimmed.dropFirst(ServedAdapterSource.repositoryPrefix.count))
                : trimmed
            guard let adapterId = ModelsController.restModel(from: stripped).repoId else {
                return .failure(RejectionError(response: badRequest("Local adapter paths are not permitted over REST; pass a Hugging Face repo id (org/repo) or use `basalt models convert --adapter`.")))
            }
            normalized.adapter = ServedAdapterSource.repositoryPrefix + adapterId
        } else if normalized.moeFuseMean {
            return .failure(RejectionError(response: badRequest("moe_fuse_mean requires an adapter repository id.")))
        }
        return .success(normalized)
    }
}

extension ModelsConvertController {
    private static func badRequest(_ message: String) -> Response {
        ProviderErrorResponse.response(status: .badRequest, message: message, shape: .openAI)
    }

    private static func validateHiFloat4Request(_ req: ModelConversionRequest) -> String? {
        switch req.target {
        case .tfq, .fp8, .mxfp8, .mxfp6, .ggufKQuant:
            if req.containerFormat != .safetensors {
                return "Target '\(req.target.specString)' requires safetensors container format."
            }
            if req.macaqRefine {
                return "MACaQ refinement is not supported for target '\(req.target.specString)'."
            }
            return nil
        default: break
        }
        guard req.target == .hiFloat4 else { return nil }
        if req.containerFormat != .safetensors {
            return "Target 'hifloat4' requires safetensors container format."
        }
        if req.macaqRefine {
            return "MACaQ refinement is not supported for target 'hifloat4'."
        }
        if req.calibrationText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false {
            return "Fisher calibration is not yet wired for 'hifloat4'; omit calibration_text for hifloat4:rtn."
        }
        return nil
    }

    private static func validateSurgeryRequest(_ req: ModelConversionRequest) -> String? {
        do {
            try req.validateSurgery()
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    private static func validateLAMQRequest(_ req: ModelConversionRequest) -> String? {
        do {
            try req.validateLAMQ()
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    private static func validateLAMQPlanQuery(request: Request, target: QuantizationTarget) -> Response? {
        let params = request.uri.queryParameters
        let plan: LAMQQuantPlan
        if let rawPlan = params.get("quant_plan").map({ String($0) }), !rawPlan.isEmpty {
            do {
                plan = try LAMQQuantPlan.parse(rawPlan)
            } catch {
                return badRequest(error.localizedDescription)
            }
            if !target.isLAMQ {
                return badRequest("quant_plan requires a lamq:* target.")
            }
        } else {
            plan = .uniform
        }
        let embedBuckets = params.get("embed_buckets").map { $0 == "true" || $0 == "1" } ?? false
        var hotFraction: Double?
        if let rawHot = params.get("flash_split_hot_fraction").map({ String($0) }) ?? params.get("flash_split").map({ String($0) }),
           !rawHot.isEmpty {
            guard let parsed = Double(rawHot) else {
                return badRequest("flash_split_hot_fraction must be a valid number in (0, 1].")
            }
            hotFraction = parsed
        }
        do {
            try LAMQConversionOptions(quantPlan: plan, embedBuckets: embedBuckets, flashSplitHotFraction: hotFraction).validate(target: target)
            return nil
        } catch {
            return badRequest(error.localizedDescription)
        }
    }

    private static func validateQuantAlignedFields(_ req: ModelConversionRequest) -> String? {
        if let initOut = req.adapterInitOutput?.trimmingCharacters(in: .whitespacesAndNewlines), !initOut.isEmpty {
            return "Local adapter_init_output paths are not permitted over REST; omit it to write inside the model directory or use `basalt models convert`."
        }
        if let rank = req.loftqRank, !AdapterMethod.allowedRanks.contains(rank) {
            return "loftq_rank must lie in \(AdapterMethod.allowedRanks)."
        }
        if let iters = req.loftqIterations, !(1 ... 20).contains(iters) {
            return "loftq_iterations must lie in 1...20."
        }
        if req.adapterMergeMode == .zeroDequant,
           (req.adapter?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != false
            || !req.target.supportsZeroDequant
            || req.pvTune
            || req.macaqRefine
            || req.qatRefine
            || parsedRecipe(req.recipe) != .rtn) {
            return "adapter_merge_mode zero-dequant requires an adapter repository, rtn recipe, and unrefined quantized affine target."
        }
        return nil
    }

    private func runJSON(
        _ req: ModelConversionRequest,
        jobId: UUID,
        converter: any ModelConversionService
    ) async -> Response {
        let coordinator = operations.conversionCoordinator
        let cacheRoot = operations.cacheRoot
        defer {
            await withTaskCancellationShield {
                await coordinator.finish(jobId)
            }
        }
        do {
            let result = try await converter.convert(req, cacheRoot: cacheRoot) { _ in }
            let encoded = try JSONEncoder().encode(result)
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: encoded)))
        } catch {
            let msg = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            return ProviderErrorResponse.response(status: .unprocessableContent, message: msg, shape: .openAI)
        }
    }

    private func runStream(
        _ req: ModelConversionRequest,
        jobId: UUID,
        converter: any ModelConversionService
    ) -> Response {
        let coordinator = operations.conversionCoordinator
        let cacheRoot = operations.cacheRoot
        return SSEStream.response { continuation in
            defer {
                await withTaskCancellationShield {
                    await coordinator.finish(jobId)
                }
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.withoutEscapingSlashes]
            do {
                let result = try await converter.convert(req, cacheRoot: cacheRoot) { progress in
                    if let payload = try? encoder.encode(progress) {
                        SSEStream.yieldEvent("progress", data: String(decoding: payload, as: UTF8.self), to: continuation)
                    }
                }
                guard !Task.isCancelled else { return }
                if let doneData = try? encoder.encode(result) {
                    SSEStream.yieldEvent("done", data: String(decoding: doneData, as: UTF8.self), to: continuation)
                }
            } catch {
                guard !SSEStream.isCancellation(error) else { return }
                let msg = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                let errObj: [String: Any] = ["message": msg, "error": ["message": msg]]
                let errData = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data()
                SSEStream.yieldEvent("error", data: String(decoding: errData, as: UTF8.self), to: continuation)
            }
        }
    }
}

extension ModelsConvertController {
    fileprivate struct PlanQueryOptions {
        let budgetGB: Double?
        let pvTune: Bool
        let qatRefine: Bool
        let textOnly: Bool
        let containerFormat: ModelContainerFormat
    }

    fileprivate static func parsePlanQueryOptions(
        request: Request,
        target: QuantizationTarget
    ) -> Result<PlanQueryOptions, RejectionError> {
        let params = request.uri.queryParameters
        var seen = Set<Substring>()
        for (key, _) in params where !seen.insert(key).inserted {
            return .failure(RejectionError(response: badRequest("Duplicate conversion query parameter '\(key)'.")))
        }
        let budgetGB: Double?
        if let raw = params.get("budget_gb") {
            guard let value = Double(raw), ModelConversionRequest.budgetBytes(value) != nil else {
                return .failure(RejectionError(response: badRequest("budget_gb must fit a positive Int64 byte count.")))
            }
            budgetGB = value
        } else {
            budgetGB = nil
        }
        if let lamqErr = validateLAMQPlanQuery(request: request, target: target) {
            return .failure(RejectionError(response: lamqErr))
        }
        do {
            let textOnly = try parseOptionalBoolQuery(params.get("text_only"), name: "text_only").get()
            guard !textOnly || target.supportsGlimmerTextOnly else {
                return .failure(RejectionError(response: badRequest("Unsupported target for text_only.")))
            }
            return .success(PlanQueryOptions(
                budgetGB: budgetGB,
                pvTune: try parseOptionalBoolQuery(params.get("pv_tune"), name: "pv_tune").get(),
                qatRefine: try parseOptionalBoolQuery(params.get("qat_refine"), name: "qat_refine").get(),
                textOnly: textOnly,
                containerFormat: try parseContainerFormat(params.get("container_format")).get()))
        } catch {
            return .failure(error)
        }
    }

    private static func validateMACaQV2Request(_ req: ModelConversionRequest) -> String? {
        do {
            try req.validateMACaQV2()
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    private static func parseOptionalBoolQuery(_ raw: String?, name: String) -> Result<Bool, RejectionError> {
        guard let raw, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return .success(false)
        }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "true", "1": return .success(true)
        case "false", "0": return .success(false)
        default:
            return .failure(RejectionError(response: badRequest("Invalid boolean '\(raw)' for query parameter '\(name)'.")))
        }
    }
}
