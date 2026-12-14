import CoreGraphics
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package protocol BasaltUntracedModuleMarker: UntracedModule {}

package enum BasaltEvaluationSeam {
    @discardableResult
    nonisolated(nonsending) package static func performEvaluating<V, R>(
        on container: ModelContainer,
        nonSendable values: consuming V,
        _ action: @Sendable (ModelContext, V) throws -> R
    ) async rethrows -> sending R {
        try await container.performEvaluating(nonSendable: values, action)
    }

    @discardableResult
    nonisolated(nonsending) package static func performEvaluating<R>(
        on container: ModelContainer,
        _ action: @Sendable (ModelContext) throws -> R
    ) async rethrows -> sending R {
        try await container.performEvaluating(nonSendable: ()) { context, _ in
            try action(context)
        }
    }

    @discardableResult
    nonisolated(nonsending) package static func performSending<V, R>(
        on container: ModelContainer,
        nonSendable values: consuming V,
        _ action: @Sendable (ModelContext, V) async throws -> R
    ) async rethrows -> sending R {
        try await container.performSending(nonSendable: values, action)
    }

    @discardableResult
    package static func evaluating<R>(
        _ model: any LanguageModel,
        _ body: () throws -> R
    ) rethrows -> R {
        try model.evaluating(body)
    }

    package static func isSelfSerializing(_ iterator: any TokenIteratorProtocol) -> Bool {
        iterator is any SelfSerializingTokenIterator
    }

    package static func evaluatedModel(of iterator: any TokenIteratorProtocol) -> (any LanguageModel)? {
        iterator.evaluatedModel
    }
}

package enum BasaltCompiledTraceSeam {
    package static func isUntraced(_ module: AnyObject) -> Bool {
        module is UntracedModule || module is BasaltUntracedModuleMarker
    }

    package static func containsUntracedModule(in module: Module) -> Bool {
        module.namedModules().contains { isUntraced($0.1) }
    }

    package static func containsUntracedModule(in modules: [Module]) -> Bool {
        modules.contains { containsUntracedModule(in: $0) }
    }

    package static func invalidateCompiledTraces(in module: Module) {
        module.invalidateCompiledTraces()
    }
}

package enum BasaltPrefillCompatibility {
    package static func makeParameters(
        stepSize: Int? = nil,
        chunking: PrefillParameters.Chunking = .balanced,
        lastRowLogitsOnly: Bool = false,
        progress: (@Sendable (_ processed: Int, _ total: Int) -> Void)? = nil
    ) -> PrefillParameters {
        var parameters = PrefillParameters(stepSize: stepSize, chunking: chunking, progress: progress)
        parameters.lastRowLogitsOnly = lastRowLogitsOnly
        return parameters
    }

    package static func withLastRowLogitsOnly(_ parameters: PrefillParameters, enabled: Bool = true) -> PrefillParameters {
        var updated = parameters
        updated.lastRowLogitsOnly = enabled
        return updated
    }

    package static func isLastRowLogitsOnly(_ parameters: PrefillParameters) -> Bool {
        parameters.lastRowLogitsOnly
    }

    package static func withLastRowPrefill(_ parameters: GenerateParameters, enabled: Bool = true) -> GenerateParameters {
        var updated = parameters
        updated.prefill.lastRowLogitsOnly = enabled
        return updated
    }

    package static func processing(
        resize: CGSize? = nil,
        minPixels: Int? = nil,
        maxPixels: Int? = nil,
        maxSoftTokens: Int? = nil
    ) -> UserInput.Processing {
        UserInput.Processing(
            resize: resize,
            minPixels: minPixels,
            maxPixels: maxPixels,
            maxSoftTokens: maxSoftTokens
        )
    }

    package static func withMaxSoftTokens(
        _ processing: UserInput.Processing,
        _ maxSoftTokens: Int?
    ) -> UserInput.Processing {
        var updated = processing
        updated.maxSoftTokens = maxSoftTokens
        return updated
    }

    package static func maxSoftTokens(in processing: UserInput.Processing) -> Int? {
        processing.maxSoftTokens
    }

    package static func rerankOptions(
        maxBatchSize: Int = 16,
        maxBatchTokens: Int = 8_192,
        prefillStepSize: Int = 512,
        truncation: RerankTruncationPolicy = .truncate,
        beforeMicroBatch: (@Sendable () async -> Bool)? = nil
    ) -> RerankExecutionOptions {
        RerankExecutionOptions(
            maxBatchSize: maxBatchSize,
            maxBatchTokens: maxBatchTokens,
            prefillStepSize: prefillStepSize,
            truncation: truncation,
            beforeMicroBatch: beforeMicroBatch
        )
    }

    package static func withBeforeMicroBatch(
        _ options: RerankExecutionOptions,
        _ beforeMicroBatch: (@Sendable () async -> Bool)?
    ) -> RerankExecutionOptions {
        var updated = options
        updated.beforeMicroBatch = beforeMicroBatch
        return updated
    }
}
