import Foundation

extension ComposeGraphMutator {
    static func mutateSwapModel(
        _ graph: ComposeGraphSpec,
        spec: ComposeSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        let modelNames = spec.models.keys.sorted()
        guard modelNames.count >= 2 else { return nil }
        let modelIndices = graph.steps.indices.filter { graph.steps[$0].type == .model && graph.steps[$0].model != nil }
        guard !modelIndices.isEmpty else { return nil }
        let idx = modelIndices[Int(rng.next() % UInt64(modelIndices.count))]
        let current = graph.steps[idx].model ?? ""
        let candidates = modelNames.filter { $0 != current }
        guard !candidates.isEmpty else { return nil }
        let replacement = candidates[Int(rng.next() % UInt64(candidates.count))]
        var next = graph
        next.steps[idx].model = replacement
        return GraphMutationProposal(
            graph: next,
            operatorKind: .swapModel,
            description: "swap_model(\(next.steps[idx].id): \(current) -> \(replacement))",
            signature: signature(of: next)
        )
    }

    static func mutateInsertStep(
        _ graph: ComposeGraphSpec,
        spec: ComposeSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        let targetIndices = graph.steps.indices.filter { graph.steps[$0].type == .model }
        guard !targetIndices.isEmpty else { return nil }
        let targetIdx = targetIndices[Int(rng.next() % UInt64(targetIndices.count))]
        let target = graph.steps[targetIdx]
        let existingIDs = Set(graph.steps.map(\.id))
        let hasMemory = graph.steps.contains { $0.type == .memory }
        let insertMemory = !hasMemory && (rng.next() % 3 == 0)
        var newStep: GraphStepSpec
        if insertMemory {
            newStep = GraphStepSpec(id: uniqueStepID(base: "cache", existing: existingIDs), type: .memory)
            newStep.store = GraphMemoryStore.semanticCache.rawValue
            newStep.operation = GraphMemoryOperation.lookup.rawValue
            newStep.inputs = ["query": .string("$input.text")]
            newStep.out = .text
        } else {
            let modelNames = spec.models.keys.sorted()
            guard let model = target.model ?? modelNames.first else { return nil }
            let altModel = modelNames.first { $0 != model } ?? model
            newStep = GraphStepSpec(id: uniqueStepID(base: "draft", existing: existingIDs), type: .model)
            newStep.model = altModel
            newStep.needs = target.needs
            newStep.inputs = target.inputs.isEmpty ? ["prompt": .string("$input.text")] : target.inputs
            newStep.out = .text
            newStep.maxTokens = target.maxTokens ?? 256
            newStep.temperature = 0.0
        }
        var next = graph
        next.steps.insert(newStep, at: targetIdx)
        var updatedTarget = next.steps[targetIdx + 1]
        if !updatedTarget.needs.contains(newStep.id) {
            updatedTarget.needs.append(newStep.id)
        }
        updatedTarget.inputs = prependedTemplate(stepID: newStep.id, in: updatedTarget.inputs)
        next.steps[targetIdx + 1] = updatedTarget
        return GraphMutationProposal(
            graph: next,
            operatorKind: .insertStep,
            description: "insert_step(\(newStep.id) before \(updatedTarget.id))",
            signature: signature(of: next)
        )
    }

    static func mutateRemoveStep(
        _ graph: ComposeGraphSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        guard graph.steps.count > 1 else { return nil }
        let fallbacks = Set(graph.steps.compactMap(\.onError.fallbackStep))
        let removable = graph.steps.indices.filter { idx in
            let step = graph.steps[idx]
            return step.id != graph.output && !fallbacks.contains(step.id)
        }
        guard !removable.isEmpty else { return nil }
        let removeIdx = removable[Int(rng.next() % UInt64(removable.count))]
        let removed = graph.steps[removeIdx]
        var next = graph
        next.steps.remove(at: removeIdx)
        for idx in next.steps.indices where next.steps[idx].needs.contains(removed.id) {
            var updatedNeeds: [String] = []
            for dep in next.steps[idx].needs {
                if dep == removed.id {
                    for inherited in removed.needs where !updatedNeeds.contains(inherited) {
                        updatedNeeds.append(inherited)
                    }
                } else if !updatedNeeds.contains(dep) {
                    updatedNeeds.append(dep)
                }
            }
            next.steps[idx].needs = updatedNeeds
            next.steps[idx].inputs = strippedTemplate(stepID: removed.id, in: next.steps[idx].inputs)
        }
        return GraphMutationProposal(
            graph: next,
            operatorKind: .removeStep,
            description: "remove_step(\(removed.id))",
            signature: signature(of: next)
        )
    }

    static func mutateRewireStep(
        _ graph: ComposeGraphSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        guard graph.steps.count >= 2 else { return nil }
        let fallbacks = Set(graph.steps.compactMap(\.onError.fallbackStep))
        for idx in graph.steps.indices.reversed() where idx > 0 {
            let step = graph.steps[idx]
            guard step.type == .model && !fallbacks.contains(step.id) else { continue }
            let missingDeps = (0..<idx).map { graph.steps[$0].id }.filter { dep in
                !step.needs.contains(dep) && !fallbacks.contains(dep)
            }
            if let dep = missingDeps.first {
                var next = graph
                next.steps[idx].needs.append(dep)
                next.steps[idx].inputs = prependedTemplate(stepID: dep, in: next.steps[idx].inputs)
                return GraphMutationProposal(
                    graph: next,
                    operatorKind: .rewireStep,
                    description: "rewire_step(add \(dep) -> \(step.id))",
                    signature: signature(of: next)
                )
            }
        }
        let terminalModels = graph.steps.filter { $0.type == .model && $0.id != graph.output && !fallbacks.contains($0.id) }
        if let alt = terminalModels.last {
            var next = graph
            next.output = alt.id
            return GraphMutationProposal(
                graph: next,
                operatorKind: .rewireStep,
                description: "rewire_step(output -> \(alt.id))",
                signature: signature(of: next)
            )
        }
        return nil
    }
}

extension ComposeGraphMutator {
    static func mutateAddRetry(
        _ graph: ComposeGraphSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        let candidates = graph.steps.indices.filter { idx in
            let type = graph.steps[idx].type
            let current = graph.steps[idx].retry?.max ?? 0
            return (type == .model || type == .tool || type == .decide) && current < 3
        }
        guard !candidates.isEmpty else { return nil }
        let idx = candidates[Int(rng.next() % UInt64(candidates.count))]
        let nextMax = min(3, (graph.steps[idx].retry?.max ?? 0) + 1)
        var next = graph
        next.steps[idx].retry = GraphRetrySpec(max: nextMax)
        return GraphMutationProposal(
            graph: next,
            operatorKind: .addRetry,
            description: "add_retry(\(next.steps[idx].id), max: \(nextMax))",
            signature: signature(of: next)
        )
    }

    static func mutateAddFallback(
        _ graph: ComposeGraphSpec,
        spec: ComposeSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        let candidates = graph.steps.indices.filter { graph.steps[$0].onError == .fail && graph.steps[$0].type == .model }
        guard !candidates.isEmpty else { return nil }
        let nonOutput = candidates.filter { graph.steps[$0].id != graph.output }
        let idx = (nonOutput.isEmpty ? candidates : nonOutput)[Int(rng.next() % UInt64((nonOutput.isEmpty ? candidates : nonOutput).count))]
        let step = graph.steps[idx]
        let existingIDs = Set(graph.steps.map(\.id))
        let modelNames = spec.models.keys.sorted()
        let fallbackModel = modelNames.first { $0 != step.model } ?? step.model ?? modelNames.first
        guard let fallbackModel else { return nil }
        var fbStep = GraphStepSpec(id: uniqueStepID(base: "\(step.id)_fb", existing: existingIDs), type: .model)
        fbStep.model = fallbackModel
        fbStep.needs = step.needs
        fbStep.inputs = step.inputs.isEmpty ? ["prompt": .string("$input.text")] : step.inputs
        fbStep.out = step.out ?? .text
        fbStep.maxTokens = step.maxTokens
        fbStep.temperature = step.temperature
        var next = graph
        next.steps[idx].onError = .fallback(fbStep.id)
        next.steps.insert(fbStep, at: idx + 1)
        if step.id == graph.output {
            let joinID = uniqueStepID(base: "final", existing: existingIDs.union([fbStep.id]))
            var join = GraphStepSpec(id: joinID, type: .model)
            join.model = fallbackModel
            join.needs = [step.id]
            join.inputs = ["prompt": .string("{{\(step.id)}}")]
            join.out = step.out ?? .text
            next.steps.append(join)
            next.output = joinID
        }
        return GraphMutationProposal(
            graph: next,
            operatorKind: .addFallback,
            description: "add_fallback(\(step.id) -> \(fbStep.id))",
            signature: signature(of: next)
        )
    }

    static func mutateAddWhenBranch(
        _ graph: ComposeGraphSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        let fallbacks = Set(graph.steps.compactMap(\.onError.fallbackStep))
        let candidates = graph.steps.indices.filter { idx in
            let step = graph.steps[idx]
            return step.id != graph.output && !fallbacks.contains(step.id)
        }
        guard !candidates.isEmpty else { return nil }
        let idx = candidates[Int(rng.next() % UInt64(candidates.count))]
        var next = graph
        let hasDecideBefore = (0..<idx).contains { next.steps[$0].type == .decide }
        if next.steps[idx].when == nil {
            next.steps[idx].when = hasDecideBefore
                ? AnswerRoute.When(escalated: true)
                : AnswerRoute.When(promptTokensOver: 128)
        } else {
            next.steps[idx].when = next.steps[idx].when?.promptTokensOver == 128
                ? AnswerRoute.When(modality: .text)
                : nil
        }
        return GraphMutationProposal(
            graph: next,
            operatorKind: .addWhenBranch,
            description: "add_when_branch(\(next.steps[idx].id))",
            signature: signature(of: next)
        )
    }

    static func mutateTuneTemperature(
        _ graph: ComposeGraphSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        let grid = [0.0, 0.2, 0.4, 0.7]
        let candidates = graph.steps.indices.filter { graph.steps[$0].type == .model }
        guard !candidates.isEmpty else { return nil }
        let idx = candidates[Int(rng.next() % UInt64(candidates.count))]
        let current = graph.steps[idx].temperature
        let choices = grid.filter { value in current.map { abs($0 - value) > 1e-6 } ?? true }
        guard !choices.isEmpty else { return nil }
        let chosen = choices[Int(rng.next() % UInt64(choices.count))]
        var next = graph
        next.steps[idx].temperature = chosen
        return GraphMutationProposal(
            graph: next,
            operatorKind: .tuneTemperature,
            description: "tune_temperature(\(next.steps[idx].id) = \(chosen))",
            signature: signature(of: next)
        )
    }

    static func mutateTuneMaxTokens(
        _ graph: ComposeGraphSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        let budgetCap = graph.budget?.maxTokens ?? 2048
        let grid = [128, 256, 512, 1024].filter { $0 <= max(128, budgetCap) }
        let candidates = graph.steps.indices.filter { graph.steps[$0].type == .model }
        guard !candidates.isEmpty else { return nil }
        let idx = candidates[Int(rng.next() % UInt64(candidates.count))]
        let current = graph.steps[idx].maxTokens
        let choices = grid.filter { $0 != current }
        guard !choices.isEmpty else { return nil }
        let chosen = choices[Int(rng.next() % UInt64(choices.count))]
        var next = graph
        next.steps[idx].maxTokens = chosen
        return GraphMutationProposal(
            graph: next,
            operatorKind: .tuneMaxTokens,
            description: "tune_max_tokens(\(next.steps[idx].id) = \(chosen))",
            signature: signature(of: next)
        )
    }
}

private extension ComposeGraphMutator {
    static func uniqueStepID(base: String, existing: Set<String>) -> String {
        var candidate = base
        var n = 1
        while existing.contains(candidate) {
            n += 1
            candidate = "\(base)_\(n)"
        }
        return candidate
    }

    static func prependedTemplate(stepID: String, in inputs: [String: GraphValue]) -> [String: GraphValue] {
        var updated = inputs
        if let existing = updated["prompt"]?.stringValue, !existing.isEmpty {
            updated["prompt"] = .string("{{\(stepID)}}\n\(existing)")
        } else {
            updated["prompt"] = .string("{{\(stepID)}}\n{{$input.text}}")
        }
        return updated
    }

    static func strippedTemplate(stepID: String, in inputs: [String: GraphValue]) -> [String: GraphValue] {
        var updated: [String: GraphValue] = [:]
        for (key, value) in inputs {
            updated[key] = stripValue(value, stepID: stepID)
        }
        return updated
    }

    static func stripValue(_ value: GraphValue, stepID: String) -> GraphValue {
        switch value {
        case .string(let text):
            let cleaned = text.replacing(ComposeGraphValidator.templatePattern) { match in
                let expr = match.1.trimmingCharacters(in: .whitespacesAndNewlines)
                let base = expr.split(separator: ".", maxSplits: 1).first.map(String.init) ?? ""
                return base == stepID ? "" : String(match.0)
            }.trimmingCharacters(in: .whitespacesAndNewlines)
            return .string(cleaned.isEmpty ? "$input.text" : cleaned)
        case .array(let items):
            return .array(items.map { stripValue($0, stepID: stepID) })
        case .object(let map):
            return .object(map.mapValues { stripValue($0, stepID: stepID) })
        case .null, .bool, .int, .double:
            return value
        }
    }
}
