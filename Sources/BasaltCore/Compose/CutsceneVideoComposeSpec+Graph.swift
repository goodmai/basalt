import Foundation

extension ComposeSpec {
    package var cutsceneDirector: String? {
        cutsceneGraph != nil && models["director"] != nil ? "director" : nil
    }

    var cutsceneModels: Set<String> {
        var names = Set(cutsceneGraph?.modelReferences.map(\.1) ?? [])
        if let director = cutsceneDirector { names.insert(director) }
        return names
    }

    var cutsceneIssues: [Issue] {
        guard let graph = cutsceneGraph else { return [] }
        guard version == 2, schemaMinorVersion == 3 else {
            return [Issue("cutscene_graph", "requires version: 2.3")]
        }
        var result: [Issue] = []
        for (role, model) in graph.modelReferences {
            if models[model]?.isCloud != false {
                result.append(Issue("cutscene_graph.\(role)", "expected a declared local model, got '\(model)'"))
            }
        }
        if let director = cutsceneDirector, models[director]?.isCloud == true {
            result.append(Issue("models.director", "the cutscene director must be local"))
        }
        do {
            _ = try graph.sceneGraph(sceneID: name, memoryProfile: .default64GB, postProcess: .init())
        } catch {
            result.append(Issue("cutscene_graph", error.localizedDescription))
        }
        return result
    }
}

extension CutsceneVideoComposeSpec {
    public func sceneGraph(
        sceneID: String,
        memoryProfile: CutsceneMemoryProfile,
        postProcess: CutsceneMasteringSpec.PostProcessConfig
    ) throws(BasaltError) -> CutsceneGraphSpec {
        try validateStages()
        let source = try VideoGenerationRequest.parseSize(segments.size)
        let range = VideoGenerationRequest.minDimension ... VideoGenerationRequest.maxDimension
        guard range.contains(source.width), range.contains(source.height) else {
            throw .invalidRequestStructure(details: "stage4_segments.size must be within \(range)")
        }
        let quality = segments.qualityGate
        let gate = CutsceneMotionGatePolicy(
            minMAE: quality.minMAE, maxMAE: quality.maxMAE,
            maxRetries: quality.maxRetries, seedStride: quality.seedStride
        )
        let spec = CutsceneGraphSpec(
            sceneID: sceneID,
            outputDirectory: outputDirectory,
            canvas: CutsceneCanvasSpec(width: source.width, height: source.height),
            states: keyframes.states,
            edges: try orderedSegments(),
            policy: CutscenePipelinePolicy(
                motionGate: gate, mastering: try masteringSpec(postProcess), memoryProfile: memoryProfile
            )
        )
        try CutsceneGraphValidator.validate(spec)
        return spec
    }

    private func validateStages() throws(BasaltError) {
        try validateSelectors()
        let image = try ImageGenerationRequest.parseSize(master.size)
        let range = ImageGenerationRequest.minDimension ... ImageGenerationRequest.maxDimension
        guard range.contains(image.width), range.contains(image.height),
              image.width.isMultiple(of: 16), image.height.isMultiple(of: 16) else {
            throw .invalidRequestStructure(details: "stage1_master.size requires multiples of 16 within \(range)")
        }
        guard (1 ... 100).contains(master.steps), (1 ... 100).contains(segments.steps) else {
            throw .invalidRequestStructure(details: "stage1_master.steps and stage4_segments.steps must be in 1...100")
        }
        guard overlay.denoise.isFinite, (0 ... 1).contains(overlay.denoise) else {
            throw .invalidRequestStructure(details: "stage2_overlay_inpaint.denoise must be finite within 0...1")
        }
        guard HubPathContainment.isSafePathComponent(mastering.manifest),
              !mastering.manifest.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains),
              mastering.manifest.hasSuffix(".json") else {
            throw .invalidRequestStructure(details: "stage5_mastering.manifest must be a single JSON file name")
        }
    }

    private func validateSelectors() throws(BasaltError) {
        let selections = [
            ("cutscene_overlay", "blend", overlay.blend),
            ("cutscene_overlay", "warp", overlay.warp),
            ("cutscene_keyframes", "reference_mode", keyframes.referenceMode),
            ("cutscene_modes", "loop", segments.modes.loop),
            ("cutscene_modes", "transition", segments.modes.transition),
            ("cutscene_modes", "chaotic_mode", segments.modes.chaoticMode),
            ("cutscene_quality_gate", "metric", segments.qualityGate.metric),
            ("cutscene_mastering", "temporal_denoise", mastering.temporalDenoise),
            ("cutscene_mastering", "film_grain", mastering.filmGrain),
        ]
        for (section, name, value) in selections {
            let field = ComposeSchema.cutsceneSections[section]?.first { $0.name == name }
            guard case .choice(let allowed) = field?.kind, allowed.contains(value) else {
                throw .invalidRequestStructure(details: "unsupported cutscene option '\(value)' for \(name)")
            }
        }
    }

    private func orderedSegments() throws(BasaltError) -> [CutsceneSegmentEdge] {
        let states = keyframes.states
        let chaotic = Set(segments.modes.chaoticStates)
        guard chaotic.count == segments.modes.chaoticStates.count, chaotic.isSubset(of: Set(states)) else {
            throw .invalidRequestStructure(details: "stage4_segments.modes.chaotic_states must be unique declared states")
        }
        let timing = CutsceneSegmentEdge.Timing(
            rawFrameCount: segments.frames,
            interpolationFactor: segments.interpolate.factor,
            timebase: segments.interpolate.targetFPS,
            endpointRule: .halfOpenSharedEndpoint
        )
        var edges: [CutsceneSegmentEdge] = []
        for (index, state) in states.enumerated() {
            if index > 0 {
                edges.append(.init(
                    id: "transition_\(index)", startState: states[index - 1], endState: state,
                    mode: .flf2vTransition, timing: timing
                ))
            }
            edges.append(.init(
                id: "loop_\(index)", startState: state, endState: state,
                mode: chaotic.contains(state) ? .i2vCrossfade : .flf2vLoop, timing: timing
            ))
        }
        return edges
    }

    private func masteringSpec(
        _ postProcess: CutsceneMasteringSpec.PostProcessConfig
    ) throws(BasaltError) -> CutsceneMasteringSpec {
        let grid = try VideoGenerationRequest.parseSize(mastering.tileGrid)
        let output: VideoDimensions
        switch mastering.downscale {
        case "area_1080p": output = .init(width: 1_920, height: 1_080)
        case "area_2160p": output = .init(width: 3_840, height: 2_160)
        default: throw .invalidRequestStructure(details: "unsupported stage5_mastering.downscale")
        }
        return CutsceneMasteringSpec(
            upscaleFactor: 4, outputDimensions: output,
            tileGrid: .init(rows: grid.height, cols: grid.width),
            encoding: .init(
                targetFPS: segments.interpolate.targetFPS, bFrames: mastering.bFrames,
                gopSize: mastering.gopSize, codec: mastering.codec
            ),
            postProcess: postProcess
        )
    }
}
