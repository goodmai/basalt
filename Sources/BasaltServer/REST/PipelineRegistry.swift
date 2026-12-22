import Foundation
import BasaltCore

package struct PipelineSystem: Sendable {
    package var decisions: (any DecisionEngine)?
    package var stages: PipelineStages
    package var speech: (any SpeechSynthesizer)?
    package var duplexSpeech: (any DuplexSpeechProvider)? = nil
    package var image: (any ImageSynthesizer)?
    package var music: (any MusicSynthesizer)?
    package var video: (any VideoSynthesizer)?
    package var graph: GraphRuntimeSystem? = nil

    package init(
        decisions: (any DecisionEngine)?,
        stages: PipelineStages,
        speech: (any SpeechSynthesizer)? = nil,
        image: (any ImageSynthesizer)? = nil,
        music: (any MusicSynthesizer)? = nil,
        video: (any VideoSynthesizer)? = nil
    ) {
        (self.decisions, self.stages, self.speech, self.image, self.music, self.video) = (
            decisions, stages, speech, image, music, video
        )
    }

    package init(decisions: (any DecisionEngine)?, stages: PipelineStages, graph: GraphRuntimeSystem) {
        (self.decisions, self.stages, self.graph) = (decisions, stages, graph)
    }
}

package actor PipelineRegistry {
    private var systems: [String: PipelineSystem]
    var simpleSelections = SimpleSelectionBook()
    private(set) var simpleGeneration = SelectionPermit()

    package init(_ systems: [String: PipelineSystem]) { self.systems = systems }

    package var names: [String] { systems.keys.sorted() }

    package func system(_ name: String) -> PipelineSystem? { systems[name] }

    package func allSystems() -> [String: PipelineSystem] { systems }

    package func replace(_ next: [String: PipelineSystem], preset: ComposeSpec? = nil, revision: String? = nil) {
        simpleGeneration.revoke()
        simpleGeneration = SelectionPermit()
        systems = next
        simpleSelections.replacePreset(next[ComposeSpec.defaultPipeline] == nil ? nil : preset, revision: revision)
    }
}
