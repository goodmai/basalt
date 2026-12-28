import BasaltCore
import Foundation
import Hub
import Testing
@testable import BasaltInference

@Suite("Tokenizer postprocessor admission", TrainingScratch())
struct TokenizerPostProcessorTests {
    @Test("Incomplete templates and unsupported operations fail before construction inside a sequence",
          arguments: [
              #"{"type":"TemplateProcessing","single":[]}"#,
              #"{"type":"TemplateProcessing","pair":[]}"#,
              #"{"type":"TemplateProcessing","single":[{"Sequence":{"id":"B"}}],"pair":[]}"#,
              #"{"type":"Sequence"}"#,
              #"{"type":"Unknown"}"#,
              #"{"type":"BertProcessing","cls":["c",0]}"#,
              #"{"type":"RobertaProcessing","cls":["c",-1],"sep":["s",1]}"#
          ])
    func invalid(processor: String) async throws {
        let folder = try TrainingScratch.make()
        let config = #"{"tokenizer_class":"PreTrainedTokenizerFast"}"#
        let tokenizer = """
            {"model":{"type":"BPE","vocab":{"a":1},"merges":[]},
             "post_processor":{"type":"Sequence","processors":[{"type":"ByteLevel"},\(processor)]}}
            """
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appending(component: "config.json"))
        try Data(config.utf8).write(to: folder.appending(component: "tokenizer_config.json"))
        try Data(tokenizer.utf8).write(to: folder.appending(component: "tokenizer.json"))
        await #expect(throws: BasaltError.self) {
            _ = try await MLXInferenceEngine.upstreamTokenizer(at: folder)
        }
    }

    @Test("Recognized single, pair and optional postprocessors remain supported")
    func valid() {
        let first = Config(["Sequence": Config(["id": Config("A")])])
        let second = Config(["Sequence": Config(["id": Config("B")])])
        let template = Config(["type": Config("TemplateProcessing"), "single": Config([first]), "pair": Config([first, second])])
        let tokens = Config(["type": Config("BertProcessing"), "cls": Config([Config("c"), Config(0)]),
                             "sep": Config([Config("s"), Config(1)])])
        let nested = Config(["type": Config("Sequence"), "processors": Config([template, tokens])])
        #expect(MLXInferenceEngine.supportsPostProcessor(nested))
        #expect(MLXInferenceEngine.supportsPostProcessor(Config([String: Config]())))
    }
}
