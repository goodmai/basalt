import BasaltCore
import Foundation

extension Inkling2Configuration {
    static func neutrinoConfiguration(sidecar: Data, container: NeutrinoFV51Container) throws -> Self {
        let decoder = JSONDecoder()
        guard let embedded = container.embeddedConfiguration else {
            decoder.allowsJSON5 = true
            return try decoder.decode(Self.self, from: sidecar)
        }
        let fields = try Neutrino2ContainerReader.uniqueHeaderFields(sidecar)
        let header = try Neutrino2ContainerReader.uniqueHeaderFields(embedded)
        let configuration = try decoder.decode(Self.self, from: embedded)
        guard Self.hasSingleLoopConfig(header), configuration.modelType == "inkling2_loop_text" else {
            throw Invalid(description: "FV51MAC1 requires an Inkling-2 loop config")
        }
        if fields["text_config"] != nil {
            guard Self.hasSingleLoopConfig(fields),
                  fields["eos_token_id"] == header["eos_token_id"],
                  fields["architectures"] == nil || fields["architectures"] == header["architectures"],
                  fields["text_config"]?["model_max_length"] == header["text_config"]?["model_max_length"],
                  fields["text_config"]?["max_position_embeddings"] == header["text_config"]?["max_position_embeddings"],
                  try decoder.decode(Self.self, from: sidecar) == configuration else {
                throw Invalid(description: "config.json disagrees with FV51MAC1 loop geometry")
            }
        } else {
            try configuration.validateNeutrinoStub(fields, header: header)
        }
        return configuration
    }

    private static func hasSingleLoopConfig(_ fields: [String: OrderedJSON]) -> Bool {
        fields["model_type"]?.text == #""inkling2_loop""#
            && fields["max_position_embeddings"] == nil
            && fields["model_max_length"] == nil
            && fields["text_config"]?["eos_token_id"] == nil
            && fields["text_config"]?["mtp_config"] == nil
            && fields.keys.allSatisfy { $0 == "model_type" || CodingKeys(rawValue: $0) == nil }
    }

    private func validateNeutrinoStub(_ fields: [String: OrderedJSON], header: [String: OrderedJSON]) throws {
        let allowed: Set<String> = [
            "model_type", "vocab_size", "architectures", "library_name", "eos_token_id", "max_position_embeddings"
        ]
        guard Set(fields.keys).isSubset(of: allowed),
              fields["model_type"]?.text == #""neutrino2""#,
              fields["vocab_size"]?.text == String(unpaddedVocabSize),
              fields["architectures"] == nil || fields["architectures"]?.text == #"["Neutrino2"]"#,
              fields["library_name"] == nil || fields["library_name"]?.text == #""fermion""# else {
            throw Invalid(description: "invalid Neutrino-2 config.json or FV51MAC1 vocabulary mismatch")
        }
        if let eos = fields["eos_token_id"] {
            guard let token = Int(eos.text), token >= 0, token < unpaddedVocabSize, eos == header["eos_token_id"] else {
                throw Invalid(description: "Neutrino-2 EOS disagrees with FV51MAC1")
            }
        }
        if let limit = fields["max_position_embeddings"] {
            guard let length = Int(limit.text), length > 0,
                  let modelMax = header["text_config"]?["model_max_length"].flatMap({ Int($0.text) }),
                  length <= modelMax else {
                throw Invalid(description: "Neutrino-2 position limit exceeds FV51MAC1 model context")
            }
        }
    }
}
