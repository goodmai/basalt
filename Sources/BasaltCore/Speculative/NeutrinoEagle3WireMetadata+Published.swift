import Foundation

extension NeutrinoEagle3WireMetadata {
    static func read(
        _ data: Data, fileSize: UInt64?, publishedOnly: Bool
    ) throws(NeutrinoEagle3Error) -> Self {
        do {
            let fields = try Neutrino2ContainerReader.uniqueHeaderFields(data)
            if fields["entries"] == nil && fields["config"] == nil && !publishedOnly {
                return try JSONDecoder().decode(Self.self, from: data)
            }
            guard fields.keys.allSatisfy(isEnvelopeField),
                  let config = fields["config"], let directory = fields["entries"],
                  let declared = fields["total_bytes"].flatMap({ UInt64($0.text) }),
                  fileSize == nil || fileSize == declared else {
                throw NeutrinoEagle3Error.malformedMetadata("invalid published draft envelope or size")
            }
            let decoder = JSONDecoder()
            var wire = try decoder.decode(Self.self, from: Data(config.text.utf8))
            try wire.checkPublishedConfig(fields: fields, config: config)
            wire.format = NeutrinoEagle3Header.defaultFormat
            wire.nf4GroupSize = 128
            let entries = try decoder.decode([NeutrinoFV51TensorEntry].self, from: Data(directory.text.utf8))
            let payloadOffset = UInt64(data.count) + UInt64(NeutrinoEagle3Header.prefixByteCount)
            try wire.installDirectory(entries, payloadOffset: payloadOffset, fileSize: declared)
            return wire
        } catch let error as NeutrinoEagle3Error {
            throw error
        } catch {
            throw .malformedMetadata(String(describing: error))
        }
    }

    private static func isEnvelopeField(_ key: String) -> Bool {
        switch key {
        case "version", "format": true
        case "family", "nf4_gsize", "nf4_layout", "weight_scheme", "nf4_centroids_f32": false
        default: CodingKeys(rawValue: key) == nil
        }
    }

    private func checkPublishedConfig(
        fields: [String: OrderedJSON], config: OrderedJSON
    ) throws(NeutrinoEagle3Error) {
        guard version == 2, fields["version"]?.text == "2",
              fields["format"]?.text == "\"\(NeutrinoEagle3Header.defaultFormat)\"",
              arch == NeutrinoEagle3Header.defaultArch,
              config["nf4_gsize"]?.text == "128",
              config["nf4_layout"]?.text == #""v51_nf4_g128_u4_tg""#,
              config["weight_scheme"]?.text == #""nf4_g128""# else {
            throw .malformedMetadata("draft identity or NF4 layout mismatch")
        }
        guard numLayers != nil, intermediateSize != nil, numAttentionHeads != nil,
              numKeyValueHeads != nil, headDim != nil, layerWindows?.isEmpty == false,
              targetLayerIds?.isEmpty == false, finalLogitSoftcapping != nil,
              tensors == nil, nf4GroupSize == nil, format == nil else {
            throw .malformedMetadata("missing or ambiguous NF4 geometry")
        }
    }

    private mutating func installDirectory(
        _ entries: [NeutrinoFV51TensorEntry], payloadOffset: UInt64, fileSize: UInt64
    ) throws {
        let (names, ordered) = try NeutrinoFV51Container.validateTensors(
            entries, alignment: NeutrinoFV51Constants.defaultAlignment, headerEnd: payloadOffset,
            fileSize: fileSize, codebook: nil)
        guard let ids = names["vocab_ids"], ids.dtype == .i32, ids.shape.count == 1,
              names["tok_to_sub"]?.dtype == .i32, names["tok_to_sub"]?.shape == [vocabSize],
              names["nf4_centroids"]?.dtype == .f32, names["nf4_centroids"]?.shape == [16],
              shortlistSize == nil || shortlistSize == ids.shape.first else {
            throw NeutrinoEagle3Error.invalidGeometry("NF4 vocabulary, shortlist or centroid shape")
        }
        shortlistSize = ids.shape.first
        tensors = ordered.map {
            NeutrinoEagle3TensorEntry(
                name: $0.name, offset: $0.offset - payloadOffset, nbytes: $0.nbytes,
                dtype: $0.dtype.rawValue, shape: $0.shape)
        }
    }
}
