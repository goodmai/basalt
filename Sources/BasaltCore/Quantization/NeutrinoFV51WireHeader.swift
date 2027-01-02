import Foundation

private struct RawUnnamedTensor: Codable {
    let offset: UInt64
    let nbytes: UInt64
    let dtype: NeutrinoFV51DType
    let shape: [Int]
}

struct NeutrinoFV51WireHeader: Codable {
    let format: String
    let version: Int?
    let alignment: UInt64?
    let avgBPW: Double?
    let bitsPerWeight: Double?
    let moeTierBPW: [Double]?
    let attnBits: [Int]?
    let codebook: NeutrinoFV51CodebookMetadata?
    let sideTensorCount: Int?
    let headMeta: NeutrinoFV51TierCounts?
    let embedMeta: NeutrinoFV51TierCounts?
    let tensors: [NeutrinoFV51TensorEntry]

    enum CodingKeys: String, CodingKey {
        case format, version, alignment, codebook, tensors, entries
        case avgBPW = "avg_bpw", bitsPerWeight = "bits_per_weight", moeTierBPW = "moe_tier_bpw"
        case attnBits = "attn_bits", sideTensorCount = "n_side", headMeta = "head_meta", embedMeta = "embed_meta"
    }

    static func read(_ data: Data) throws(NeutrinoFV51Error) -> (Self, Data?) {
        do {
            let fields = try Neutrino2ContainerReader.uniqueHeaderFields(data)
            guard (fields["tensors"] == nil) != (fields["entries"] == nil) else {
                throw NeutrinoFV51Error.malformedHeader("expected exactly one of tensors and entries")
            }
            let header = try JSONDecoder().decode(Self.self, from: data)
            guard fields["entries"] != nil else { return (header, nil) }
            guard let config = fields["config"], case .object = config, case .object = config["text_config"] else {
                throw NeutrinoFV51Error.malformedHeader("entries require embedded config.text_config")
            }
            try header.validateHeadRows(config)
            return (header, Data(config.text.utf8))
        } catch let error as NeutrinoFV51Error {
            throw error
        } catch {
            throw .malformedHeader(String(describing: error))
        }
    }

    private func validateHeadRows(_ config: OrderedJSON) throws(NeutrinoFV51Error) {
        guard let headMeta, let text = config["text_config"], let vocab = text["unpadded_vocab_size"] ?? text["vocab_size"],
              let count = Int(vocab.text), count > 0 else {
            throw .invalidMetadata("missing FV51MAC1 head or vocabulary")
        }
        var remaining = count
        for rows in [headMeta.n0, headMeta.n3, headMeta.n4, headMeta.nt] {
            guard rows >= 0, rows <= remaining else { throw .invalidMetadata("head_meta exceeds the unpadded vocabulary") }
            remaining -= rows
        }
        guard remaining == 0 else { throw .invalidMetadata("head_meta does not cover the unpadded vocabulary") }
    }

    init(metadata: NeutrinoFV51Metadata, tensors: [NeutrinoFV51TensorEntry]) {
        (format, version, alignment) = (metadata.format, metadata.version, metadata.alignment)
        (avgBPW, bitsPerWeight, codebook) = (metadata.bitRate?.averageBPW, nil, metadata.bitRate?.codebook)
        moeTierBPW = metadata.bitRate.flatMap { $0.moeTierBPW.isEmpty ? nil : $0.moeTierBPW }
        attnBits = metadata.bitRate.flatMap { $0.attnBits.isEmpty ? nil : $0.attnBits }
        (sideTensorCount, headMeta, embedMeta, self.tensors) = (metadata.sideTensorCount, metadata.headMeta, metadata.embedMeta, tensors)
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        format = try c.decode(String.self, forKey: .format)
        (version, alignment) = (try c.decodeIfPresent(Int.self, forKey: .version), try c.decodeIfPresent(UInt64.self, forKey: .alignment))
        (avgBPW, bitsPerWeight) = (try c.decodeIfPresent(Double.self, forKey: .avgBPW), try c.decodeIfPresent(Double.self, forKey: .bitsPerWeight))
        moeTierBPW = try c.decodeIfPresent([Double].self, forKey: .moeTierBPW)
        (codebook, sideTensorCount) = (try c.decodeIfPresent(NeutrinoFV51CodebookMetadata.self, forKey: .codebook), try c.decodeIfPresent(Int.self, forKey: .sideTensorCount))
        if c.contains(.entries) {
            let bits = try c.decode([String: Int].self, forKey: .attnBits)
            guard !bits.isEmpty, bits.keys.allSatisfy({ !$0.isEmpty }), sideTensorCount != nil else {
                throw NeutrinoFV51Error.invalidMetadata("missing projection widths or n_side")
            }
            attnBits = bits.sorted { $0.key < $1.key }.map(\.value)
            headMeta = try c.decode(NeutrinoFV51TierCounts.self, forKey: .headMeta)
            let embedding = try c.decode(EmbeddingLayout.self, forKey: .embedMeta)
            try embedding.validate()
            embedMeta = nil
            tensors = try c.decode([NeutrinoFV51TensorEntry].self, forKey: .entries)
            return
        }
        attnBits = try c.decodeIfPresent([Int].self, forKey: .attnBits)
        headMeta = try c.decodeIfPresent(NeutrinoFV51TierCounts.self, forKey: .headMeta)
        embedMeta = try c.decodeIfPresent(NeutrinoFV51TierCounts.self, forKey: .embedMeta)
        if let list = try? c.decode([NeutrinoFV51TensorEntry].self, forKey: .tensors) {
            tensors = list
        } else {
            let map = try c.decode([String: RawUnnamedTensor].self, forKey: .tensors)
            tensors = map.keys.sorted().compactMap { k in map[k].map { NeutrinoFV51TensorEntry(name: k, offset: $0.offset, nbytes: $0.nbytes, dtype: $0.dtype, shape: $0.shape) } }
        }
    }

    func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(format, forKey: .format)
        try c.encodeIfPresent(version, forKey: .version); try c.encodeIfPresent(alignment, forKey: .alignment)
        try c.encodeIfPresent(avgBPW, forKey: .avgBPW); try c.encodeIfPresent(moeTierBPW, forKey: .moeTierBPW)
        try c.encodeIfPresent(attnBits, forKey: .attnBits); try c.encodeIfPresent(codebook, forKey: .codebook)
        try c.encodeIfPresent(sideTensorCount, forKey: .sideTensorCount)
        try c.encodeIfPresent(headMeta, forKey: .headMeta); try c.encodeIfPresent(embedMeta, forKey: .embedMeta)
        let map = Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, RawUnnamedTensor(offset: $0.offset, nbytes: $0.nbytes, dtype: $0.dtype, shape: $0.shape)) })
        try c.encode(map, forKey: .tensors)
    }

    func toMetadata() -> NeutrinoFV51Metadata {
        let bpw = avgBPW ?? bitsPerWeight
        let bitRate = (bpw != nil || moeTierBPW != nil || attnBits != nil || codebook != nil)
            ? NeutrinoFV51BitRateMetadata(averageBPW: bpw, moeTierBPW: moeTierBPW ?? [], attnBits: attnBits ?? [], codebook: codebook) : nil
        let side = (sideTensorCount != nil || headMeta != nil || embedMeta != nil)
            ? NeutrinoFV51SideMetadata(sideTensorCount: sideTensorCount, headMeta: headMeta, embedMeta: embedMeta) : nil
        return NeutrinoFV51Metadata(
            format: format, version: version ?? NeutrinoFV51Constants.supportedVersion,
            alignment: alignment ?? NeutrinoFV51Constants.defaultAlignment, bitRate: bitRate, side: side
        )
    }
}

private struct EmbeddingLayout: Decodable {
    let tailRank: Int
    let q4Group: Int
    let q3Group: Int

    private enum CodingKeys: String, CodingKey {
        case tailRank = "tail_r", q4Group = "q4_g", q3Group = "q3_g"
    }

    func validate() throws(NeutrinoFV51Error) {
        guard tailRank > 0, q4Group > 0, q3Group > 0 else {
            throw .invalidMetadata("invalid embed_meta tail rank or group size")
        }
    }
}
