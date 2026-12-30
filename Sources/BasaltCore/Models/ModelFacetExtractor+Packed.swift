extension ModelFacetExtractor {
    static func resolvedQuantization(_ config: [String: Any]) -> QuantExtraction? {
        let resolution = ModelInspector.resolvePackedManifest(config)
        let rate = ModelFitAnalyzer.rateDescriptor(for: resolution, config: config)
        var result: QuantExtraction
        switch resolution {
        case .none:
            return nil
        case .invalid:
            result = mergeQuant(nameQuant: QuantExtraction(), configQuant: QuantExtraction(), config: config)
        case .conflict:
            return QuantExtraction(isPacked: true)
        case .gguf(let modules):
            if let first = modules.values.first, modules.values.allSatisfy({ $0 == first }) {
                result = ggufFormat(first.name) ?? QuantExtraction()
            } else {
                result = QuantExtraction(quant: "gguf", aliases: ["gguf"])
            }
        case .native(let layout):
            result = nativeFormat(layout)
        case .packed(let layout):
            guard let tag = layout.tag else { return QuantExtraction(isPacked: true) }
            if case .lamq(_, let allowed) = layout, Set(allowed).count > 1 {
                return QuantExtraction(quant: tag, aliases: [tag], isPacked: true)
            }
            result = packedFormat(tag, bits: rate.map { Double($0.nominalBits) })
        }
        result.isPacked = true
        result.effectiveBits = rate?.effectiveBitsPerWeight
        return result
    }

    private static func nativeFormat(_ layout: ModelInspector.NativePackedLayout) -> QuantExtraction {
        switch layout {
        case .nf4: packedFormat("nf4", bits: 4)
        case .tfq6(let spec): packedFormat("tfq6", bits: spec.bpw)
        case .qtip(let spec): packedFormat("qtip", bits: spec.bpw)
        case .strataSK(let spec): packedFormat("strata-sk", bits: Double(spec.code.nominalBits))
        case .invalid: QuantExtraction()
        }
    }
}
