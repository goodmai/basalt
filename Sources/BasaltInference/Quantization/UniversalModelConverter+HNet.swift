import BasaltCore

package enum HNetQuantizationPolicy: Sendable {
    package static let preservedSubstrings: [String] = [
        "dechunk",
        "chunker",
        "router",
        "pad_dimension",
        "dt_bias",
        "conv_weight",
        "conv_bias",
        "conv1d",
        "rotary_emb",
        "freqs_cis",
    ]

    package static let preservedExactLeaves: Set<Substring> = [
        "a_log",
        "d",
        "bias",
        "pad_dimension",
        "in_proj_a",
        "in_proj_b",
    ]

    package static let preservedSegmentSubstrings: [String] = [
        "norm",
        "embed",
        "lm_head",
    ]

    package static let preservedExactSegments: Set<Substring> = [
        "gate",
    ]

    package static func shouldPreserveHighPrecision(
        tensorName: String,
        extraProtectedSubstrings: [String] = []
    ) -> Bool {
        if HNetRoutingCore.isProtectedHNetWeightKey(
            tensorName,
            extraSubstrings: extraProtectedSubstrings
        ) {
            return true
        }
        let lower = tensorName.lowercased()
        if preservedSubstrings.contains(where: { lower.contains($0) }) {
            return true
        }
        let segments = lower.split(separator: ".")
        guard let leaf = segments.last else {
            return true
        }
        if preservedExactLeaves.contains(leaf) {
            return true
        }
        return segments.contains { segment in
            preservedExactSegments.contains(segment)
                || preservedSegmentSubstrings.contains(where: { segment.contains($0) })
        }
    }

    package static func shouldQuantizeTensor(
        name: String,
        shape: [Int],
        groupSize: Int,
        extraProtectedSubstrings: [String] = []
    ) -> Bool {
        let lower = name.lowercased()
        guard groupSize > 0,
              (2 ... 3).contains(shape.count),
              shape.allSatisfy({ $0 > 0 }),
              let lastDim = shape.last,
              lastDim.isMultiple(of: groupSize),
              lower.hasSuffix(".weight"),
              !shouldPreserveHighPrecision(
                  tensorName: name,
                  extraProtectedSubstrings: extraProtectedSubstrings
              )
        else {
            return false
        }
        return WeightConverter.isLinearPath(lower)
    }
}
