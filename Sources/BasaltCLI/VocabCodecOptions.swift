import ArgumentParser
import BasaltCore

struct VocabCodecOptions: ParsableArguments {
    @Option(
        name: .customLong("vocab-codec"),
        help: "Output-head vocabulary codec: full (default, keep all rows) | latin (slice lm_head to special/control/tool tokens, ASCII/Latin U+0000...U+036F, and punctuation/math/symbols U+2000...U+2BFF) | latin-cyrillic (keep latin plus Cyrillic U+0400...U+052F, U+1C80...U+1C8F, U+2DE0...U+2DFF, U+A640...U+A69F)"
    )
    var vocabCodec: VocabCodec?

    var resolved: VocabCodec {
        vocabCodec ?? .full
    }
}

extension VocabCodec: ExpressibleByArgument {
    public init?(argument: String) {
        guard let parsed = VocabCodec.canonical(argument) else { return nil }
        self = parsed
    }
}
