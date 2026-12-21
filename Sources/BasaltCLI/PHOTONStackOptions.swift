import ArgumentParser
import BasaltCore

struct PHOTONStackOptions: ParsableArguments {
    @Option(
        name: .customLong("photon-draft-chunk-k"),
        help: "Chunk-aligned draft length K for PHOTON-16x speculative decoding (4, 8, or 16)"
    )
    var draftChunkK: Int = 8

    @Flag(
        name: .customLong("photon-dflash4"),
        help: "Enable PHOTON Level-0 DFlash-4 block drafting (mutually exclusive with --photon-weaver)"
    )
    var dflash4 = false

    @Flag(
        name: .customLong("photon-weaver"),
        help: "Enable PHOTON Weaver tree-weaving speculative decoding (mutually exclusive with --photon-dflash4 and --photon-ultra-fast)"
    )
    var weaver = false

    @Flag(
        name: .customLong("photon-ultra-fast"),
        help: "Enable unified PHOTON ultra-fast stack (DFlash-4, fused top-2 lm_head argmax, vectorized hierGen prefill)"
    )
    var ultraFast = false

    func makePolicy(
        vocabCodec: VocabCodec = .full,
        useFusedTop2Argmax: Bool? = nil,
        decodeBoost: PHOTONDecodeBoostOptions = .disabled,
        sharedVocabSize: Int? = nil
    ) -> PHOTONSpeculativeStackPolicy {
        let resolvedFused = useFusedTop2Argmax ?? ultraFast
        return PHOTONSpeculativeStackPolicy(
            draftChunkK: draftChunkK,
            enableDFlash4: dflash4 || ultraFast,
            enableWeaver: weaver,
            enableUltraFast: ultraFast,
            vocab: PHOTONStackVocabPolicy(
                sharedVocabSize: sharedVocabSize,
                codec: vocabCodec,
                useFusedTop2Argmax: resolvedFused
            ),
            decodeBoost: decodeBoost
        )
    }

    func validate() throws {
        do {
            _ = try makePolicy().validated()
        } catch {
            throw ValidationError(error.errorDescription ?? error.localizedDescription)
        }
    }
}
