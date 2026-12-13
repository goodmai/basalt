import BasaltCore
import Foundation

package enum CSAHCAMode: String, Codable, Sendable, Equatable, CaseIterable {
    case csa
    case hca
}

package struct CSAHCAConfiguration: Codable, Sendable, Equatable {
    package var hiddenSize: Int
    package var numHeads: Int
    package var kvCompressRank: Int
    package var coarseRank: Int
    package var qkNopeHeadDim: Int
    package var qkRopeHeadDim: Int
    package var vHeadDim: Int
    package var mode: CSAHCAMode
    package var topK: Int?
    package var localWindow: Int
    package var chunkSize: Int
    package var phaseAlignedCoarse: Bool
    package var useLatentNorm: Bool
    package var ropeTheta: Float
    package var ropeInterleave: Bool
    package var rmsNormEps: Float
    package var maxPositionEmbeddings: Int

    package var qkHeadDim: Int { qkNopeHeadDim + qkRopeHeadDim }
    package var fullKVProjectionDim: Int { numHeads * (qkNopeHeadDim + vHeadDim) }
    package var isNoPE: Bool { qkRopeHeadDim == 0 }

    package init(
        hiddenSize: Int,
        numHeads: Int,
        kvCompressRank: Int,
        qkNopeHeadDim: Int,
        qkRopeHeadDim: Int = 0,
        vHeadDim: Int
    ) {
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.kvCompressRank = kvCompressRank
        self.coarseRank = max(1, kvCompressRank / 2)
        self.qkNopeHeadDim = qkNopeHeadDim
        self.qkRopeHeadDim = qkRopeHeadDim
        self.vHeadDim = vHeadDim
        self.mode = .csa
        self.topK = nil
        self.localWindow = 64
        self.chunkSize = 16
        self.phaseAlignedCoarse = true
        self.useLatentNorm = true
        self.ropeTheta = 10_000.0
        self.ropeInterleave = false
        self.rmsNormEps = 1e-6
        self.maxPositionEmbeddings = 131_072
    }

    package func validated() throws(BasaltError) -> CSAHCAConfiguration {
        guard hiddenSize > 0, numHeads > 0, kvCompressRank > 0, coarseRank > 0 else {
            throw .modelConfigurationInvalid(
                path: "csa_hca",
                reason: "requires positive hiddenSize, numHeads, kvCompressRank, and coarseRank")
        }
        guard qkNopeHeadDim >= 0, qkRopeHeadDim >= 0, qkRopeHeadDim.isMultiple(of: 2), qkHeadDim > 0, vHeadDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "csa_hca",
                reason: "requires non-negative dims, even qkRopeHeadDim, and positive qkHeadDim/vHeadDim")
        }
        guard localWindow >= 0, chunkSize > 0 else {
            throw .modelConfigurationInvalid(
                path: "csa_hca",
                reason: "requires non-negative localWindow and positive chunkSize")
        }
        if let topK, topK <= 0 {
            throw .modelConfigurationInvalid(
                path: "csa_hca",
                reason: "topK must be positive when set")
        }
        return self
    }
}

package struct CSAHCAMemoryFootprint: Codable, Sendable, Equatable {
    package var uncompressedBytes: Int
    package var csaBytes: Int
    package var hcaBytes: Int
    package var csaCompressionRatio: Double
    package var hcaCompressionRatio: Double
    package var localTokens: Int
    package var coarseChunks: Int

    package static func estimate(
        config: CSAHCAConfiguration,
        seqLen: Int,
        numKVHeads: Int? = nil,
        bytesPerElement: Int = 2
    ) -> CSAHCAMemoryFootprint {
        let safeSeq = max(0, seqLen)
        let kvHeads = max(1, numKVHeads ?? config.numHeads)
        let elemBytes = max(1, bytesPerElement)
        let uncompressedPerTok = kvHeads * (config.qkHeadDim + config.vHeadDim) * elemBytes
        let uncompressed = safeSeq * uncompressedPerTok
        let csaPerTok = (config.kvCompressRank + config.qkRopeHeadDim) * elemBytes
        let csa = safeSeq * csaPerTok
        let coarseChunks = computeCoarseChunkCount(
            seqLen: safeSeq, localWindow: config.localWindow, chunkSize: config.chunkSize)
        let migratedTokens = coarseChunks * max(1, config.chunkSize)
        let localTokens = max(0, safeSeq - migratedTokens)
        let coarsePerChunk = (config.coarseRank + config.qkRopeHeadDim) * elemBytes
        let hca = localTokens * csaPerTok + coarseChunks * coarsePerChunk
        let denom = Double(max(1, uncompressed))
        return CSAHCAMemoryFootprint(
            uncompressedBytes: uncompressed,
            csaBytes: csa,
            hcaBytes: hca,
            csaCompressionRatio: safeSeq == 0 ? 1.0 : Double(csa) / denom,
            hcaCompressionRatio: safeSeq == 0 ? 1.0 : Double(hca) / denom,
            localTokens: localTokens,
            coarseChunks: coarseChunks)
    }

    private static func computeCoarseChunkCount(seqLen: Int, localWindow: Int, chunkSize: Int) -> Int {
        let chunk = max(1, chunkSize)
        let window = max(0, localWindow)
        guard seqLen > window else { return 0 }
        return (seqLen - window) / chunk
    }
}

package struct CSAHCACacheState: Codable, Sendable, Equatable {
    package var mode: CSAHCAMode
    package var localWindow: Int
    package var chunkSize: Int
    package var totalTokens: Int
    package var localTokens: Int
    package var coarseChunks: Int
    package var coarseChunkEnds: [Int]

    package var evictedToCoarseTokens: Int { totalTokens - localTokens }

    package init(mode: CSAHCAMode, localWindow: Int, chunkSize: Int) {
        self.mode = mode
        self.localWindow = max(0, localWindow)
        self.chunkSize = max(1, chunkSize)
        self.totalTokens = 0
        self.localTokens = 0
        self.coarseChunks = 0
        self.coarseChunkEnds = []
    }

    package static func reduce(
        _ state: CSAHCACacheState,
        event: CSAHCACacheEvent
    ) -> CSAHCACacheState {
        var next = state
        switch event {
        case .append(let tokens):
            let added = max(0, tokens)
            next.totalTokens += added
            next.localTokens += added
            if next.mode == .hca, next.localTokens > next.localWindow {
                let overflow = next.localTokens - next.localWindow
                let newChunks = overflow / next.chunkSize
                if newChunks > 0 {
                    let baseEnd = next.coarseChunkEnds.last ?? -1
                    for idx in 1 ... newChunks {
                        next.coarseChunkEnds.append(baseEnd + idx * next.chunkSize)
                    }
                    next.coarseChunks += newChunks
                    next.localTokens -= newChunks * next.chunkSize
                }
            }
        case .trimLocal(let tokens):
            let removable = min(max(0, tokens), next.localTokens)
            next.localTokens -= removable
            next.totalTokens -= removable
        case .reset:
            next.totalTokens = 0
            next.localTokens = 0
            next.coarseChunks = 0
            next.coarseChunkEnds = []
        }
        return next
    }
}

package enum CSAHCACacheEvent: Sendable, Equatable {
    case append(tokens: Int)
    case trimLocal(tokens: Int)
    case reset
}
