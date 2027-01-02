import Foundation
import MLX

struct CSAHCASnapshot {
    let localLatent: MLXArray?
    let localKPe: MLXArray?
    let coarseLatent: MLXArray?
    let coarseKPe: MLXArray?
    let stateMachine: CSAHCACacheState
}

struct CSAHCAPendingRestore {
    let previous: CSAHCASnapshot
    let arrays: [MLXArray]
}

enum CSAHCASnapshotParser {
    private struct ParsedMeta {
        let mode: CSAHCAMode
        let total: Int
        let local: Int
        let coarse: Int
        let flags: [Bool]
    }

    static func parseSnapshot(
        arrays: [MLXArray],
        meta: [String],
        config: CSAHCAConfiguration
    ) -> CSAHCASnapshot? {
        guard hasValidConfigWidths(config),
              let parsed = parseMeta(meta, config: config),
              arrays.count == parsed.flags.count(where: { $0 })
        else { return nil }
        var slots = [MLXArray?](repeating: nil, count: 4)
        var cursor = 0
        for idx in 0 ..< 4 where parsed.flags[idx] {
            slots[idx] = arrays[cursor]
            cursor += 1
        }
        guard validateSlots(slots, local: parsed.local, coarse: parsed.coarse, config: config) else { return nil }
        let chunkSize = max(1, config.chunkSize)
        var next = CSAHCACacheState(mode: parsed.mode, localWindow: config.localWindow, chunkSize: chunkSize)
        next.totalTokens = parsed.total
        next.localTokens = parsed.local
        next.coarseChunks = parsed.coarse
        next.coarseChunkEnds = parsed.coarse > 0 ? (1 ... parsed.coarse).map { $0 * chunkSize - 1 } : []
        return CSAHCASnapshot(
            localLatent: slots[0],
            localKPe: slots[1],
            coarseLatent: slots[2],
            coarseKPe: slots[3],
            stateMachine: next
        )
    }

    static func parseLegacy(arrays: [MLXArray], config: CSAHCAConfiguration) -> CSAHCASnapshot? {
        guard hasValidConfigWidths(config) else { return nil }
        let chunkSize = max(1, config.chunkSize)
        let fresh = CSAHCACacheState(mode: config.mode, localWindow: config.localWindow, chunkSize: chunkSize)
        if arrays.isEmpty {
            return CSAHCASnapshot(localLatent: nil, localKPe: nil, coarseLatent: nil, coarseKPe: nil, stateMachine: fresh)
        }
        guard arrays.count == 1 || arrays.count == 2 || arrays.count == 4,
              isValid4D(arrays[0], expectedWidth: config.kvCompressRank)
        else { return nil }
        let localLat = arrays[0]
        let (batch, local) = (localLat.dim(0), localLat.dim(2))
        if arrays.count == 1 {
            guard config.isNoPE else { return nil }
            return makeLegacySnapshot(local: localLat, localPe: nil, coarse: nil, coarsePe: nil, config: config)
        }
        guard !config.isNoPE,
              isValid4D(arrays[1], expectedBatch: batch, expectedSeq: local, expectedWidth: config.qkRopeHeadDim)
        else { return nil }
        if arrays.count == 2 {
            return makeLegacySnapshot(local: localLat, localPe: arrays[1], coarse: nil, coarsePe: nil, config: config)
        }
        guard config.mode == .hca,
              isValid4D(arrays[2], expectedBatch: batch, expectedWidth: config.coarseRank)
        else { return nil }
        let coarse = arrays[2].dim(2)
        guard isValid4D(arrays[3], expectedBatch: batch, expectedSeq: coarse, expectedWidth: config.qkRopeHeadDim) else {
            return nil
        }
        return makeLegacySnapshot(local: localLat, localPe: arrays[1], coarse: arrays[2], coarsePe: arrays[3], config: config)
    }

    private static func hasValidConfigWidths(_ config: CSAHCAConfiguration) -> Bool {
        config.kvCompressRank > 0 && config.qkRopeHeadDim >= 0 && (config.mode == .csa || config.coarseRank > 0)
    }

    private static func makeLegacySnapshot(
        local: MLXArray,
        localPe: MLXArray?,
        coarse: MLXArray?,
        coarsePe: MLXArray?,
        config: CSAHCAConfiguration
    ) -> CSAHCASnapshot? {
        let chunkSize = max(1, config.chunkSize)
        let localTokens = local.dim(2)
        let coarseChunks = coarse?.dim(2) ?? 0
        let (evicted, mulOverflow) = coarseChunks.multipliedReportingOverflow(by: chunkSize)
        guard !mulOverflow else { return nil }
        let (totalTokens, addOverflow) = localTokens.addingReportingOverflow(evicted)
        guard !addOverflow, totalTokens <= Int(Int32.max) else { return nil }
        var state = CSAHCACacheState(mode: config.mode, localWindow: config.localWindow, chunkSize: chunkSize)
        state.totalTokens = totalTokens
        state.localTokens = localTokens
        state.coarseChunks = coarseChunks
        state.coarseChunkEnds = coarseChunks > 0 ? (1 ... coarseChunks).map { $0 * chunkSize - 1 } : []
        return CSAHCASnapshot(
            localLatent: local, localKPe: localPe, coarseLatent: coarse, coarseKPe: coarsePe, stateMachine: state
        )
    }

    private static func parseMeta(_ meta: [String], config: CSAHCAConfiguration) -> ParsedMeta? {
        guard meta.count == 4 || meta.count == 8,
              let mode = CSAHCAMode(rawValue: meta[0]), mode == config.mode,
              let total = Int(meta[1]), let local = Int(meta[2]), let coarse = Int(meta[3]),
              total >= 0, local >= 0, coarse >= 0, total <= Int(Int32.max),
              mode == .hca || coarse == 0
        else { return nil }
        let chunkSize = max(1, config.chunkSize)
        let (evicted, mulOverflow) = coarse.multipliedReportingOverflow(by: chunkSize)
        guard !mulOverflow else { return nil }
        let (expectedTotal, addOverflow) = local.addingReportingOverflow(evicted)
        guard !addOverflow, total == expectedTotal else { return nil }
        let expectedFlags = [local > 0, local > 0 && !config.isNoPE, coarse > 0, coarse > 0 && !config.isNoPE]
        guard let flags = parseFlags(meta: meta, defaultFlags: expectedFlags), flags == expectedFlags else {
            return nil
        }
        return ParsedMeta(mode: mode, total: total, local: local, coarse: coarse, flags: flags)
    }

    private static func parseFlags(meta: [String], defaultFlags: [Bool]) -> [Bool]? {
        if meta.count == 4 { return defaultFlags }
        var flags: [Bool] = []
        flags.reserveCapacity(4)
        for idx in 4 ..< 8 {
            if meta[idx] == "1" {
                flags.append(true)
            } else if meta[idx] == "0" {
                flags.append(false)
            } else {
                return nil
            }
        }
        return flags
    }

    private static func validateSlots(
        _ slots: [MLXArray?],
        local: Int,
        coarse: Int,
        config: CSAHCAConfiguration
    ) -> Bool {
        var batch: Int?
        if let localLat = slots[0] {
            guard isValid4D(localLat, expectedSeq: local, expectedWidth: config.kvCompressRank) else { return false }
            batch = localLat.dim(0)
        } else if local != 0 {
            return false
        }
        if let localPe = slots[1],
           !isValid4D(localPe, expectedBatch: batch, expectedSeq: local, expectedWidth: config.qkRopeHeadDim)
        {
            return false
        }
        if let coarseLat = slots[2] {
            guard isValid4D(coarseLat, expectedBatch: batch, expectedSeq: coarse, expectedWidth: config.coarseRank) else {
                return false
            }
            batch = coarseLat.dim(0)
        } else if coarse != 0 {
            return false
        }
        if let coarsePe = slots[3],
           !isValid4D(coarsePe, expectedBatch: batch, expectedSeq: coarse, expectedWidth: config.qkRopeHeadDim)
        {
            return false
        }
        return true
    }

    private static func isValid4D(
        _ array: MLXArray,
        expectedBatch: Int? = nil,
        expectedSeq: Int? = nil,
        expectedWidth: Int
    ) -> Bool {
        guard array.ndim == 4, expectedWidth > 0 else { return false }
        guard array.dim(0) > 0, array.dim(1) == 1, array.dim(2) > 0, array.dim(3) == expectedWidth else {
            return false
        }
        if let expectedBatch, array.dim(0) != expectedBatch { return false }
        if let expectedSeq, array.dim(2) != expectedSeq { return false }
        return true
    }
}
