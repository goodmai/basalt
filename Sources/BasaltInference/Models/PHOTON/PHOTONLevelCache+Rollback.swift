import Foundation
import MLX
import MLXLMCommon

package struct PHOTONLevelCacheSnapshot {
    package let encoderLayers: Int
    package let decoderLayers: Int
    package let chunkFactor: Int
    package let maxDecoderSpan: Int
    package let offset: Int
    package let encoderReleased: Bool
    package let slots: [MLXArray?]
}

package struct PHOTONCacheSnapshot {
    package let levels: [PHOTONLevelCacheSnapshot]

    package init(levels: [PHOTONLevelCacheSnapshot]) {
        self.levels = levels
    }

    package var tokenOffset: Int {
        levels.first?.offset ?? 0
    }
}

extension PHOTONLevelCache {
    package func captureSnapshot() -> PHOTONLevelCacheSnapshot {
        PHOTONLevelCacheSnapshot(
            encoderLayers: encoderLayers,
            decoderLayers: decoderLayers,
            chunkFactor: chunkFactor,
            maxDecoderSpan: maxDecoderSpan,
            offset: offset,
            encoderReleased: encoderReleased,
            slots: slots.map { $0.map { contiguous($0) } }
        )
    }

    package func restore(from snapshot: PHOTONLevelCacheSnapshot) {
        guard snapshot.encoderLayers == encoderLayers,
              snapshot.decoderLayers == decoderLayers,
              snapshot.slots.count == slots.count
        else {
            return
        }
        slots = snapshot.slots
        offset = snapshot.offset
        encoderReleased = snapshot.encoderReleased
    }

    package func trimEncoderKV(to positions: Int) {
        let clamped = max(0, positions)
        for layerIdx in 0 ..< encoderLayers {
            let kSlot = layerIdx
            let vSlot = kSlot + encoderLayers
            if clamped == 0 {
                self[kSlot] = nil
                self[vSlot] = nil
                continue
            }
            if let k = self[kSlot], k.dim(2) > clamped {
                self[kSlot] = k[0..., 0..., ..<clamped, 0...]
            }
            if let v = self[vSlot], v.dim(2) > clamped {
                self[vSlot] = v[0..., 0..., ..<clamped, 0...]
            }
        }
    }

    package func trimSlotBuffer(at slotOffset: Int, to count: Int) {
        let slot = extraBase + slotOffset
        if count <= 0 {
            self[slot] = nil
            return
        }
        if let existing = self[slot], existing.dim(1) > count {
            self[slot] = existing[0..., ..<count, 0...]
        }
    }

    package func canTrimExact(toTokenOffset targetOffset: Int, cumulativePreviousFactor: Int = 1) -> Bool {
        let currentOffset = offset
        let target = max(0, targetOffset)
        guard target < currentOffset else { return true }
        if target == 0 { return true }
        let factor = max(1, chunkFactor)
        let prevCum = max(1, cumulativePreviousFactor)
        let cumFactor = prevCum * factor
        let sameChunk = (target / cumFactor) == (currentOffset / cumFactor)
        return sameChunk && ((target / prevCum) == (currentOffset / prevCum) || prevCum == 1)
    }

    @discardableResult
    package func trim(toTokenOffset targetOffset: Int, cumulativePreviousFactor: Int = 1) -> Bool {
        let currentOffset = offset
        let target = max(0, targetOffset)
        guard target < currentOffset else { return true }
        if target == 0 {
            slots = Array(repeating: nil, count: slots.count)
            offset = 0
            encoderReleased = false
            return true
        }
        let factor = max(1, chunkFactor)
        let prevCum = max(1, cumulativePreviousFactor)
        let cumFactor = prevCum * factor
        let condLen = max(0, maxDecoderSpan - factor)
        let prevUnitsCurrent = currentOffset / prevCum
        let prevUnitsTarget = target / prevCum
        let selfUnitsCurrent = currentOffset / cumFactor
        let selfUnitsTarget = target / cumFactor
        let subUnitsTarget = prevUnitsTarget % factor
        let sameChunk = selfUnitsTarget == selfUnitsCurrent
        if !encoderReleased {
            let bosOffset = max(0, encoderKVPositions - selfUnitsCurrent)
            trimEncoderKV(to: bosOffset + selfUnitsTarget)
        }
        trimDecoderAndBuffers(
            sameChunk: sameChunk,
            condLen: condLen,
            subUnitsTarget: subUnitsTarget,
            selfUnitsTarget: selfUnitsTarget
        )
        offset = target
        return sameChunk && (prevUnitsTarget == prevUnitsCurrent || prevCum == 1)
    }

    private func trimDecoderAndBuffers(
        sameChunk: Bool,
        condLen: Int,
        subUnitsTarget: Int,
        selfUnitsTarget: Int
    ) {
        if sameChunk {
            trimDecoderKV(to: condLen + subUnitsTarget)
            trimSlotBuffer(at: ExtraSlot.encoderChunkBuffer, to: subUnitsTarget)
            trimSlotBuffer(at: ExtraSlot.decoderReconstructionBuffer, to: subUnitsTarget)
            return
        }
        resetDecoder()
        self[extraBase + ExtraSlot.encoderChunkBuffer] = nil
        self[extraBase + ExtraSlot.decoderReconstructionBuffer] = nil
        if selfUnitsTarget == 0 {
            activeLatent = nil
            lastDecoderOutput = nil
            lastEncoderOutput = nil
        }
    }
}

extension Array where Element == PHOTONLevelCache {
    package func captureSnapshot() -> PHOTONCacheSnapshot {
        PHOTONCacheSnapshot(levels: map { $0.captureSnapshot() })
    }

    package func restore(from snapshot: PHOTONCacheSnapshot) {
        guard count == snapshot.levels.count else { return }
        for (cache, levelSnapshot) in zip(self, snapshot.levels) {
            cache.restore(from: levelSnapshot)
        }
    }

    @discardableResult
    package func trim(toTokenOffset targetOffset: Int) -> Bool {
        guard !isEmpty else { return true }
        var prevCum = 1
        for cache in self {
            if !cache.canTrimExact(toTokenOffset: targetOffset, cumulativePreviousFactor: prevCum) {
                return false
            }
            prevCum *= Swift.max(1, cache.chunkFactor)
        }
        prevCum = 1
        var allExact = true
        for cache in self {
            if !cache.trim(toTokenOffset: targetOffset, cumulativePreviousFactor: prevCum) {
                allExact = false
            }
            prevCum *= Swift.max(1, cache.chunkFactor)
        }
        return allExact
    }
}

extension Array where Element == any KVCache {
    package var photonLevelCaches: [PHOTONLevelCache]? {
        let typed = compactMap { $0 as? PHOTONLevelCache }
        return typed.count == count && !typed.isEmpty ? typed : nil
    }

    package func capturePHOTONSnapshot() -> PHOTONCacheSnapshot? {
        photonLevelCaches?.captureSnapshot()
    }

    package func restorePHOTONSnapshot(_ snapshot: PHOTONCacheSnapshot) {
        photonLevelCaches?.restore(from: snapshot)
    }

    @discardableResult
    package func trimPHOTONCaches(toTokenOffset targetOffset: Int) -> Bool {
        photonLevelCaches?.trim(toTokenOffset: targetOffset) ?? false
    }
}
