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
    package var engramMaxOrder: Int? = nil
    package var engramHistoryCapacity: Int? = nil
    package var engramOffset: Int? = nil
    package var engramTrailingTokens: MLXArray? = nil
    package var scbPolicyState = PHOTONSCBCachePolicyState()
}

package struct PHOTONCacheSnapshot {
    package let levels: [PHOTONLevelCacheSnapshot]

    package init(levels: [PHOTONLevelCacheSnapshot]) {
        self.levels = levels
    }

    package var tokenOffset: Int {
        levels.first?.offset ?? 0
    }

    package func canTrimExact(toTokenOffset targetOffset: Int) -> Bool {
        guard !levels.isEmpty else { return true }
        var prevCum = 1
        for level in levels {
            if !PHOTONLevelCache.canTrimExact(
                from: level.offset,
                to: targetOffset,
                chunkFactor: level.chunkFactor,
                cumulativePreviousFactor: prevCum
            ) {
                return false
            }
            if let maxOrder = level.engramMaxOrder, let engramOffset = level.engramOffset {
                let target = max(0, targetOffset)
                if target > 0 && target != engramOffset {
                    guard target < engramOffset else { return false }
                    let required = min(target, max(0, maxOrder - 1))
                    if required > 0 {
                        let available = (level.engramTrailingTokens?.dim(1) ?? 0) - (engramOffset - target)
                        guard available >= required else { return false }
                    }
                }
            }
            prevCum *= Swift.max(1, level.chunkFactor)
        }
        return true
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
            slots: slots.map { $0.map { contiguous($0) } },
            engramMaxOrder: engramStepCache?.maxOrder,
            engramHistoryCapacity: engramStepCache?.historyCapacity,
            engramOffset: engramStepCache?.offset,
            engramTrailingTokens: engramStepCache?.trailingTokens.map { contiguous($0) },
            scbPolicyState: scbPolicyState
        )
    }

    package func validatedEngramForRestore(from snapshot: PHOTONLevelCacheSnapshot) -> (ok: Bool, cache: PHOTONEngramStepCache?) {
        guard snapshot.encoderLayers == encoderLayers,
              snapshot.decoderLayers == decoderLayers,
              snapshot.chunkFactor == chunkFactor,
              snapshot.maxDecoderSpan == maxDecoderSpan,
              snapshot.slots.count == slots.count,
              snapshot.scbPolicyState.isValidForRestore,
              validCopyHistory(snapshot.slots, at: snapshot.offset),
              PHOTONEngramStepCache.isValidOffset(snapshot.offset)
        else {
            return (false, nil)
        }
        guard let maxOrder = snapshot.engramMaxOrder else {
            return (true, nil)
        }
        let engramOffset = snapshot.engramOffset ?? 0
        guard let validCap = PHOTONEngramStepCache.validatedHistoryCapacity(
                  maxOrder: maxOrder,
                  chunkFactor: chunkFactor,
                  explicit: snapshot.engramHistoryCapacity
              ),
              PHOTONEngramStepCache.isValidOffset(engramOffset),
              engramOffset == snapshot.offset,
              PHOTONEngramStepCache.isValidTrailingTokens(
                  snapshot.engramTrailingTokens,
                  offset: engramOffset,
                  maxOrder: maxOrder,
                  historyCapacity: validCap,
                  expectedBatch: snapshot.slots.compactMap { $0 }.first(where: { $0.ndim >= 2 })?.dim(0)
              )
        else {
            return (false, nil)
        }
        let ec = PHOTONEngramStepCache(maxOrder: maxOrder, historyCapacity: validCap)
        ec.state = snapshot.engramTrailingTokens.map { [$0] } ?? []
        ec.metaState = [String(engramOffset)]
        return (true, ec)
    }

    package func canRestore(from snapshot: PHOTONLevelCacheSnapshot) -> Bool {
        validatedEngramForRestore(from: snapshot).ok
    }

    package func restore(from snapshot: PHOTONLevelCacheSnapshot) {
        let prepared = validatedEngramForRestore(from: snapshot)
        guard prepared.ok else { return }
        resetPendingDeserialization()
        slots = snapshot.slots
        offset = snapshot.offset
        encoderReleased = snapshot.encoderReleased
        engramStepCache = prepared.cache
        scbPolicyState = snapshot.scbPolicyState
    }
}

extension PHOTONLevelCache {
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

    package static func canTrimExact(
        from currentOffset: Int,
        to targetOffset: Int,
        chunkFactor: Int,
        cumulativePreviousFactor: Int = 1
    ) -> Bool {
        if targetOffset > currentOffset { return false }
        let target = max(0, targetOffset)
        if target == currentOffset || target == 0 { return true }
        let factor = max(1, chunkFactor)
        let prevCum = max(1, cumulativePreviousFactor)
        let cumFactor = prevCum * factor
        let sameChunk = (target / cumFactor) == (currentOffset / cumFactor)
        return sameChunk && ((target / prevCum) == (currentOffset / prevCum) || prevCum == 1)
    }

    package func canTrimExact(toTokenOffset targetOffset: Int, cumulativePreviousFactor: Int = 1) -> Bool {
        guard Self.canTrimExact(
            from: offset,
            to: targetOffset,
            chunkFactor: chunkFactor,
            cumulativePreviousFactor: cumulativePreviousFactor
        ) else {
            return false
        }
        return engramStepCache?.canRewind(to: max(0, targetOffset)) ?? true
    }

    @discardableResult
    package func trim(toTokenOffset targetOffset: Int, cumulativePreviousFactor: Int = 1) -> Bool {
        guard canTrimExact(toTokenOffset: targetOffset, cumulativePreviousFactor: cumulativePreviousFactor) else {
            return false
        }
        let currentOffset = offset
        let target = max(0, targetOffset)
        if target == 0 {
            resetPendingDeserialization()
            slots = Array(repeating: nil, count: slots.count)
            offset = 0
            encoderReleased = false
            engramStepCache?.reset()
            scbPolicyState = PHOTONSCBCachePolicyState()
            return true
        }
        if target == currentOffset { return true }
        if let ec = engramStepCache, !ec.rewind(to: target) {
            return false
        }
        let factor = max(1, chunkFactor)
        let prevCum = max(1, cumulativePreviousFactor)
        let cumFactor = prevCum * factor
        let condLen = max(0, maxDecoderSpan - factor)
        let prevUnitsTarget = target / prevCum
        let selfUnitsCurrent = currentOffset / cumFactor
        let selfUnitsTarget = target / cumFactor
        let subUnitsTarget = prevUnitsTarget % factor
        if !encoderReleased {
            let bosOffset = max(0, encoderKVPositions - selfUnitsCurrent)
            trimEncoderKV(to: bosOffset + selfUnitsTarget)
        }
        trimDecoderKV(to: condLen + subUnitsTarget)
        trimSlotBuffer(at: ExtraSlot.encoderChunkBuffer, to: subUnitsTarget)
        trimSlotBuffer(at: ExtraSlot.decoderReconstructionBuffer, to: subUnitsTarget)
        let projSlot = extraBase + ExtraSlot.projectedHiddenBuffer
        if let existing = self[projSlot] {
            let expectedCurrent = Self.expectedProjectedHiddenCount(offset: currentOffset, chunkFactor: factor)
            let expectedTarget = Self.expectedProjectedHiddenCount(offset: target, chunkFactor: factor)
            let shapeOK = existing.ndim == 3 && existing.dtype.isFloatingPoint && existing.dim(1) == expectedCurrent
            let refOK = !shapeOK || lastDecoderOutput.map { $0.ndim != 3 || (existing.dim(0) == $0.dim(0) && existing.dim(2) == $0.dim(2)) } ?? true
            if prevCum == 1, shapeOK, refOK, expectedTarget > 0 {
                self[projSlot] = existing[0..., ..<expectedTarget, 0...]
            } else {
                self[projSlot] = nil
            }
        }
        if sparseCopyWidth != nil { trimSlotBuffer(at: ExtraSlot.count, to: target) }
        scbPolicyState.clampForTrim(to: target)
        offset = target
        return true
    }
}

extension Array where Element == PHOTONLevelCache {
    package func captureSnapshot() -> PHOTONCacheSnapshot {
        PHOTONCacheSnapshot(levels: map { $0.captureSnapshot() })
    }

    @discardableResult
    package func restore(from snapshot: PHOTONCacheSnapshot) -> Bool {
        guard count == snapshot.levels.count else { return false }
        if let expectedOffset = snapshot.levels.first?.offset,
           !snapshot.levels.allSatisfy({ $0.offset == expectedOffset })
        {
            return false
        }
        guard zip(self, snapshot.levels).allSatisfy({ $0.0.canRestore(from: $0.1) }) else {
            return false
        }
        for (cache, levelSnapshot) in zip(self, snapshot.levels) {
            cache.restore(from: levelSnapshot)
        }
        return true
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
        let backup = captureSnapshot()
        prevCum = 1
        for cache in self {
            if !cache.trim(toTokenOffset: targetOffset, cumulativePreviousFactor: prevCum) {
                restore(from: backup)
                return false
            }
            prevCum *= Swift.max(1, cache.chunkFactor)
        }
        return true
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

    @discardableResult
    package func restorePHOTONSnapshot(_ snapshot: PHOTONCacheSnapshot) -> Bool {
        photonLevelCaches?.restore(from: snapshot) ?? false
    }

    @discardableResult
    package func trimPHOTONCaches(toTokenOffset targetOffset: Int) -> Bool {
        photonLevelCaches?.trim(toTokenOffset: targetOffset) ?? false
    }
}
