import Foundation
import MLX

private struct DFlashSlidingCompactRequest {
    let layer: Int
    let oldK: MLXArray
    let oldV: MLXArray
    let prefixLen: Int
    let keys: MLXArray
    let values: MLXArray
    let base: Int
}

extension DFlashRingKVCache {
    public func writeLinearRows(layer: Int, keys: MLXArray, values: MLXArray, startPos: Int) {
        guard layer >= 0, layer < layerCount else { return }
        let count = keys.dim(2)
        guard count > 0 else { return }
        let isFull = fullAttentionLayers.contains(layer)
        if !isFull, count > ringSize {
            let skip = count - ringSize
            writeLinearRows(
                layer: layer,
                keys: keys[0..., 0..., skip..., 0...],
                values: values[0..., 0..., skip..., 0...],
                startPos: startPos + skip
            )
            return
        }
        if linearKeysBuf[layer] != nil, linearValuesBuf[layer] != nil {
            if appendIntoExistingLinear(layer: layer, keys: keys, values: values, startPos: startPos, isFull: isFull) {
                return
            }
            if isFull {
                allocateFreshLinear(layer: layer, keys: keys, values: values, startPos: startPos, isFull: true)
                return
            }
            flushLayerToRing(layer)
        } else if isFull || (startPos >= floor && (offset == 0 || startPos == floor)) {
            allocateFreshLinear(layer: layer, keys: keys, values: values, startPos: startPos, isFull: isFull)
            return
        }
        writeSlotRowsToRing(
            layer: layer,
            keys: keys[0].transposed(1, 0, 2),
            values: values[0].transposed(1, 0, 2),
            startPos: startPos
        )
    }

    private func allocateFreshLinear(
        layer: Int,
        keys: MLXArray,
        values: MLXArray,
        startPos: Int,
        isFull: Bool
    ) {
        let count = keys.dim(2)
        let cap = alignedLinearCapacity(needed: count + Self.tailReserve, isFull: isFull)
        let kBuf = MLXArray.zeros([1, kvHeads, cap, headDim], dtype: keys.dtype)
        let vBuf = MLXArray.zeros([1, kvHeads, cap, headDim], dtype: values.dtype)
        kBuf[0..., 0..., 0 ..< count, 0...] = keys
        vBuf[0..., 0..., 0 ..< count, 0...] = values
        linearStarts[layer] = startPos
        linearLengths[layer] = count
        linearKeysBuf[layer] = kBuf
        linearValuesBuf[layer] = vBuf
    }

    private func appendIntoExistingLinear(
        layer: Int,
        keys: MLXArray,
        values: MLXArray,
        startPos: Int,
        isFull: Bool
    ) -> Bool {
        let base = linearStarts[layer]
        let curLen = linearLengths[layer]
        guard startPos >= base, startPos <= base + curLen else { return false }
        guard var kBuf = linearKeysBuf[layer], var vBuf = linearValuesBuf[layer] else { return false }
        linearKeysBuf[layer] = nil
        linearValuesBuf[layer] = nil
        let prefixLen = startPos - base
        let count = keys.dim(2)
        let newLen = prefixLen + count
        if !isFull, newLen > ringSize + Self.growthStep {
            compactSlidingLinear(DFlashSlidingCompactRequest(
                layer: layer, oldK: kBuf, oldV: vBuf, prefixLen: prefixLen,
                keys: keys, values: values, base: base
            ))
            return true
        }
        let neededCap = newLen + Self.tailReserve
        if neededCap > kBuf.dim(2) || kBuf.dtype != keys.dtype || vBuf.dtype != values.dtype {
            let cap = alignedLinearCapacity(needed: neededCap, isFull: isFull)
            let grownK = MLXArray.zeros([1, kvHeads, cap, headDim], dtype: keys.dtype)
            let grownV = MLXArray.zeros([1, kvHeads, cap, headDim], dtype: values.dtype)
            if prefixLen > 0 {
                let prevK = kBuf[0..., 0..., 0 ..< prefixLen, 0...]
                let prevV = vBuf[0..., 0..., 0 ..< prefixLen, 0...]
                grownK[0..., 0..., 0 ..< prefixLen, 0...] = prevK.dtype == keys.dtype ? prevK : prevK.asType(keys.dtype)
                grownV[0..., 0..., 0 ..< prefixLen, 0...] = prevV.dtype == values.dtype ? prevV : prevV.asType(values.dtype)
            }
            kBuf = grownK
            vBuf = grownV
        }
        kBuf[0..., 0..., prefixLen ..< newLen, 0...] = keys
        vBuf[0..., 0..., prefixLen ..< newLen, 0...] = values
        linearLengths[layer] = newLen
        linearKeysBuf[layer] = kBuf
        linearValuesBuf[layer] = vBuf
        return true
    }

    private func compactSlidingLinear(_ req: DFlashSlidingCompactRequest) {
        let count = req.keys.dim(2)
        let drop = (req.prefixLen + count) - ringSize
        let keepPrefix = max(0, req.prefixLen - drop)
        let cap = ringSize + Self.growthStep + Self.tailReserve
        let freshK = MLXArray.zeros([1, kvHeads, cap, headDim], dtype: req.keys.dtype)
        let freshV = MLXArray.zeros([1, kvHeads, cap, headDim], dtype: req.values.dtype)
        if keepPrefix > 0 {
            let pk = req.oldK[0..., 0..., drop ..< req.prefixLen, 0...]
            let pv = req.oldV[0..., 0..., drop ..< req.prefixLen, 0...]
            freshK[0..., 0..., 0 ..< keepPrefix, 0...] = pk.dtype == req.keys.dtype ? pk : pk.asType(req.keys.dtype)
            freshV[0..., 0..., 0 ..< keepPrefix, 0...] = pv.dtype == req.values.dtype ? pv : pv.asType(req.values.dtype)
        }
        let keySkip = max(0, drop - req.prefixLen)
        let written = count - keySkip
        if written > 0 {
            freshK[0..., 0..., keepPrefix ..< (keepPrefix + written), 0...] = req.keys[0..., 0..., keySkip..., 0...]
            freshV[0..., 0..., keepPrefix ..< (keepPrefix + written), 0...] = req.values[0..., 0..., keySkip..., 0...]
        }
        linearStarts[req.layer] = req.base + drop
        linearLengths[req.layer] = keepPrefix + written
        linearKeysBuf[req.layer] = freshK
        linearValuesBuf[req.layer] = freshV
    }

    private func alignedLinearCapacity(needed: Int, isFull: Bool) -> Int {
        let step = Self.growthStep
        let safeNeeded = max(1, min(needed, Int.max - step))
        let aligned = ((safeNeeded + step - 1) / step) * step
        guard !isFull else { return aligned }
        let ringCap = min(ringSize, Self.maxRingSize) + step + Self.tailReserve
        return max(safeNeeded, min(aligned, ringCap))
    }
}

extension DFlashRingKVCache {
    func prepareForLineageRebuild(compactRowLog: MLXArray, floor newFloor: Int) {
        clearFastLinearState()
        keysRingStorage = nil
        valuesRingStorage = nil
        compactRowLogStorage = compactRowLog
        floor = max(0, newFloor)
        offset = max(0, newFloor)
    }

    func encodedFullStarts() -> String {
        guard !fullAttentionLayers.isEmpty else { return "" }
        return fullAttentionLayers.sorted().map { "\($0)=\(linearStarts[$0])" }.joined(separator: ",")
    }

    func applyEncodedFullStarts(_ raw: String) {
        var parsed: [Int: Int] = [:]
        for part in raw.split(separator: ",") {
            let kv = part.split(separator: "=", maxSplits: 1)
            if kv.count == 2, let layer = Int(kv[0]), let start = Int(kv[1]),
               layer >= 0, layer < layerCount, start >= 0
            {
                parsed[layer] = start
                if fullAttentionLayers.contains(layer), linearKeysBuf[layer] != nil {
                    linearStarts[layer] = start
                }
            }
        }
        pendingFullStarts = parsed
    }

    func serializeStateArrays() -> [MLXArray] {
        for idx in 0 ..< layerCount where !fullAttentionLayers.contains(idx) {
            flushLayerToRing(idx)
        }
        flushRowLogToRing()
        var keysOut: [MLXArray] = []
        var valsOut: [MLXArray] = []
        keysOut.reserveCapacity(layerCount)
        valsOut.reserveCapacity(layerCount)
        for idx in 0 ..< layerCount {
            if fullAttentionLayers.contains(idx),
               let bufK = linearKeysBuf[idx], let bufV = linearValuesBuf[idx]
            {
                let len = linearLengths[idx]
                if len > 0 {
                    keysOut.append(contiguous(bufK[0, 0..., 0 ..< len, 0...].transposed(1, 0, 2)))
                    valsOut.append(contiguous(bufV[0, 0..., 0 ..< len, 0...].transposed(1, 0, 2)))
                } else {
                    keysOut.append(MLXArray.zeros([0, kvHeads, headDim], dtype: bufK.dtype))
                    valsOut.append(MLXArray.zeros([0, kvHeads, headDim], dtype: bufV.dtype))
                }
            } else {
                keysOut.append(ensureKeysRing()[idx])
                valsOut.append(ensureValuesRing()[idx])
            }
        }
        return keysOut + valsOut + [ensureCompactRowLog()]
    }

    func restoreStateArrays(_ arrays: [MLXArray]) {
        guard arrays.count >= layerCount * 2 + 1 else { return }
        clearFastLinearState()
        compactRowLogStorage = arrays[2 * layerCount]
        if fullAttentionLayers.isEmpty {
            keysRingStorage = Array(arrays[0 ..< layerCount])
            valuesRingStorage = Array(arrays[layerCount ..< (2 * layerCount)])
            return
        }
        var kRing: [MLXArray] = []
        var vRing: [MLXArray] = []
        let hasSliding = fullAttentionLayers.count < layerCount
        if hasSliding {
            kRing.reserveCapacity(layerCount)
            vRing.reserveCapacity(layerCount)
        }
        for idx in 0 ..< layerCount {
            let kArr = arrays[idx]
            let vArr = arrays[layerCount + idx]
            if fullAttentionLayers.contains(idx) {
                let startPos = pendingFullStarts[idx] ?? 0
                let len = kArr.ndim == 3 ? kArr.dim(0) : 0
                if len > 0 {
                    let k4 = kArr.transposed(1, 0, 2).expandedDimensions(axis: 0)
                    let v4 = vArr.transposed(1, 0, 2).expandedDimensions(axis: 0)
                    allocateFreshLinear(layer: idx, keys: k4, values: v4, startPos: startPos, isFull: true)
                } else {
                    linearStarts[idx] = startPos
                    linearLengths[idx] = 0
                }
                if hasSliding {
                    kRing.append(MLXArray.zeros([ringSize, kvHeads, headDim], dtype: .float32))
                    vRing.append(MLXArray.zeros([ringSize, kvHeads, headDim], dtype: .float32))
                }
            } else {
                kRing.append(kArr)
                vRing.append(vArr)
            }
        }
        keysRingStorage = hasSliding ? kRing : nil
        valuesRingStorage = hasSliding ? vRing : nil
    }
}

extension DFlashRingKVCache {
    public func readWindowedKV(
        layer: Int,
        anchorPos: Int,
        floorOverride: Int? = nil
    ) -> (keys: MLXArray, values: MLXArray) {
        guard layer >= 0, layer < layerCount else {
            return (
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float32),
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float32)
            )
        }
        let lo = lowerBound(layer: layer, anchorPos: anchorPos, floorOverride: floorOverride)
        let nctx = max(0, anchorPos - lo)
        guard nctx > 0 else {
            return (
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float32),
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float32)
            )
        }
        if let bufK = linearKeysBuf[layer], let bufV = linearValuesBuf[layer] {
            let base = linearStarts[layer]
            let end = base + linearLengths[layer]
            if lo >= base, anchorPos <= end {
                return (
                    bufK[0..., 0..., (lo - base) ..< (anchorPos - base), 0...],
                    bufV[0..., 0..., (lo - base) ..< (anchorPos - base), 0...]
                )
            }
            if fullAttentionLayers.contains(layer) {
                let clampedLo = max(base, min(lo, end))
                let clampedHi = max(clampedLo, min(anchorPos, end))
                return (
                    bufK[0..., 0..., (clampedLo - base) ..< (clampedHi - base), 0...],
                    bufV[0..., 0..., (clampedLo - base) ..< (clampedHi - base), 0...]
                )
            }
            flushLayerToRing(layer)
        }
        let kRing = ensureKeysRing()
        let vRing = ensureValuesRing()
        let posArray = MLXArray((lo ..< anchorPos).map { Int32($0) })
        let kFlat = DFlash2MetalKernels.gatherRingRows(log: kRing[layer], positions: posArray, ringSize: ringSize)
            ?? kRing[layer].take(MLXArray((lo ..< anchorPos).map { Int32($0 % ringSize) }), axis: 0)
        let vFlat = DFlash2MetalKernels.gatherRingRows(log: vRing[layer], positions: posArray, ringSize: ringSize)
            ?? vRing[layer].take(MLXArray((lo ..< anchorPos).map { Int32($0 % ringSize) }), axis: 0)
        let kRows = kFlat.reshaped(nctx, kvHeads, headDim)
        let vRows = vFlat.reshaped(nctx, kvHeads, headDim)
        return (
            kRows.transposed(1, 0, 2).expandedDimensions(axis: 0),
            vRows.transposed(1, 0, 2).expandedDimensions(axis: 0)
        )
    }

    package func readWindowedKVWithBlock(
        layer: Int,
        anchorPos: Int,
        kBlk: MLXArray,
        vBlk: MLXArray,
        floorOverride: Int? = nil
    ) -> (keys: MLXArray, values: MLXArray, ctxLen: Int) {
        guard layer >= 0, layer < layerCount else { return (kBlk, vBlk, 0) }
        let lo = lowerBound(layer: layer, anchorPos: anchorPos, floorOverride: floorOverride)
        let nctx = max(0, anchorPos - lo)
        guard nctx > 0 else { return (kBlk, vBlk, 0) }
        let blockLen = kBlk.dim(2)
        if let curK = linearKeysBuf[layer], let curV = linearValuesBuf[layer] {
            let base = linearStarts[layer]
            let len = linearLengths[layer]
            if lo >= base, anchorPos == base + len,
               len + blockLen <= curK.dim(2),
               curK.dtype == kBlk.dtype, curV.dtype == vBlk.dtype
            {
                let kBuf = curK
                let vBuf = curV
                linearKeysBuf[layer] = nil
                linearValuesBuf[layer] = nil
                kBuf[0..., 0..., len ..< (len + blockLen), 0...] = kBlk
                vBuf[0..., 0..., len ..< (len + blockLen), 0...] = vBlk
                linearKeysBuf[layer] = kBuf
                linearValuesBuf[layer] = vBuf
                let ctxStart = lo - base
                return (
                    kBuf[0..., 0..., ctxStart ..< (len + blockLen), 0...],
                    vBuf[0..., 0..., ctxStart ..< (len + blockLen), 0...],
                    nctx
                )
            }
        }
        let (kCtx, vCtx) = readWindowedKV(layer: layer, anchorPos: anchorPos, floorOverride: floorOverride)
        let kCtxCast = kCtx.dtype == kBlk.dtype ? kCtx : kCtx.asType(kBlk.dtype)
        let vCtxCast = vCtx.dtype == vBlk.dtype ? vCtx : vCtx.asType(vBlk.dtype)
        return (
            concatenated([kCtxCast, kBlk], axis: 2),
            concatenated([vCtxCast, vBlk], axis: 2),
            kCtx.dim(2)
        )
    }
}
