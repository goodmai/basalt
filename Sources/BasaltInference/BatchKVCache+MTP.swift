import MLX
import MLXLMCommon

extension BatchKVCache {
    func rollbackRejectedSlot(rowIndex: Int, count: Int = 1) {
        pendingRestore = nil
        guard count > 0,
              let keys,
              let values,
              rowIndex >= 0,
              rowIndex < leftPadding.count,
              offset > count, count <= offset - leftPadding[rowIndex] else {
            return
        }
        let batchCount = keys.dim(0)
        var rebuiltKeys: [MLXArray] = []
        var rebuiltValues: [MLXArray] = []
        rebuiltKeys.reserveCapacity(batchCount)
        rebuiltValues.reserveCapacity(batchCount)
        for idx in 0 ..< batchCount {
            let kRow = keys[idx ..< idx + 1, 0..., ..<offset, 0...]
            let vRow = values[idx ..< idx + 1, 0..., ..<offset, 0...]
            if idx == rowIndex {
                let keepLen = offset - count
                let kPad = MLXArray.zeros([1, kRow.dim(1), count, kRow.dim(3)], dtype: kRow.dtype)
                let vPad = MLXArray.zeros([1, vRow.dim(1), count, vRow.dim(3)], dtype: vRow.dtype)
                rebuiltKeys.append(concatenated([kPad, kRow[.ellipsis, ..<keepLen, 0...]], axis: 2))
                rebuiltValues.append(concatenated([vPad, vRow[.ellipsis, ..<keepLen, 0...]], axis: 2))
                leftPadding[idx] += count
            } else {
                rebuiltKeys.append(kRow)
                rebuiltValues.append(vRow)
            }
        }
        self.keys = concatenated(rebuiltKeys, axis: 0)
        self.values = concatenated(rebuiltValues, axis: 0)
    }
}
