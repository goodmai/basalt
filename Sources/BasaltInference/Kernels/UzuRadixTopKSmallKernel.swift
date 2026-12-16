import BasaltCore
import Foundation
import MLX

public struct UzuTopKResult {
    public let indices: MLXArray
    public let values: MLXArray

    public init(indices: MLXArray, values: MLXArray) {
        self.indices = indices
        self.values = values
    }
}

public enum UzuRadixTopKSmallKernel {
    public static let maxK = 512
    public static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_uzu_radix_top_k_small",
        inputNames: ["input", "input_ids", "meta"],
        outputNames: ["output_ids", "output_values"],
        source: UzuRadixTopKSmallMSL.source,
        header: UzuRadixTopKSmallMSL.header,
        ensureRowContiguous: true
    )

    public static func topK(
        _ input: MLXArray,
        k: Int,
        sorted: Bool = true,
        useMetal: Bool = true
    ) throws(BasaltError) -> UzuTopKResult {
        guard input.ndim >= 1 else {
            throw .inferenceError("UzuRadixTopKSmallKernel requires at least 1D input")
        }
        let columns = input.dim(-1)
        let rows = columns > 0 ? input.size / columns : 0
        let leading = Array(input.shape.dropLast())
        guard k > 0, k <= columns else {
            throw .inferenceError("UzuRadixTopKSmallKernel invalid k=\(k) for columns=\(columns)")
        }
        guard rows > 0 else {
            let emptyShape = leading + [k]
            return UzuTopKResult(
                indices: MLXArray.zeros(emptyShape, type: Int32.self),
                values: MLXArray.zeros(emptyShape, dtype: input.dtype)
            )
        }
        if useMetal,
           Device.defaultDevice() == .gpu,
           k <= maxK,
           supportedDTypes.contains(input.dtype) {
            let flat = contiguous(input.reshaped(rows, columns))
            let res = dispatchMetal(flat, rows: rows, columns: columns, k: k, sorted: sorted)
            return UzuTopKResult(
                indices: res.indices.reshaped(leading + [k]),
                values: res.values.reshaped(leading + [k])
            )
        }
        return referenceTopK(input, k: k, sorted: sorted)
    }

    public static func referenceTopK(
        _ input: MLXArray,
        k: Int,
        sorted: Bool = true
    ) -> UzuTopKResult {
        let columns = input.dim(-1)
        let rows = input.size / columns
        let leading = Array(input.shape.dropLast())
        let flat = input.reshaped(rows, columns)
        let neg = -flat.asType(.float32)
        let rawIndices: MLXArray
        if sorted {
            rawIndices = argSort(neg, axis: -1)[0..., ..<k].asType(.int32)
        } else {
            rawIndices = argPartition(neg, kth: k - 1, axis: -1)[0..., ..<k].asType(.int32)
        }
        let rawValues = takeAlong(flat, rawIndices, axis: -1)
        return UzuTopKResult(
            indices: rawIndices.reshaped(leading + [k]),
            values: rawValues.reshaped(leading + [k])
        )
    }

    private struct PassConfig {
        let rows: Int
        let columns: Int
        let k: Int
        let slices: Int
        let passes: Int
        let sorted: Bool
        let mapIDs: Bool
        let multiSlice: Bool
    }

    private static func dispatchMetal(
        _ input: MLXArray,
        rows: Int,
        columns: Int,
        k: Int,
        sorted: Bool
    ) -> UzuTopKResult {
        let slices = max(1, min(16, columns / max(1, 2 * k)))
        let passes = input.dtype == .float32 ? 4 : 2
        if slices < 5 {
            return runPass(
                input: input,
                inputIDs: nil,
                config: PassConfig(
                    rows: rows, columns: columns, k: k, slices: 1,
                    passes: passes, sorted: sorted, mapIDs: false, multiSlice: false
                )
            )
        }
        let sliceOut = runPass(
            input: input,
            inputIDs: nil,
            config: PassConfig(
                rows: rows, columns: columns, k: k, slices: slices,
                passes: passes, sorted: false, mapIDs: false, multiSlice: true
            )
        )
        let mergedValues = sliceOut.values.reshaped(rows, slices * k)
        let mergedIDs = sliceOut.indices.asType(.uint32).reshaped(rows, slices * k)
        return runPass(
            input: mergedValues,
            inputIDs: mergedIDs,
            config: PassConfig(
                rows: rows, columns: slices * k, k: k, slices: 1,
                passes: passes, sorted: sorted, mapIDs: true, multiSlice: false
            )
        )
    }

    private static func padMin8U32(_ array: MLXArray?) -> MLXArray {
        guard let array else { return MLXArray.zeros([8], type: UInt32.self) }
        let flat = contiguous(array.dtype == .uint32 ? array : array.asType(.uint32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: UInt32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func runPass(
        input: MLXArray,
        inputIDs: MLXArray?,
        config: PassConfig
    ) -> UzuTopKResult {
        let outRows = config.multiSlice ? config.rows * config.slices : config.rows
        let meta = MLXArray([
            UInt32(config.rows), UInt32(config.columns), UInt32(config.k), UInt32(config.slices),
            0, 0, 0, 0,
        ])
        let idsArg = padMin8U32(inputIDs)
        let outputs = kernel(
            [input, idsArg, meta],
            template: [
                ("T", input.dtype),
                ("PASSES", config.passes),
                ("SORTED", config.sorted),
                ("MAP_IDS", config.mapIDs),
                ("MULTI_SLICE", config.multiSlice),
            ],
            grid: (512 * config.slices, config.rows, 1),
            threadGroup: (512, 1, 1),
            outputShapes: [[outRows, config.k], [outRows, config.k]],
            outputDTypes: [.int32, input.dtype]
        )
        return UzuTopKResult(indices: outputs[0], values: outputs[1])
    }
}
