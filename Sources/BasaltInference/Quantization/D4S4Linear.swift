import BasaltCore
import MLX
import MLXNN

struct D4S4Storage {
    let codes: MLXArray
    let rowScales: MLXArray
    let indices: MLXArray
    let ladder: MLXArray
    let table: MLXArray
    let hadamardFactors: MLXArray?

    init(
        codes: MLXArray,
        rowScales: MLXArray,
        indices: MLXArray,
        ladder: MLXArray,
        table: MLXArray,
        hadamardFactors: MLXArray? = nil
    ) {
        self.codes = codes
        self.rowScales = rowScales
        self.indices = indices
        self.ladder = ladder
        self.table = table
        self.hadamardFactors = hadamardFactors
    }

    var shape: (Int, Int) { (codes.dim(0), codes.dim(1) * D4S4Constants.valuesPerCode) }

    var isValid: Bool {
        guard codes.ndim == 2, codes.dtype == .uint8, codes.dim(0) > 0,
              codes.dim(1) > 0, codes.dim(1) <= Int(Int32.max) / D4S4Constants.valuesPerCode,
              codes.dim(1).isMultiple(of: D4S4Constants.columnsPerLadderIndexByte / D4S4Constants.valuesPerCode) else {
            return false
        }
        let (rows, cols) = shape
        if let hadamardFactors {
            let validDType = NF4Metal.dtypes.contains(hadamardFactors.dtype)
                || hadamardFactors.dtype == .int8
                || hadamardFactors.dtype == .int32
            guard hadamardFactors.shape == [cols], validDType else { return false }
        }
        return rowScales.shape == [rows] && rowScales.dtype == .float32
            && indices.shape == [rows, cols / D4S4Constants.columnsPerLadderIndexByte] && indices.dtype == .uint8
            && ladder.shape == [D4S4Constants.ladderSize] && ladder.dtype == .float16
            && table.shape == [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode] && table.dtype == .int8
    }

    func values(rows: MLXArray? = nil, dtype: DType) -> MLXArray {
        let selected = rows.map { codes[$0] } ?? codes
        let leading = Array(selected.shape.dropLast())
        let columns = shape.1
        guard selected.size > 0 else { return MLXArray.zeros(leading + [columns], dtype: dtype) }
        let bytes = (rows.map { indices[$0] } ?? indices).asType(.int32)
        let factors = rows.map { rowScales[$0] } ?? rowScales
        let groups = columns / D4S4Constants.columnsPerLadderScale
        let unpacked = stacked([bytes & 15, bytes >> 4], axis: -1).reshaped(leading + [groups])
        let scales = factors.expandedDimensions(axis: -1) * ladder.take(unpacked).asType(.float32)
        let vectors = table[selected.asType(.int32)].asType(.float32)
        let blocks = vectors.reshaped(leading + [groups, D4S4Constants.columnsPerLadderScale])
        let unrotated = (blocks * scales.expandedDimensions(axis: -1)).reshaped(leading + [columns])
        if let hadamardFactors {
            return FusedKroneckerRHT.blockHadamardInverse(
                unrotated, signs: hadamardFactors, blockSize: D4S4Constants.hadamardBlockSize
            ).asType(dtype)
        }
        return unrotated.asType(dtype)
    }

    func project(_ x: MLXArray, training: Bool) -> MLXArray {
        if let hadamardFactors {
            if !training, Device.defaultDevice() == .gpu,
               x.ndim > 0, x.size > 0, NF4Metal.dtypes.contains(x.dtype), isValid {
                let rotated = FusedKroneckerRHT.blockHadamardForward(
                    x.asType(.float32), signs: hadamardFactors, blockSize: D4S4Constants.hadamardBlockSize)
                if let result = D4S4Metal.project(rotated, storage: self) {
                    return result.asType(x.dtype)
                }
            }
            return matmul(x.asType(.float32), values(dtype: .float32).T).asType(x.dtype)
        }
        if !training, Device.defaultDevice() == .gpu, let result = D4S4Metal.project(x, storage: self) {
            return result
        }
        return matmul(x, values(dtype: x.dtype).T)
    }
}

final class D4S4Linear: Linear {
    @ParameterInfo(key: "row_scales") var rowScales: MLXArray
    @ParameterInfo(key: "ladder_indices") var indices: MLXArray
    @ParameterInfo var ladder: MLXArray
    @ParameterInfo var table: MLXArray
    @ParameterInfo(key: "output_hadamard_factors") var hadamardFactors: MLXArray?

    override var shape: (Int, Int) { storage.shape }

    var storage: D4S4Storage {
        D4S4Storage(
            codes: weight, rowScales: rowScales, indices: indices,
            ladder: ladder, table: table, hadamardFactors: hadamardFactors)
    }

    init(_ data: D4S4Storage, bias: MLXArray?) {
        self._rowScales.wrappedValue = data.rowScales
        self._indices.wrappedValue = data.indices
        self._ladder.wrappedValue = data.ladder
        self._table.wrappedValue = data.table
        self._hadamardFactors.wrappedValue = data.hadamardFactors
        super.init(weight: data.codes, bias: bias)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let result = storage.project(x, training: training)
        guard let bias else { return result }
        return result + bias
    }
}

final class D4S4Embedding: Embedding {
    @ParameterInfo(key: "row_scales") var rowScales: MLXArray
    @ParameterInfo(key: "ladder_indices") var indices: MLXArray
    @ParameterInfo var ladder: MLXArray
    @ParameterInfo var table: MLXArray
    @ParameterInfo(key: "output_hadamard_factors") var hadamardFactors: MLXArray?
    let dtype: DType

    override var shape: (Int, Int) { storage.shape }

    var storage: D4S4Storage {
        D4S4Storage(
            codes: weight, rowScales: rowScales, indices: indices,
            ladder: ladder, table: table, hadamardFactors: hadamardFactors)
    }

    init(_ data: D4S4Storage, dtype: DType) {
        self._rowScales.wrappedValue = data.rowScales
        self._indices.wrappedValue = data.indices
        self._ladder.wrappedValue = data.ladder
        self._table.wrappedValue = data.table
        self._hadamardFactors.wrappedValue = data.hadamardFactors
        self.dtype = dtype
        super.init(weight: data.codes)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        storage.values(rows: x, dtype: dtype)
    }

    override func asLinear(_ x: MLXArray) -> MLXArray {
        storage.project(x, training: training)
    }
}
