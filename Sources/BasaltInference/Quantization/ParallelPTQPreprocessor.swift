import BasaltCore
import Foundation

struct PTQHostTiles: Sendable {
    private struct Result: Sendable {
        let start: Int
        let values: [Float]
    }

    private let weights: [Float]
    private let rows: Int
    private let cols: Int
    private let recipe: QuantizationRecipe
    private let params: PTQGroupParams
    private let byColumns: Bool
    private let width: Int
    private let count: Int
    let parallelism: Int

    init(weights: [Float], rows: Int, cols: Int, recipe: QuantizationRecipe, params: PTQGroupParams) throws(BasaltError) {
        let (size, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard rows > 0, cols > 0, !overflow, size == weights.count, recipe.isPTQRecipe else {
            throw .modelConfigurationInvalid(path: "ptq", reason: "Invalid PTQ recipe or host matrix")
        }
        self.weights = weights
        self.rows = rows
        self.cols = cols
        self.recipe = recipe
        self.params = params
        let block = PTQWeightPreprocessor.spinQuantBlockDim(cols: cols)
        byColumns = recipe == .spinQuant && block > 1
        width = byColumns ? block : min(rows, max(1, 32_768 / cols))
        let extent = byColumns ? cols : rows
        count = (extent - 1) / width + 1
        let tileSize = width * (byColumns ? rows : cols)
        let memoryBound = max(1, 8_388_608 / tileSize)
        parallelism = min(count, 8, max(1, ProcessInfo.processInfo.activeProcessorCount), memoryBound)
    }

    func run() async throws -> [Float] {
        try Task.checkCancellation()
        if count == 1 { return try solve(0).values }
        return try await withThrowingTaskGroup(of: Result.self) { group in
            var output = [Float](repeating: 0, count: weights.count)
            for index in 0 ..< count {
                if index >= parallelism, let result = try await group.next() {
                    store(result, into: &output)
                }
                try Task.checkCancellation()
                group.addTask { try solve(index) }
            }
            for try await result in group {
                try Task.checkCancellation()
                store(result, into: &output)
            }
            return output
        }
    }

    private func solve(_ index: Int) throws -> Result {
        try Task.checkCancellation()
        let start = index * width
        let height = byColumns ? rows : min(width, rows - start)
        let values = byColumns ? columns(start) : rowSlice(start, count: height)
        let processed = try PTQWeightPreprocessor.process(
            values, rows: height, cols: byColumns ? width : cols, recipe: recipe, params: params)
        try Task.checkCancellation()
        return Result(start: start, values: processed)
    }

    private func columns(_ start: Int) -> [Float] {
        if width == cols { return weights }
        var values: [Float] = []
        values.reserveCapacity(rows * width)
        for row in 0 ..< rows {
            let offset = row * cols + start
            values.append(contentsOf: weights[offset ..< offset + width])
        }
        return values
    }

    private func rowSlice(_ start: Int, count: Int) -> [Float] {
        if count == rows { return weights }
        return Array(weights[start * cols ..< (start + count) * cols])
    }

    private func store(_ result: Result, into output: inout [Float]) {
        if byColumns {
            for row in 0 ..< rows {
                let offset = row * cols + result.start
                let base = row * width
                output.replaceSubrange(offset ..< offset + width, with: result.values[base ..< base + width])
            }
        } else {
            let offset = result.start * cols
            output.replaceSubrange(offset ..< offset + result.values.count, with: result.values)
        }
    }
}
