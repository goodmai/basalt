import BasaltCore
import MLX

enum ScultaWeightTiles {
    static let name = "sculta_weight_tiles"
    private static let kernel = MLXFast.metalKernel(
        name: name, inputNames: ["weights", "dims"], outputNames: ["stats"],
        source: """
        ulong tile = thread_position_in_grid.x;
        if (tile >= ulong(dims[4])) return;
        ulong rows = dims[0], cols = dims[1], width = dims[2], side = dims[3];
        ulong y = (tile / width) * side;
        ulong x = (tile % width) * side;
        ulong endY = min(y + side, rows), endX = min(x + side, cols);
        float sum = 0.0f, sq = 0.0f;
        uint bad = 0;
        for (ulong r = y; r < endY; ++r) {
            for (ulong c = x; c < endX; ++c) {
                float v = weights[r * cols + c];
                uint magnitude = as_type<uint>(v) & 0x7fffffffu;
                bad |= uint(magnitude > as_type<uint>(1.0e15f));
                sum += v;
                sq = fma(v, v, sq);
            }
        }
        float n = float((endX - x) * (endY - y));
        stats[tile * 3] = sum / n;
        stats[tile * 3 + 1] = sqrt(sq / n);
        stats[tile * 3 + 2] = float(bad);
        """, ensureRowContiguous: true)

    static func reduce(_ input: MLXArray, window: WeightWindow) throws(BasaltError) -> WeightRelief {
        let rows = window.rows.count
        let cols = window.columns.count
        guard input.shape == [rows, cols] else {
            throw .invalidRequestStructure(details: "Weight window and input dimensions differ")
        }
        let weights = input.asType(.float32)
        let registry = NativeKernelStatusRegistry.shared
        guard Device.defaultDevice() == .gpu else {
            registry.recordKernelFallback(name, category: "sculta", reason: "cpu")
            return try cpu(weights.asArray(Float.self), window: window)
        }
        let count = window.height * window.width
        let dims = MLXArray([rows, cols, window.width, WeightWindow.tile, count].map(UInt32.init))
        let stats = kernel(
            [weights, dims], grid: (count, 1, 1), threadGroup: (min(count, 32), 1, 1),
            outputShapes: [[count, 3]], outputDTypes: [.float32])[0].asArray(Float.self)
        registry.recordKernelHit(name, category: "sculta")
        return try WeightRelief(window: window, reduction: stats)
    }

    private static func cpu(_ weights: [Float], window: WeightWindow) throws(BasaltError) -> WeightRelief {
        let side = WeightWindow.tile
        let cols = window.columns.count
        var output = [Float]()
        for y in stride(from: 0, to: window.rows.count, by: side) {
            for x in stride(from: 0, to: cols, by: side) {
                var sum: Float = 0
                var squares: Float = 0
                var n: Float = 0
                for r in y..<min(y + side, window.rows.count) {
                    for c in x..<min(x + side, cols) {
                        let value = weights[r * cols + c]
                        guard abs(value) <= 1e15 else {
                            throw .invalidRequestStructure(details: "Invalid or out-of-range weight")
                        }
                        sum += value
                        squares.addProduct(value, value)
                        n += 1
                    }
                }
                output += [sum / n, (squares / n).squareRoot(), 0]
            }
        }
        return try WeightRelief(window: window, reduction: output)
    }
}
