import Foundation

package struct WeightWindow: Sendable {
    package static let tile = 16
    package let rows: Range<Int>
    package let columns: Range<Int>

    package init(shape: [Int], row: Int, column: Int, grid: Int) throws(BasaltError) {
        guard shape.count == 2, (1...65_536).contains(shape[1]), (1...16).contains(grid),
              row >= 0, row < shape[0], column >= 0, column < shape[1] else {
            throw .invalidRequestStructure(details: "Expected a 2D tensor up to 65536 columns, in-range offsets and grid 1...16")
        }
        let side = grid * Self.tile
        rows = row..<(row + min(shape[0] - row, side))
        columns = column..<(column + min(shape[1] - column, side))
    }

    package var height: Int { (rows.count + Self.tile - 1) / Self.tile }
    package var width: Int { (columns.count + Self.tile - 1) / Self.tile }
}

package struct WeightRelief: Sendable {
    package struct Cell: Sendable {
        package let mean: Float
        package let rms: Float
    }

    package let window: WeightWindow
    package let cells: [Cell]

    package init(window: WeightWindow, reduction: [Float]) throws(BasaltError) {
        guard reduction.count == window.height * window.width * 3 else {
            throw .invalidRequestStructure(details: "Unexpected weight tile count")
        }
        self.window = window
        var cells = [Cell]()
        for index in stride(from: 0, to: reduction.count, by: 3) {
            let mean = reduction[index]
            let rms = reduction[index + 1]
            guard mean.isFinite, rms.isFinite, rms >= 0, reduction[index + 2] == 0 else {
                throw .invalidRequestStructure(details: "Invalid or out-of-range value in selected weight window")
            }
            cells.append(Cell(mean: mean, rms: rms))
        }
        self.cells = cells
    }

    package func render() -> String {
        let peak = cells.map(\.rms).max() ?? 0
        var result = "units(\"mm\")\n"
        result += "# rows \(window.rows), columns \(window.columns), tile \(WeightWindow.tile), peak RMS \(peak)\n"
        result += "# X column, Y row, Z RMS. Signed mean: teal positive, orange negative, grey zero.\n"
        for (index, cell) in cells.enumerated() {
            let ratio = peak > 0 ? Double(cell.rms) / Double(peak) : 0
            let height = 20 + Int((ratio * 1200).rounded())
            let x = index % window.width
            let y = index / window.width
            let material = Self.material(cell.mean)
            result += "r\(y)c\(x) = box(1.8,1.8,\(Double(height) / 100)) | move(\(x * 2),\(y * 2),\(Double(height) / 200)) | \(material)\n"
        }
        return result
    }

    private static func material(_ mean: Float) -> String {
        if mean < 0 { return "mat(\"negative\",color=(0.97,0.28,0.07))" }
        if mean > 0 { return "mat(\"positive\",color=(0.04,0.62,0.57))" }
        return "mat(\"zero\",color=(0.48,0.50,0.54))"
    }
}
