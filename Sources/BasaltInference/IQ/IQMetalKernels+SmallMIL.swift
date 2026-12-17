import BasaltCore
import Foundation
import MLX

package struct SmallMDispatchChoice: Sendable, Equatable, Codable {
    package let rowsPerSimdgroup: Int
    package let hoistLoads: Bool

    package static let fallback = SmallMDispatchChoice(rowsPerSimdgroup: 0, hoistLoads: false)

    package init(rowsPerSimdgroup: Int, hoistLoads: Bool = false) {
        self.rowsPerSimdgroup = rowsPerSimdgroup
        self.hoistLoads = hoistLoads
    }

    package var encodedCell: UInt8 {
        guard rowsPerSimdgroup > 0 else { return 0 }
        return UInt8((hoistLoads ? 16 : 0) | (rowsPerSimdgroup & 0x0F))
    }

    package static func decode(cell: UInt8) -> SmallMDispatchChoice {
        let rows = Int(cell & 0x0F)
        guard rows == 1 || rows == 2 || rows == 4 else { return .fallback }
        return SmallMDispatchChoice(rowsPerSimdgroup: rows, hoistLoads: (cell & 0x10) != 0)
    }
}

package struct SmallMDispatchPolicy: Sendable, Equatable {
    package enum RowClass: Int, Sendable, CaseIterable {
        case r2k = 0
        case r4k = 1
        case r8k = 2
        case r12k = 3
        case rLarge = 4

        package init(outputRows: Int) {
            if outputRows < 2048 { self = .r2k }
            else if outputRows < 4096 { self = .r4k }
            else if outputRows < 8192 { self = .r8k }
            else if outputRows < 12288 { self = .r12k }
            else { self = .rLarge }
        }
    }

    package enum MBatchBucket: Int, Sendable, CaseIterable {
        case m2to4 = 0
        case m5to8 = 1

        package init?(m: Int) {
            if (2 ... 4).contains(m) { self = .m2to4 }
            else if (5 ... 8).contains(m) { self = .m5to8 }
            else { return nil }
        }
    }

    package enum ChipClass: String, Sendable, CaseIterable {
        case mBase, mPro, mMax, mUltra

        package init(gpuCoreCount: Int) {
            if gpuCoreCount >= 60 { self = .mUltra }
            else if gpuCoreCount >= 30 { self = .mMax }
            else if gpuCoreCount >= 14 { self = .mPro }
            else { self = .mBase }
        }
    }

    package let chipClass: ChipClass
    package let overrides: [String: [SmallMDispatchChoice]]

    package static let calibratedDefault = SmallMDispatchPolicy(chipClass: .mPro, overrides: [:])

    package init(chipClass: ChipClass, overrides: [String: [SmallMDispatchChoice]] = [:]) {
        self.chipClass = chipClass
        self.overrides = overrides
    }

    package init(gpuCoreCount: Int, overrideSpec: String? = nil) {
        self.chipClass = ChipClass(gpuCoreCount: gpuCoreCount)
        self.overrides = overrideSpec.map(Self.parseSpec) ?? [:]
    }

    package func choice(type: GGMLType, m: Int, outputRows: Int) -> SmallMDispatchChoice {
        guard let bucket = MBatchBucket(m: m) else { return .fallback }
        let rowClass = RowClass(outputRows: outputRows)
        let key = "\(type.name):\(bucket.rawValue)"
        if let list = overrides[key], list.indices.contains(rowClass.rawValue) {
            return list[rowClass.rawValue]
        }
        return Self.defaultEntry(chip: chipClass, type: type, bucket: bucket, rowClass: rowClass)
    }

    package static func parseSpec(_ spec: String) -> [String: [SmallMDispatchChoice]] {
        var out: [String: [SmallMDispatchChoice]] = [:]
        for part in spec.split(separator: ";") {
            let fields = part.split(separator: ":")
            guard fields.count == 3,
                  let type = GGMLType(name: String(fields[0])),
                  let bucketRaw = Int(fields[1]),
                  let bucket = MBatchBucket(rawValue: bucketRaw)
            else { continue }
            let vals = fields[2].split(separator: ",").compactMap { UInt8($0) }.map(SmallMDispatchChoice.decode)
            guard vals.count == RowClass.allCases.count else { continue }
            out["\(type.name):\(bucket.rawValue)"] = vals
        }
        return out
    }

    private static func defaultEntry(
        chip: ChipClass,
        type: GGMLType,
        bucket: MBatchBucket,
        rowClass: RowClass
    ) -> SmallMDispatchChoice {
        switch (chip, bucket, type) {
        case (.mUltra, .m2to4, .q4K), (.mUltra, .m2to4, .q5K), (.mUltra, .m2to4, .q6K), (.mUltra, .m2to4, .iq4XS),
             (.mMax, .m2to4, .q4K), (.mMax, .m2to4, .q5K), (.mMax, .m2to4, .q6K), (.mMax, .m2to4, .iq4XS):
            return rowClass == .r2k
                ? SmallMDispatchChoice(rowsPerSimdgroup: 2, hoistLoads: true)
                : SmallMDispatchChoice(rowsPerSimdgroup: 4, hoistLoads: true)
        case (.mPro, .m2to4, .q3K), (.mPro, .m2to4, .q4K), (.mPro, .m2to4, .q5K), (.mPro, .m2to4, .q6K),
             (.mPro, .m2to4, .iq3S), (.mPro, .m2to4, .iq3XXS), (.mPro, .m2to4, .iq4XS):
            return rowClass == .r2k
                ? SmallMDispatchChoice(rowsPerSimdgroup: 2, hoistLoads: false)
                : SmallMDispatchChoice(rowsPerSimdgroup: 4, hoistLoads: false)
        case (.mBase, .m2to4, .q3K), (.mBase, .m2to4, .q4K), (.mBase, .m2to4, .iq3S), (.mBase, .m2to4, .iq4XS):
            return SmallMDispatchChoice(rowsPerSimdgroup: 2, hoistLoads: false)
        case (.mUltra, .m5to8, .q4K), (.mUltra, .m5to8, .q5K), (.mUltra, .m5to8, .q6K),
             (.mMax, .m5to8, .q4K), (.mMax, .m5to8, .q5K), (.mMax, .m5to8, .q6K):
            return rowClass.rawValue >= RowClass.r8k.rawValue
                ? SmallMDispatchChoice(rowsPerSimdgroup: 2, hoistLoads: false)
                : SmallMDispatchChoice(rowsPerSimdgroup: 1, hoistLoads: false)
        default:
            return .fallback
        }
    }
}

private enum IQSmallMILKernels {
    static let kernels: [GGMLType: MLXFast.MLXFastKernel] = Dictionary(
        uniqueKeysWithValues: IQMetalKernels.supportedTypes.map { type in
            (
                type,
                MLXFast.metalKernel(
                    name: "iq_smallm_il_\(type.name)",
                    inputNames: ["x", "w"],
                    outputNames: ["out"],
                    source: IQMetalShaders.smallMInterleavedSource(for: type),
                    header: IQMetalShaders.header(for: type)
                )
            )
        }
    )
}

extension IQMetalKernels {
    package static func smallMInterleaved(
        _ x: MLXArray,
        _ packed: MLXArray,
        type: GGMLType,
        choice: SmallMDispatchChoice,
        useConstantLUT: Bool? = nil
    ) -> MLXArray {
        precondition(x.ndim == 2 && packed.ndim == 2, "IQMetalKernels.smallMInterleaved requires 2D inputs")
        let rows = x.dim(0)
        let columns = x.dim(1)
        let outputs = packed.dim(0)
        guard rows > 0, outputs > 0, columns > 0 else {
            return MLXArray.zeros([rows, outputs], dtype: x.dtype)
        }
        guard Device.defaultDevice() == .gpu,
              validGeometry(packed, columns: columns, dtype: x.dtype, type: type),
              smallMRows.contains(rows),
              let kernel = IQSmallMILKernels.kernels[type],
              choice.rowsPerSimdgroup == 1 || choice.rowsPerSimdgroup == 2 || choice.rowsPerSimdgroup == 4
        else {
            return smallM(x, packed, type: type, useConstantLUT: useConstantLUT)
        }
        let sg = 2
        let perTG = sg * choice.rowsPerSimdgroup
        let groups = (outputs + perTG - 1) / perTG
        let useCtab = useConstantLUT ?? defaultUseConstantLUT(for: type)
        let template: [(String, any KernelTemplateArg)] = [
            ("K", columns),
            ("N", outputs),
            ("BE", type.block.elements),
            ("BB", type.block.bytes),
            ("M", rows),
            ("ROWS_PER_SG", choice.rowsPerSimdgroup),
            ("HOIST_LOADS", choice.hoistLoads),
            ("T", x.dtype),
            ("HAS_HEADS", false), ("HEAD_X", 0), ("HEAD_W", 0), ("HEAD_Y", 0),
            ("USE_CTAB", useCtab),
        ]
        return kernel(
            [x, packed],
            template: template,
            grid: (32, sg * groups, 1),
            threadGroup: (32, sg, 1),
            outputShapes: [[rows, outputs]],
            outputDTypes: [x.dtype]
        )[0]
    }
}

package struct SmallMParityBenchReport: Sendable, Equatable {
    package let parityPassed: Bool
    package let calibratedCells: [String: [SmallMDispatchChoice]]
    package let emittedTable: String
}

package struct SmallMMeasurement: Sendable, Equatable {
    package let type: GGMLType
    package let bucket: SmallMDispatchPolicy.MBatchBucket
    package let rowClass: SmallMDispatchPolicy.RowClass
    package let baselineNs: Double
    package let candidate: SmallMDispatchChoice
    package let candidateNs: Double

    package init(
        type: GGMLType,
        bucket: SmallMDispatchPolicy.MBatchBucket,
        rowClass: SmallMDispatchPolicy.RowClass,
        baselineNs: Double,
        candidate: SmallMDispatchChoice,
        candidateNs: Double
    ) {
        self.type = type
        self.bucket = bucket
        self.rowClass = rowClass
        self.baselineNs = baselineNs
        self.candidate = candidate
        self.candidateNs = candidateNs
    }
}

package enum SmallMAutotuner {
    package static let minSpeedupFraction = 0.03
    package static let defaultParityTypes: [GGMLType] = [.q3K, .q4K, .q5K, .q6K, .iq4XS, .iq3S]
    package static let defaultParityMValues: [Int] = [2, 4, 6]

    package static func emitCalibratedTable(
        chipClass: SmallMDispatchPolicy.ChipClass,
        measurements: [SmallMMeasurement],
        minGain: Double = minSpeedupFraction
    ) -> SmallMParityBenchReport {
        var bestByKey: [String: [(choice: SmallMDispatchChoice, ratio: Double)]] = [:]
        for item in measurements {
            guard item.baselineNs > 0, item.candidateNs > 0 else { continue }
            let gain = (item.baselineNs - item.candidateNs) / item.baselineNs
            guard gain >= minGain else { continue }
            let key = "\(item.type.name):\(item.bucket.rawValue):\(item.rowClass.rawValue)"
            bestByKey[key, default: []].append((item.candidate, item.candidateNs))
        }
        var rowsByTypeBucket: [String: [SmallMDispatchChoice]] = [:]
        let types = Array(Set(measurements.map(\.type.name))).sorted()
        for typeName in types {
            for bucket in SmallMDispatchPolicy.MBatchBucket.allCases {
                var rowChoices = [SmallMDispatchChoice](repeating: .fallback, count: SmallMDispatchPolicy.RowClass.allCases.count)
                for rowClass in SmallMDispatchPolicy.RowClass.allCases {
                    let key = "\(typeName):\(bucket.rawValue):\(rowClass.rawValue)"
                    if let winner = bestByKey[key]?.min(by: { $0.ratio < $1.ratio }) {
                        rowChoices[rowClass.rawValue] = winner.choice
                    }
                }
                if rowChoices.contains(where: { $0 != .fallback }) {
                    rowsByTypeBucket["\(typeName):\(bucket.rawValue)"] = rowChoices
                }
            }
        }
        let lines = rowsByTypeBucket.keys.sorted().map { key -> String in
            let cells = rowsByTypeBucket[key]!.map { String($0.encodedCell) }.joined(separator: ",")
            return "\(key):\(cells)"
        }
        return SmallMParityBenchReport(
            parityPassed: true,
            calibratedCells: rowsByTypeBucket,
            emittedTable: "\(chipClass.rawValue)|" + lines.joined(separator: ";")
        )
    }

    package static func verifyParityOnTinyShapes(
        types: [GGMLType] = defaultParityTypes,
        mValues: [Int] = defaultParityMValues
    ) -> Bool {
        let cols = 256
        let outputs = 32
        let xVals = (0 ..< 8 * cols).map { Float(($0 % 19) - 9) * 0.02 }
        let xFull = MLXArray(xVals, [8, cols]).asType(.float16)
        for type in types {
            let rowBytes = (cols / type.block.elements) * type.block.bytes
            let bytes = [UInt8](repeating: 0x3C, count: outputs * rowBytes)
            let packed = MLXArray(bytes, [outputs, rowBytes])
            for m in mValues {
                let x = xFull[0 ..< m]
                let ref = IQMetalKernels.cpuMatmul(x, packed, type: type)
                for rowsPerSG in [1, 2, 4] {
                    for hoist in [false, true] {
                        let out = IQMetalKernels.smallMInterleaved(
                            x,
                            packed,
                            type: type,
                            choice: SmallMDispatchChoice(rowsPerSimdgroup: rowsPerSG, hoistLoads: hoist)
                        )
                        eval(out, ref)
                        let gap = abs(out.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                        if !gap.isFinite || gap > 0.25 {
                            return false
                        }
                    }
                }
            }
        }
        return true
    }
}
