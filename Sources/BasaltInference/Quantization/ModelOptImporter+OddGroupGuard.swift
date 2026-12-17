import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package enum NVFP4OddGroupPolicy: String, Sendable, Equatable {
    case keepDense
    case refuse
}

package struct OddGroupFinding: Sendable, Equatable {
    package enum Reason: String, Sendable, Equatable {
        case colsNotMultipleOfGroupSize
        case oddGroupCount
        case scaleGroupMismatch
    }

    package let stem: String
    package let cols: Int
    package let groupCount: Int
    package let reason: Reason
}

package struct OddGroupAuditReport: Sendable, Equatable {
    package var findings: [OddGroupFinding] = []
    package var keptDenseStems: [String] = []
    package var isClean: Bool { findings.isEmpty }
    package var hasOddGroups: Bool { !findings.isEmpty }
}

extension ModelOptImporter {
    package static func unpackedColumnCount(for weight: MLXArray) -> Int {
        guard weight.ndim >= 1 else { return 0 }
        return switch weight.dtype {
        case .uint8: weight.dim(-1) * 2
        case .uint32: weight.dim(-1) * 8
        default: weight.dim(-1)
        }
    }

    package static func oddGroupFinding(
        stem: String,
        weight: MLXArray,
        scale: MLXArray,
        groupSize: Int = 16
    ) -> OddGroupFinding? {
        let cols = unpackedColumnCount(for: weight)
        let groups = scale.ndim >= 1 ? scale.dim(-1) : 0
        guard weight.ndim >= 2, cols > 0, cols.isMultiple(of: groupSize) else {
            return OddGroupFinding(stem: stem, cols: cols, groupCount: groups, reason: .colsNotMultipleOfGroupSize)
        }
        let expectedGroups = cols / groupSize
        guard groups == expectedGroups else {
            return OddGroupFinding(stem: stem, cols: cols, groupCount: groups, reason: .scaleGroupMismatch)
        }
        guard groups.isMultiple(of: 2) else {
            return OddGroupFinding(stem: stem, cols: cols, groupCount: groups, reason: .oddGroupCount)
        }
        return nil
    }

    package static func auditOddGroups(in arrays: [String: MLXArray], groupSize: Int = 16) -> OddGroupAuditReport {
        var report = OddGroupAuditReport()
        for key in arrays.keys.sorted() where key.hasSuffix(".weight") {
            let stem = String(key.dropLast(".weight".count))
            guard kind(stem: stem, in: arrays) == .nvfp4,
                  let weight = arrays[key],
                  let scale = try? resolveNVFP4Scale(stem: stem, in: arrays),
                  let finding = oddGroupFinding(stem: stem, weight: weight, scale: scale, groupSize: groupSize) else {
                continue
            }
            report.findings.append(finding)
        }
        return report
    }

    static func preferredDenseDType(in arrays: [String: MLXArray]) -> DType {
        for key in arrays.keys.sorted() where !isCompanion(key) {
            guard let array = arrays[key] else { continue }
            if array.dtype == .bfloat16 || array.dtype == .float16 || array.dtype == .float32 {
                return array.dtype
            }
        }
        return .bfloat16
    }

    static func dequantizeNVFP4Dense(
        stem: String,
        arrays: [String: MLXArray],
        groupSize: Int,
        dtype: DType
    ) throws(Refused) -> MLXArray {
        guard let weight = arrays[stem + ".weight"],
              let scale = try resolveNVFP4Scale(stem: stem, in: arrays),
              let scale2 = arrays[stem + ".weight_scale_2"],
              weight.ndim == 2,
              scale.ndim == 2,
              scale.dim(0) == weight.dim(0) else {
            throw Refused(description: "\(stem) has malformed NVFP4 tensors for dense fallback")
        }
        let cols = unpackedColumnCount(for: weight)
        let s2 = scale2.asType(.float32).reshaped([])
        if cols > 0, cols.isMultiple(of: groupSize), scale.dim(-1) == cols / groupSize {
            let packed = weight.dtype == .uint8 ? weight.view(dtype: .uint32) : weight
            guard packed.dtype == .uint32 else {
                throw Refused(description: "\(stem) has unsupported NVFP4 weight dtype \(weight.dtype)")
            }
            let deq = MLX.dequantized(packed, scales: scale.asType(.uint8), biases: nil, groupSize: groupSize, bits: 4, mode: .nvfp4, dtype: .float32)
            return (deq * s2).asType(dtype)
        }
        guard weight.dtype == .uint8, cols > 0, scale.dim(-1) * groupSize >= cols else {
            throw Refused(description: "\(stem) has malformed NVFP4 shape \(weight.shape) / scales \(scale.shape) for group_size \(groupSize)")
        }
        let raw = weight.asType(.uint32)
        let nibbles = stacked([raw & UInt32(0x0F), (raw >> UInt32(4)) & UInt32(0x0F)], axis: -1)
            .reshaped([weight.dim(0), cols])
        let fp4Table = MLXArray([Float(0), 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6])
        let vals = fp4Table.take(nibbles.asType(.int32), axis: 0)
        let expandedScales = repeated(fromFP8(scale.asType(.uint8), dtype: .float32), count: groupSize, axis: -1)[0..., ..<cols]
        return (vals * expandedScales * s2).asType(dtype)
    }

    func convertNVFP4(
        stem: String,
        arrays: [String: MLXArray],
        denseDType: DType,
        summary: inout Summary
    ) throws(Refused) -> [String: MLXArray] {
        guard let scale = try Self.resolveNVFP4Scale(stem: stem, in: arrays),
              let scale2 = arrays[stem + ".weight_scale_2"],
              let weight = arrays[stem + ".weight"] else {
            throw Refused(description: "\(stem) is missing NVFP4 weight or scale tensors")
        }
        if let finding = Self.oddGroupFinding(stem: stem, weight: weight, scale: scale, groupSize: groupSize) {
            return try handleOddGroupNVFP4(finding: finding, arrays: arrays, denseDType: denseDType, summary: &summary)
        }
        summary.nvfp4 += 1
        return Self.nvfp4(stem: stem, weight: weight, scale: scale, scale2: scale2)
    }

    func handleOddGroupNVFP4(
        finding: OddGroupFinding,
        arrays: [String: MLXArray],
        denseDType: DType,
        summary: inout Summary
    ) throws(Refused) -> [String: MLXArray] {
        switch oddGroupPolicy {
        case .refuse:
            throw Refused(
                description: "\(finding.stem) has unsafe NVFP4 dimensions (cols=\(finding.cols), groups=\(finding.groupCount), reason=\(finding.reason.rawValue)); refusing under strict odd-group policy (#782)"
            )
        case .keepDense:
            let dense = try Self.dequantizeNVFP4Dense(stem: finding.stem, arrays: arrays, groupSize: groupSize, dtype: denseDType)
            summary.plain += 1
            summary.oddGroupReport.findings.append(finding)
            summary.oddGroupReport.keptDenseStems.append(finding.stem)
            var out = [finding.stem + ".weight": dense]
            out[finding.stem + ".bias"] = arrays[finding.stem + ".bias"]
            return out
        }
    }

    static func keptDensePaths(summary: Summary, model: any LanguageModel) -> Set<String> {
        guard !summary.oddGroupReport.keptDenseStems.isEmpty else { return [] }
        let targets = switchTargets(model)
        var paths: Set<String> = []
        for stem in summary.oddGroupReport.keptDenseStems {
            if let expert = expertKey(stem),
               let layer = expert.prefix.firstMatch(of: /layers\.(\d+)\./)?.1,
               let target = targets["\(layer).\(expert.projection)"] {
                paths.insert(target)
            } else {
                paths.formUnion(MixedBits.loaderNames(stem))
            }
        }
        return paths
    }
}

package enum NVFP4PrefillPrecision: String, Sendable, CaseIterable, Codable, Equatable {
    case w4a8
    case w4a4
    case fp16

    package static func parse(_ raw: String?) -> NVFP4PrefillPrecision {
        guard let raw else { return .w4a8 }
        return NVFP4PrefillPrecision(rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()) ?? .w4a8
    }
}

extension ModelOptImporter {
    package static let minimumSafeFoldGlobalScale: Float = 1e-3
    package static let fp16NormalMin: Float = 6.103515625e-5

    package static func canSafelyFoldGlobalScale(_ globalScale: Float) -> Bool {
        globalScale.isFinite && abs(globalScale) > minimumSafeFoldGlobalScale
    }

    package static func guardCrossProjectionScaleFold(
        gateScale: Float,
        upScale: Float,
        downScale: Float,
        stem: String = "moe"
    ) throws(Refused) {
        for (name, scale) in [("s_gate", gateScale), ("s_up", upScale), ("s_down", downScale)] {
            guard canSafelyFoldGlobalScale(scale) else {
                throw Refused(description: "\(stem) \(name)=\(scale) falls below FP16-subnormal fold threshold \(minimumSafeFoldGlobalScale); keep per-projection scales")
            }
        }
    }

    package static func applyPerProjectionSwiGLU(
        gateOut: MLXArray,
        upOut: MLXArray,
        downProj: (MLXArray) -> MLXArray,
        gateScale: Float,
        upScale: Float,
        downScale: Float
    ) -> MLXArray {
        let g = gateOut.asType(.float32) * gateScale
        let u = upOut.asType(.float32) * upScale
        let h = (g * sigmoid(g)) * u
        return downProj(h).asType(.float32) * downScale
    }

    package static func encodeCSFScales(_ scales: MLXArray) throws(Refused) -> (fixed: MLXArray, exceptions: MLXArray) {
        guard scales.dtype == .uint8, scales.ndim == 2,
              scales.dim(0) > 0, scales.dim(0).isMultiple(of: 16),
              scales.dim(1) > 0, scales.dim(1).isMultiple(of: 2) else {
            throw Refused(description: "CSF encode requires uint8 [rows % 16 == 0, cols % 2 == 0]")
        }
        let rows = scales.dim(0)
        let cols = scales.dim(1)
        let clean = contiguous(scales)
        eval(clean)
        let vals = clean.asArray(UInt8.self)
        let slabs = rows / 16
        let halfCols = cols / 2
        let rowStride = 16 + cols * 8
        var fixedBytes = [UInt8](repeating: 0, count: slabs * rowStride)
        var excWords: [UInt32] = []
        for r in 0 ..< rows {
            let rowSlice = Array(vals[(r * cols) ..< ((r + 1) * cols)])
            let bestBase = bestCSFBase(for: rowSlice)
            let s = r / 16
            let rLocal = r % 16
            fixedBytes[s * rowStride + rLocal] = UInt8(bestBase)
            let packBase = s * rowStride + 16 + rLocal * halfCols
            for hc in 0 ..< halfCols {
                let c0 = Int(rowSlice[2 * hc]) - bestBase
                let c1 = Int(rowSlice[2 * hc + 1]) - bestBase
                let n0 = (0 ... 15).contains(c0) ? c0 : { excWords.append(UInt32((r * cols + 2 * hc) | (Int(rowSlice[2 * hc]) << 24))); return 0 }()
                let n1 = (0 ... 15).contains(c1) ? c1 : { excWords.append(UInt32((r * cols + 2 * hc + 1) | (Int(rowSlice[2 * hc + 1]) << 24))); return 0 }()
                fixedBytes[packBase + hc] = UInt8(n0 | (n1 << 4))
            }
        }
        return (MLXArray(fixedBytes, [slabs, rowStride]), MLXArray(excWords, [excWords.count]))
    }

    private static func bestCSFBase(for row: [UInt8]) -> Int {
        var lo = 255
        var hi = 0
        for v in row {
            lo = min(lo, Int(v))
            hi = max(hi, Int(v))
        }
        var best = (-1, 0)
        for b in lo ... min(hi, 240) {
            var count = 0
            for v in row where Int(v) >= b && Int(v) <= b + 15 { count += 1 }
            if count > best.0 { best = (count, b) }
        }
        return min(best.1, 240)
    }
}

package enum NVFP4PLETableCodec {
    package static let formatName = "nvfp4x16"
    package static let rowValues = 160
    package static let codeBytesPerRow = 80
    package static let scaleBytesPerRow = 10
    package static let rowBytes = 90
    package static let e2m1Table: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]

    package static func e4m3ToFloat(_ byte: UInt8) -> Float {
        let sign: Float = (byte & 0x80) != 0 ? -1.0 : 1.0
        let exp = Int((byte >> 3) & 0x0F)
        let man = Int(byte & 0x07)
        if exp == 15 && man == 7 { return .nan }
        let mag = exp == 0 ? Float(man) * powf(2.0, -9.0) : (1.0 + Float(man) / 8.0) * powf(2.0, Float(exp - 7))
        return sign * mag
    }

    package static func interleaveRows(codes: [UInt8], scales: [UInt8], rows: Int) -> [UInt8] {
        precondition(rows >= 0 && codes.count == rows * codeBytesPerRow && scales.count == rows * scaleBytesPerRow)
        var out = [UInt8](repeating: 0, count: rows * rowBytes)
        for r in 0 ..< rows {
            let dst = r * rowBytes
            let cSrc = r * codeBytesPerRow
            let sSrc = r * scaleBytesPerRow
            out.replaceSubrange(dst ..< (dst + codeBytesPerRow), with: codes[cSrc ..< (cSrc + codeBytesPerRow)])
            out.replaceSubrange((dst + codeBytesPerRow) ..< (dst + rowBytes), with: scales[sSrc ..< (sSrc + scaleBytesPerRow)])
        }
        return out
    }

    package static func dequantizeRows(_ data: RawSpan, rowCount: Int, globalScale: Float) -> [Float] {
        precondition(rowCount >= 0 && data.byteCount == rowCount * rowBytes)
        var out = [Float](repeating: 0, count: rowCount * rowValues)
        for r in 0 ..< rowCount {
            let rowOff = r * rowBytes
            let outOff = r * rowValues
            for g in 0 ..< scaleBytesPerRow {
                let sc = e4m3ToFloat(data[rowOff + codeBytesPerRow + g]) * globalScale
                let cBase = rowOff + g * 8
                let oBase = outOff + g * 16
                for j in 0 ..< 8 {
                    let packed = Int(data[cBase + j])
                    out[oBase + 2 * j] = e2m1Table[packed & 0x0F] * sc
                    out[oBase + 2 * j + 1] = e2m1Table[packed >> 4] * sc
                }
            }
        }
        return out
    }
}
