import Foundation

public struct IMPACTConfig: Sendable, Equatable {
    public let logRatioClip: Double
    public let importanceClipMin: Double?
    public let importanceClipMax: Double?
    public let caseInsensitivePrefix: Bool

    public init(
        logRatioClip: Double = 20.0,
        importanceClipMin: Double? = nil,
        importanceClipMax: Double? = nil,
        caseInsensitivePrefix: Bool = true
    ) throws(DistillationMathError) {
        guard logRatioClip.isFinite, logRatioClip > 0.0 else {
            throw .invalidHyperparameter(name: "logRatioClip", reason: "must be finite and > 0")
        }
        if let low = importanceClipMin {
            guard low.isFinite, low >= 0.0 else {
                throw .invalidHyperparameter(name: "importanceClipMin", reason: "must be finite and >= 0")
            }
        }
        if let high = importanceClipMax {
            guard high.isFinite, high >= 0.0 else {
                throw .invalidHyperparameter(name: "importanceClipMax", reason: "must be finite and >= 0")
            }
        }
        if let low = importanceClipMin, let high = importanceClipMax, low > high {
            throw .invalidHyperparameter(name: "importanceClipMin/Max", reason: "min must be <= max")
        }
        self.logRatioClip = logRatioClip
        self.importanceClipMin = importanceClipMin
        self.importanceClipMax = importanceClipMax
        self.caseInsensitivePrefix = caseInsensitivePrefix
    }
}

public struct IMPACTSpanAlignment: Sendable, Equatable {
    public let matchedPrefix: String
    public let studentRemainder: String
    public let teacherRemainder: String
    public let prefixCharacterCount: Int
    public let prefixUTF8Count: Int
    public let matchedStudentTokenCount: Int
    public let matchedTeacherTokenCount: Int
}

public struct IMPACTWeightedLoss: Sendable, Equatable {
    public let loss: Double
    public let numerator: Double
    public let denominator: Double
    public let ratios: [Double]
}

public enum IMPACTCrossTokenizerCore {
    public static func safeSlice(
        _ text: String,
        startCharacter: Int,
        endCharacter: Int
    ) -> String? {
        guard startCharacter >= 0, endCharacter >= startCharacter else {
            return nil
        }
        let total = text.count
        guard endCharacter <= total else {
            return nil
        }
        let start = text.index(text.startIndex, offsetBy: startCharacter)
        let end = text.index(start, offsetBy: endCharacter - startCharacter)
        guard start <= end else {
            return nil
        }
        return String(text[start ..< end])
    }

    public static func sliceAnchoredPrefix(
        in original: String,
        prefix: String,
        caseInsensitive: Bool = true
    ) -> (matched: String, remainder: String)? {
        if prefix.isEmpty {
            return ("", original)
        }
        guard !original.isEmpty else {
            return nil
        }
        let options: String.CompareOptions = caseInsensitive ? [.anchored, .caseInsensitive] : [.anchored]
        guard let range = original.range(of: prefix, options: options) else {
            return nil
        }
        guard range.lowerBound == original.startIndex,
              range.upperBound >= range.lowerBound,
              isGraphemeAligned(range.upperBound, in: original)
        else {
            return nil
        }
        let matched = String(original[range])
        let remainder = String(original[range.upperBound ..< original.endIndex])
        return (matched, remainder)
    }

    public static func alignPrefix(
        studentPieces: [String],
        teacherPieces: [String],
        config: IMPACTConfig
    ) -> IMPACTSpanAlignment {
        var studentText = ""
        for piece in studentPieces {
            studentText.append(piece)
        }
        var teacherText = ""
        for piece in teacherPieces {
            teacherText.append(piece)
        }
        let split = longestCommonPrefix(
            studentText: studentText,
            teacherText: teacherText,
            caseInsensitive: config.caseInsensitivePrefix
        )
        let studentTokens = countCoveredPieces(studentPieces, byteLimit: split.matchedStudent.utf8.count)
        let teacherTokens = countCoveredPieces(teacherPieces, byteLimit: split.matchedTeacher.utf8.count)
        return IMPACTSpanAlignment(
            matchedPrefix: split.matchedStudent,
            studentRemainder: split.studentRemainder,
            teacherRemainder: split.teacherRemainder,
            prefixCharacterCount: split.matchedStudent.count,
            prefixUTF8Count: split.matchedStudent.utf8.count,
            matchedStudentTokenCount: studentTokens,
            matchedTeacherTokenCount: teacherTokens
        )
    }

    public static func importanceRatio(
        logP: Double,
        logPOld: Double,
        config: IMPACTConfig
    ) -> Double {
        if logP.isNaN || logPOld.isNaN {
            return .nan
        }
        let rawDiff: Double
        if (logP == -.infinity && logPOld == -.infinity) || (logP == .infinity && logPOld == .infinity) {
            rawDiff = 0.0
        } else {
            rawDiff = logP - logPOld
        }
        guard !rawDiff.isNaN else { return .nan }
        let safeClip = min(max(config.logRatioClip, 0.0), 700.0)
        let clamped = min(max(rawDiff, -safeClip), safeClip)
        var ratio = exp(clamped)
        guard ratio.isFinite else { return .nan }
        if let low = config.importanceClipMin {
            ratio = max(ratio, low)
        }
        if let high = config.importanceClipMax {
            ratio = min(ratio, high)
        }
        return ratio
    }

    public static func weightedImportanceLoss(
        tokenKLs: [Double],
        logP: [Double],
        logPOld: [Double],
        masks: [Double],
        config: IMPACTConfig
    ) throws(DistillationMathError) -> IMPACTWeightedLoss {
        let count = tokenKLs.count
        guard count > 0 else {
            throw .emptyInput(context: "IMPACT weightedImportanceLoss")
        }
        guard logP.count == count, logPOld.count == count, masks.count == count else {
            throw .shapeMismatch(expected: "\(count)", actual: "logP=\(logP.count),logPOld=\(logPOld.count),masks=\(masks.count)")
        }
        var ratios: [Double] = []
        ratios.reserveCapacity(count)
        var numerator = 0.0
        var denominator = 0.0
        for index in 0 ..< count {
            let mask = masks[index]
            guard mask.isFinite else {
                throw .nonFiniteInput(name: "masks[\(index)]")
            }
            guard mask >= 0.0 else {
                throw .negativeMaskWeight(index: index, value: mask)
            }
            if mask == 0.0 {
                ratios.append(0.0)
                continue
            }
            let ratio = importanceRatio(logP: logP[index], logPOld: logPOld[index], config: config)
            let kl = tokenKLs[index]
            guard ratio.isFinite, kl.isFinite else {
                throw .nonFiniteLoss(context: "IMPACT active token \(index) ratio or KL is non-finite")
            }
            let weight = mask * ratio
            ratios.append(ratio)
            numerator += weight * kl
            denominator += weight
        }
        if denominator == 0.0 {
            return IMPACTWeightedLoss(loss: 0.0, numerator: 0.0, denominator: 0.0, ratios: ratios)
        }
        let loss = numerator / denominator
        guard loss.isFinite else {
            throw .nonFiniteLoss(context: "IMPACT weighted loss")
        }
        return IMPACTWeightedLoss(loss: loss, numerator: numerator, denominator: denominator, ratios: ratios)
    }
}

extension IMPACTCrossTokenizerCore {
    private static func longestCommonPrefix(
        studentText: String,
        teacherText: String,
        caseInsensitive: Bool
    ) -> (matchedStudent: String, matchedTeacher: String, studentRemainder: String, teacherRemainder: String) {
        var sIdx = studentText.startIndex
        var tIdx = teacherText.startIndex
        while sIdx < studentText.endIndex && tIdx < teacherText.endIndex {
            let sNext = studentText.index(after: sIdx)
            let tNext = teacherText.index(after: tIdx)
            if let matchedEnd = matchLeadingPiece(
                in: teacherText,
                from: tIdx,
                piece: studentText[sIdx ..< sNext],
                caseInsensitive: caseInsensitive
            ) {
                sIdx = sNext
                tIdx = matchedEnd
                continue
            }
            if let matchedEnd = matchLeadingPiece(
                in: studentText,
                from: sIdx,
                piece: teacherText[tIdx ..< tNext],
                caseInsensitive: caseInsensitive
            ) {
                sIdx = matchedEnd
                tIdx = tNext
                continue
            }
            break
        }
        return (
            matchedStudent: String(studentText[studentText.startIndex ..< sIdx]),
            matchedTeacher: String(teacherText[teacherText.startIndex ..< tIdx]),
            studentRemainder: String(studentText[sIdx ..< studentText.endIndex]),
            teacherRemainder: String(teacherText[tIdx ..< teacherText.endIndex])
        )
    }

    private static func matchLeadingPiece(
        in target: String,
        from start: String.Index,
        piece: Substring,
        caseInsensitive: Bool
    ) -> String.Index? {
        let options: String.CompareOptions = caseInsensitive ? [.anchored, .caseInsensitive] : [.anchored]
        guard let matched = target.range(of: piece, options: options, range: start ..< target.endIndex) else {
            return nil
        }
        guard matched.lowerBound == start,
              matched.upperBound > start,
              isGraphemeAligned(matched.upperBound, in: target)
        else {
            return nil
        }
        return matched.upperBound
    }

    private static func isGraphemeAligned(_ index: String.Index, in text: String) -> Bool {
        if index == text.startIndex || index == text.endIndex {
            return true
        }
        return text.rangeOfComposedCharacterSequence(at: index).lowerBound == index
    }

    private static func countCoveredPieces(_ pieces: [String], byteLimit: Int) -> Int {
        var used = 0
        var count = 0
        for piece in pieces {
            let next = used + piece.utf8.count
            if next > byteLimit {
                break
            }
            used = next
            count += 1
        }
        return count
    }
}
