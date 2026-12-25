import Foundation

public struct HFAQLMConfig: Sendable, Codable, Equatable {
    public let numCodebooks: Int
    public let nbitsPerCodebook: Int
    public let inGroupSize: Int
    public let outGroupSize: Int
    public let ignoredModules: [String]

    public init(
        numCodebooks: Int = 1,
        nbitsPerCodebook: Int = 16,
        inGroupSize: Int = 8,
        outGroupSize: Int = 1,
        ignoredModules: [String] = []
    ) {
        self.numCodebooks = numCodebooks
        self.nbitsPerCodebook = nbitsPerCodebook
        self.inGroupSize = inGroupSize
        self.outGroupSize = outGroupSize
        self.ignoredModules = ignoredModules
    }

    public var codebookSize: Int { 1 << nbitsPerCodebook }

    public var effectiveBPW: Double {
        Double(numCodebooks * nbitsPerCodebook) / Double(max(1, inGroupSize) * max(1, outGroupSize))
    }

    public var detectedFormatLabel: String {
        "hf:aqlm:\(numCodebooks)x\(nbitsPerCodebook):\(outGroupSize)x\(inGroupSize)"
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }

    public func validate(path: String = "config.json") throws(BasaltError) {
        guard numCodebooks >= 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "aqlm num_codebooks must be >= 1, got \(numCodebooks)")
        }
        guard (1 ... 16).contains(nbitsPerCodebook) else {
            throw .modelConfigurationInvalid(path: path, reason: "aqlm nbits_per_codebook must be in 1...16, got \(nbitsPerCodebook)")
        }
        guard inGroupSize >= 1, outGroupSize >= 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "aqlm group sizes must be >= 1, got \(outGroupSize)x\(inGroupSize)")
        }
        _ = try HFAQLMDecoder.checkedMul(outGroupSize, inGroupSize, label: "aqlm group area", path: path)
        _ = try HFAQLMDecoder.checkedMul(numCodebooks, nbitsPerCodebook, label: "aqlm bits per group", path: path)
    }
}

public struct HFVPTQFlags: Sendable, Codable, Equatable {
    public let enableNorm: Bool
    public let enablePerm: Bool

    public init(enableNorm: Bool = false, enablePerm: Bool = false) {
        self.enableNorm = enableNorm
        self.enablePerm = enablePerm
    }
}

public struct HFVPTQConfig: Sendable, Codable, Equatable {
    public let vectorLen: Int
    public let numCentroids: Int
    public let numResCentroids: Int
    public let groupNum: Int
    public let flags: HFVPTQFlags
    public let ignoredModules: [String]

    public var enableNorm: Bool { flags.enableNorm }
    public var enablePerm: Bool { flags.enablePerm }
    public var hasResidual: Bool { numResCentroids > 0 }

    public init(
        vectorLen: Int = 8,
        numCentroids: Int = 256,
        numResCentroids: Int = 0,
        groupNum: Int = 1,
        flags: HFVPTQFlags = .init(),
        ignoredModules: [String] = []
    ) {
        self.vectorLen = vectorLen
        self.numCentroids = numCentroids
        self.numResCentroids = numResCentroids
        self.groupNum = groupNum
        self.flags = flags
        self.ignoredModules = ignoredModules
    }

    public var effectiveBPW: Double {
        let mainBits = log2(Double(max(1, numCentroids)))
        let resBits = numResCentroids > 0 ? log2(Double(numResCentroids)) : 0.0
        return (mainBits + resBits) / Double(max(1, vectorLen))
    }

    public var detectedFormatLabel: String {
        numResCentroids > 0
            ? "hf:vptq:\(vectorLen):\(numCentroids)+\(numResCentroids)"
            : "hf:vptq:\(vectorLen):\(numCentroids)"
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }

    public func validate(path: String = "config.json") throws(BasaltError) {
        guard vectorLen >= 1, numCentroids >= 1, numResCentroids >= 0, groupNum >= 1 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "invalid vptq parameters: vector_len=\(vectorLen) centroids=\(numCentroids) res=\(numResCentroids) groups=\(groupNum)"
            )
        }
        _ = try HFAQLMDecoder.checkedMul(numCentroids, vectorLen, label: "vptq centroids size", path: path)
        if numResCentroids > 0 {
            _ = try HFAQLMDecoder.checkedMul(numResCentroids, vectorLen, label: "vptq residual centroids size", path: path)
        }
    }
}

public enum HFAQLMVPTQFormat: Sendable, Equatable {
    case aqlm(HFAQLMConfig)
    case vptq(HFVPTQConfig)

    public var detectedFormatLabel: String {
        switch self {
        case .aqlm(let config): config.detectedFormatLabel
        case .vptq(let config): config.detectedFormatLabel
        }
    }

    public var effectiveBPW: Double {
        switch self {
        case .aqlm(let config): config.effectiveBPW
        case .vptq(let config): config.effectiveBPW
        }
    }
}

public enum HFAQLMVPTQParser {
    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> HFAQLMVPTQFormat? {
        guard let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid JSON in config.json")
        }
        let textCfg = json["text_config"] as? [String: Any]
        guard let quant = (json["quantization_config"] as? [String: Any])
            ?? (json["quantization"] as? [String: Any])
            ?? (textCfg?["quantization_config"] as? [String: Any]) else {
            return nil
        }
        return try parse(quantizationConfig: quant, path: path)
    }

    public static func parse(quantizationConfig quant: [String: Any], path: String = "config.json") throws(BasaltError) -> HFAQLMVPTQFormat? {
        let method = ((quant["quant_method"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch method {
        case "aqlm": return .aqlm(try parseAQLM(quant, path: path))
        case "vptq": return .vptq(try parseVPTQ(quant, path: path))
        default: return nil
        }
    }

    private static func parseAQLM(_ quant: [String: Any], path: String) throws(BasaltError) -> HFAQLMConfig {
        let config = HFAQLMConfig(
            numCodebooks: parseInt(quant["num_codebooks"]) ?? 1,
            nbitsPerCodebook: parseInt(quant["nbits_per_codebook"]) ?? 16,
            inGroupSize: parseInt(quant["in_group_size"]) ?? 8,
            outGroupSize: parseInt(quant["out_group_size"]) ?? 1,
            ignoredModules: parseIgnoredModules(quant, preferred: "linear_weights_not_to_quantize")
        )
        try config.validate(path: path)
        return config
    }

    private static func parseVPTQ(_ quant: [String: Any], path: String) throws(BasaltError) -> HFVPTQConfig {
        let config = HFVPTQConfig(
            vectorLen: parseInt(quant["vector_len"]) ?? parsePositiveVectorLen(quant["vector_lens"]) ?? 8,
            numCentroids: parseIntOrFirst(quant["num_centroids"]) ?? 256,
            numResCentroids: parseIntOrFirst(quant["num_res_centroids"]) ?? 0,
            groupNum: parseInt(quant["group_num"]) ?? 1,
            flags: HFVPTQFlags(
                enableNorm: parseBool(quant["enable_norm"]) ?? false,
                enablePerm: parseBool(quant["enable_perm"]) ?? false
            ),
            ignoredModules: parseIgnoredModules(quant, preferred: "modules_to_not_convert")
        )
        try config.validate(path: path)
        return config
    }

    private static func parseIgnoredModules(_ quant: [String: Any], preferred: String) -> [String] {
        for key in [preferred, "modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"] {
            if let list = quant[key] as? [String] { return list }
        }
        return []
    }

    private static func parsePositiveVectorLen(_ raw: Any?) -> Int? {
        if let arr = raw as? [Int] { return arr.reversed().first { $0 > 0 } }
        if let arr = raw as? [NSNumber] {
            for item in arr.reversed() where item.intValue > 0 { return item.intValue }
        }
        return nil
    }

    private static func parseIntOrFirst(_ raw: Any?) -> Int? {
        if let value = parseInt(raw) { return value }
        if let arr = raw as? [Int], let first = arr.first { return first }
        if let arr = raw as? [NSNumber], let first = arr.first { return first.intValue }
        return nil
    }

    private static func parseInt(_ raw: Any?) -> Int? {
        if let value = raw as? Int { return value }
        if let value = raw as? NSNumber { return value.intValue }
        return nil
    }

    private static func parseBool(_ raw: Any?) -> Bool? {
        if let value = raw as? Bool { return value }
        if let value = raw as? NSNumber { return value.boolValue }
        return nil
    }
}

public enum HFAQLMDecoder {
    public struct TensorShapes: Sendable, Equatable {
        public let outFeatures: Int
        public let inFeatures: Int
        public let numOutGroups: Int
        public let numInGroups: Int
        public let numCodebooks: Int
        public let codebookSize: Int
        public let outGroupSize: Int
        public let inGroupSize: Int
    }

    public static func checkedMul(_ lhs: Int, _ rhs: Int, label: String, path: String) throws(BasaltError) -> Int {
        guard lhs >= 0, rhs >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "\(label) has negative dimension (\(lhs) * \(rhs))")
        }
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .modelConfigurationInvalid(path: path, reason: "\(label) overflow (\(lhs) * \(rhs))")
        }
        return product
    }

    public static func decodeSignedIndex(_ raw: Int16, codebookSize: Int, path: String = "aqlm.codes") throws(BasaltError) -> Int {
        let wrapped = Int(UInt16(bitPattern: raw))
        guard wrapped < codebookSize else {
            throw .modelConfigurationInvalid(path: path, reason: "aqlm index \(raw) (wrapped \(wrapped)) >= \(codebookSize)")
        }
        return wrapped
    }

    public static func decodeSignedIndex(
        _ raw: Int32,
        isInt16Wrapped: Bool,
        codebookSize: Int,
        path: String = "aqlm.codes"
    ) throws(BasaltError) -> Int {
        if isInt16Wrapped {
            guard raw >= Int32(Int16.min), raw <= Int32(Int16.max) else {
                throw .modelConfigurationInvalid(path: path, reason: "aqlm int16 code index \(raw) out of Int16 range")
            }
            return try decodeSignedIndex(Int16(raw), codebookSize: codebookSize, path: path)
        }
        guard raw >= 0, Int(raw) < codebookSize else {
            throw .modelConfigurationInvalid(path: path, reason: "aqlm index \(raw) out of bounds for \(codebookSize)")
        }
        return Int(raw)
    }

    public static func validateShapes(
        codesShape: [Int],
        codebooksShape: [Int],
        config: HFAQLMConfig,
        path: String = "aqlm"
    ) throws(BasaltError) -> TensorShapes {
        try config.validate(path: path)
        guard codesShape.count == 3, codebooksShape.count == 4 else {
            throw .modelConfigurationInvalid(path: path, reason: "aqlm expects 3D codes and 4D codebooks, got \(codesShape) / \(codebooksShape)")
        }
        let (numOutGroups, numInGroups, cbCodes) = (codesShape[0], codesShape[1], codesShape[2])
        let (cbBooks, codebookSize, outGroup, inGroup) = (codebooksShape[0], codebooksShape[1], codebooksShape[2], codebooksShape[3])
        guard numOutGroups > 0, numInGroups > 0, codebookSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "aqlm dimensions must be positive")
        }
        guard cbCodes == config.numCodebooks, cbBooks == config.numCodebooks,
              outGroup == config.outGroupSize, inGroup == config.inGroupSize,
              codebookSize <= config.codebookSize else {
            throw .modelConfigurationInvalid(path: path, reason: "aqlm tensor shapes \(codesShape)/\(codebooksShape) mismatch config \(config.detectedFormatLabel)")
        }
        let outFeatures = try checkedMul(numOutGroups, outGroup, label: "aqlm outFeatures", path: path)
        let inFeatures = try checkedMul(numInGroups, inGroup, label: "aqlm inFeatures", path: path)
        _ = try checkedMul(outFeatures, inFeatures, label: "aqlm weight elements", path: path)
        return TensorShapes(
            outFeatures: outFeatures, inFeatures: inFeatures, numOutGroups: numOutGroups, numInGroups: numInGroups,
            numCodebooks: cbCodes, codebookSize: codebookSize, outGroupSize: outGroup, inGroupSize: inGroup
        )
    }

    public static func decodeWeights(
        codes: [Int32],
        codebooks: [Float],
        scale: [Float]?,
        shapes: TensorShapes,
        wrapInt16: Bool = true
    ) throws(BasaltError) -> [Float] {
        let groupArea = try checkedMul(shapes.outGroupSize, shapes.inGroupSize, label: "aqlm groupArea", path: "aqlm")
        let numGroups = try checkedMul(shapes.numOutGroups, shapes.numInGroups, label: "aqlm numGroups", path: "aqlm")
        let expectedCodes = try checkedMul(numGroups, shapes.numCodebooks, label: "aqlm codes", path: "aqlm")
        let cbStride = try checkedMul(shapes.codebookSize, groupArea, label: "aqlm cbStride", path: "aqlm")
        let expectedBooks = try checkedMul(shapes.numCodebooks, cbStride, label: "aqlm codebooks", path: "aqlm")
        guard codes.count == expectedCodes, codebooks.count == expectedBooks else {
            throw .modelConfigurationInvalid(path: "aqlm", reason: "aqlm buffer count mismatch")
        }
        var output = [Float](repeating: 0, count: shapes.outFeatures * shapes.inFeatures)
        for og in 0 ..< shapes.numOutGroups {
            for ig in 0 ..< shapes.numInGroups {
                let codeBase = (og * shapes.numInGroups + ig) * shapes.numCodebooks
                for cb in 0 ..< shapes.numCodebooks {
                    let idx = try decodeSignedIndex(codes[codeBase + cb], isInt16Wrapped: wrapInt16, codebookSize: shapes.codebookSize)
                    addBlock(codebooks, bookBase: cb * cbStride + idx * groupArea, into: &output, shapes: shapes, origin: (og, ig))
                }
            }
        }
        if let scale { try applyScale(&output, scale: scale, shapes: shapes) }
        return output
    }

    private static func addBlock(_ books: [Float], bookBase: Int, into out: inout [Float], shapes: TensorShapes, origin: (Int, Int)) {
        let (rowBase, colBase) = (origin.0 * shapes.outGroupSize, origin.1 * shapes.inGroupSize)
        for r in 0 ..< shapes.outGroupSize {
            let outRow = (rowBase + r) * shapes.inFeatures + colBase
            let srcRow = bookBase + r * shapes.inGroupSize
            for c in 0 ..< shapes.inGroupSize { out[outRow + c] += books[srcRow + c] }
        }
    }

    private static func applyScale(_ output: inout [Float], scale: [Float], shapes: TensorShapes) throws(BasaltError) {
        if scale.count == 1 {
            let factor = scale[0]
            for i in output.indices { output[i] *= factor }
        } else if scale.count == shapes.outFeatures {
            for row in 0 ..< shapes.outFeatures {
                let factor = scale[row]
                let base = row * shapes.inFeatures
                for col in 0 ..< shapes.inFeatures { output[base + col] *= factor }
            }
        } else if scale.count == shapes.numOutGroups {
            for row in 0 ..< shapes.outFeatures {
                let factor = scale[row / shapes.outGroupSize]
                let base = row * shapes.inFeatures
                for col in 0 ..< shapes.inFeatures { output[base + col] *= factor }
            }
        } else if scale.count == shapes.numOutGroups * shapes.numInGroups {
            for row in 0 ..< shapes.outFeatures {
                let ogBase = (row / shapes.outGroupSize) * shapes.numInGroups
                let outRow = row * shapes.inFeatures
                for col in 0 ..< shapes.inFeatures { output[outRow + col] *= scale[ogBase + col / shapes.inGroupSize] }
            }
        } else {
            throw .modelConfigurationInvalid(path: "aqlm.scales", reason: "incompatible aqlm scale count \(scale.count)")
        }
    }
}

public enum HFVPTQDecoder {
    public struct TensorShapes: Sendable, Equatable {
        public let outFeatures: Int
        public let inFeatures: Int
        public let numVectorsPerCol: Int
        public let vectorLen: Int
        public let numCentroids: Int
        public let numResCentroids: Int

        public init(outFeatures: Int, inFeatures: Int, numVectorsPerCol: Int, vectorLen: Int, numCentroids: Int, numResCentroids: Int = 0) {
            self.outFeatures = outFeatures
            self.inFeatures = inFeatures
            self.numVectorsPerCol = numVectorsPerCol
            self.vectorLen = vectorLen
            self.numCentroids = numCentroids
            self.numResCentroids = numResCentroids
        }
    }

    public struct Residual: Sendable {
        public let indices: [Int32]
        public let centroids: [Float]

        public init(indices: [Int32], centroids: [Float]) {
            self.indices = indices
            self.centroids = centroids
        }
    }

    public struct ChannelAffine: Sendable {
        public let scale: [Float]?
        public let bias: [Float]?

        public init(scale: [Float]? = nil, bias: [Float]? = nil) {
            self.scale = scale
            self.bias = bias
        }
    }

    public struct Inputs: Sendable {
        public let indices: [Int32]
        public let centroids: [Float]
        public let residual: Residual?
        public let affine: ChannelAffine
        public let perm: [Int32]?

        public init(indices: [Int32], centroids: [Float], residual: Residual? = nil, affine: ChannelAffine = .init(), perm: [Int32]? = nil) {
            self.indices = indices
            self.centroids = centroids
            self.residual = residual
            self.affine = affine
            self.perm = perm
        }
    }

    public static func validateIndex(_ raw: Int32, count: Int, label: String, path: String = "vptq") throws(BasaltError) -> Int {
        guard raw >= 0, Int(raw) < count else {
            throw .modelConfigurationInvalid(path: path, reason: "\(label) index \(raw) out of bounds for count \(count)")
        }
        return Int(raw)
    }

    public static func invertPermutation(_ perm: [Int32], length: Int, path: String = "vptq.perm") throws(BasaltError) -> [Int] {
        guard perm.count == length else {
            throw .modelConfigurationInvalid(path: path, reason: "vptq perm length \(perm.count) != inFeatures \(length)")
        }
        var inverse = [Int](repeating: -1, count: length)
        for (srcCol, rawTarget) in perm.enumerated() {
            let target = try validateIndex(rawTarget, count: length, label: "vptq perm", path: path)
            guard inverse[target] == -1 else {
                throw .modelConfigurationInvalid(path: path, reason: "vptq perm duplicate index \(target)")
            }
            inverse[target] = srcCol
        }
        return inverse
    }

    public static func decodeWeights(shapes: TensorShapes, inputs: Inputs, path: String = "vptq") throws(BasaltError) -> [Float] {
        try validateInputs(shapes: shapes, inputs: inputs, path: path)
        let weightCount = try HFAQLMDecoder.checkedMul(shapes.outFeatures, shapes.inFeatures, label: "vptq weight", path: path)
        var raw = [Float](repeating: 0, count: weightCount)
        try gatherVectors(into: &raw, shapes: shapes, inputs: inputs, path: path)
        try applyChannelAffine(&raw, shapes: shapes, affine: inputs.affine, path: path)
        guard let perm = inputs.perm else { return raw }
        let inverse = try invertPermutation(perm, length: shapes.inFeatures, path: path)
        return applyInversePermutation(raw, inverse: inverse, outFeatures: shapes.outFeatures, inFeatures: shapes.inFeatures)
    }
}

extension HFVPTQDecoder {
    private static func validateInputs(shapes: TensorShapes, inputs: Inputs, path: String) throws(BasaltError) {
        guard shapes.outFeatures > 0, shapes.inFeatures > 0, shapes.vectorLen > 0,
              shapes.numVectorsPerCol > 0, shapes.numCentroids > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "vptq dimensions must be positive")
        }
        let paddedOut = try HFAQLMDecoder.checkedMul(shapes.numVectorsPerCol, shapes.vectorLen, label: "vptq paddedOut", path: path)
        guard shapes.outFeatures <= paddedOut else {
            throw .modelConfigurationInvalid(path: path, reason: "vptq outFeatures \(shapes.outFeatures) > padded \(paddedOut)")
        }
        let indexCount = try HFAQLMDecoder.checkedMul(shapes.numVectorsPerCol, shapes.inFeatures, label: "vptq indices", path: path)
        let mainCount = try HFAQLMDecoder.checkedMul(shapes.numCentroids, shapes.vectorLen, label: "vptq centroids", path: path)
        guard inputs.indices.count == indexCount, inputs.centroids.count == mainCount else {
            throw .modelConfigurationInvalid(path: path, reason: "vptq indices/centroids count mismatch")
        }
        if let residual = inputs.residual {
            guard shapes.numResCentroids > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "vptq residual provided with numResCentroids=0")
            }
            let resCount = try HFAQLMDecoder.checkedMul(shapes.numResCentroids, shapes.vectorLen, label: "vptq res_centroids", path: path)
            guard residual.indices.count == indexCount, residual.centroids.count == resCount else {
                throw .modelConfigurationInvalid(path: path, reason: "vptq residual tensor count mismatch")
            }
        }
    }

    private static func gatherVectors(into raw: inout [Float], shapes: TensorShapes, inputs: Inputs, path: String) throws(BasaltError) {
        let residual = inputs.residual
        for v in 0 ..< shapes.numVectorsPerCol {
            let rowStart = v * shapes.vectorLen
            let validRows = min(shapes.vectorLen, shapes.outFeatures - rowStart)
            for col in 0 ..< shapes.inFeatures {
                let pos = v * shapes.inFeatures + col
                let mainIdx = try validateIndex(inputs.indices[pos], count: shapes.numCentroids, label: "vptq", path: path)
                let resIdx: Int?
                if let residual {
                    resIdx = try validateIndex(residual.indices[pos], count: shapes.numResCentroids, label: "vptq residual", path: path)
                } else {
                    resIdx = nil
                }
                let mainBase = mainIdx * shapes.vectorLen
                for k in 0 ..< validRows {
                    var value = inputs.centroids[mainBase + k]
                    if let resIdx, let residual { value += residual.centroids[resIdx * shapes.vectorLen + k] }
                    raw[(rowStart + k) * shapes.inFeatures + col] = value
                }
            }
        }
    }

    private static func applyChannelAffine(_ raw: inout [Float], shapes: TensorShapes, affine: ChannelAffine, path: String) throws(BasaltError) {
        if let scale = affine.scale {
            guard scale.count == 1 || scale.count == shapes.outFeatures else {
                throw .modelConfigurationInvalid(path: path, reason: "vptq weight_scale count \(scale.count) incompatible with \(shapes.outFeatures)")
            }
            for row in 0 ..< shapes.outFeatures {
                let factor = scale.count == 1 ? scale[0] : scale[row]
                let base = row * shapes.inFeatures
                for col in 0 ..< shapes.inFeatures { raw[base + col] *= factor }
            }
        }
        if let bias = affine.bias {
            guard bias.count == 1 || bias.count == shapes.outFeatures else {
                throw .modelConfigurationInvalid(path: path, reason: "vptq weight_bias count \(bias.count) incompatible with \(shapes.outFeatures)")
            }
            for row in 0 ..< shapes.outFeatures {
                let offset = bias.count == 1 ? bias[0] : bias[row]
                let base = row * shapes.inFeatures
                for col in 0 ..< shapes.inFeatures { raw[base + col] += offset }
            }
        }
    }

    private static func applyInversePermutation(_ raw: [Float], inverse: [Int], outFeatures: Int, inFeatures: Int) -> [Float] {
        var out = [Float](repeating: 0, count: raw.count)
        for row in 0 ..< outFeatures {
            let base = row * inFeatures
            for col in 0 ..< inFeatures { out[base + col] = raw[base + inverse[col]] }
        }
        return out
    }
}
