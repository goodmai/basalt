import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package struct OpGraphTrellisGroup {
    package let format: LAMQFormat
    package let rows: Int
    package let cols: Int
    package let codes: MLXArray
    package let scales: MLXArray
    package let lut: MLXArray
    package let matvecMeta: MLXArray
    package let denseMeta: MLXArray

    package init(format: LAMQFormat, rows: Int, cols: Int, codes: MLXArray, scales: MLXArray, lut: MLXArray) {
        let mvBlocks = (rows + TrellisSRAMMetalKernels.rowsPerHalfWarp - 1) / TrellisSRAMMetalKernels.rowsPerHalfWarp
        let mvNtg = TrellisSRAMMetalKernels.threadgroupCount(blocks: mvBlocks)
        let dnNtg = TrellisSRAMMetalKernels.threadgroupCount(blocks: rows)
        self.format = format
        self.rows = rows
        self.cols = cols
        self.codes = codes
        self.scales = scales
        self.lut = lut
        self.matvecMeta = MLXArray([UInt32(rows), UInt32(mvNtg)])
        self.denseMeta = MLXArray([UInt32(rows), UInt32(dnNtg)])
        eval(codes, scales, lut, matvecMeta, denseMeta)
    }
}

package final class LAMQOpGraphGroupedTrellisLinear: Linear, Quantized {
    public let groupSize: Int = 1
    public let bits: Int
    public let mode: QuantizationMode = .affine
    package let inFeatures: Int
    package let outFeatures: Int
    private let inFactors: SylvesterPaleyRHTFactors
    private let groups: [OpGraphTrellisGroup]
    private let inverseRowPermutation: MLXArray?

    public override var shape: (Int, Int) { (outFeatures, inFeatures) }

    package init(
        inFeatures: Int,
        outFeatures: Int,
        inFactors: SylvesterPaleyRHTFactors,
        groups: [OpGraphTrellisGroup],
        rowOrder: [Int32]?
    ) {
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self.inFactors = inFactors
        self.groups = groups
        self.bits = groups.first?.format.bitsPerWeight ?? 2
        if let rowOrder, rowOrder.count == outFeatures,
           rowOrder.enumerated().contains(where: { $0.element != Int32($0.offset) }) {
            var inv = [Int32](repeating: 0, count: outFeatures)
            for (pos, dst) in rowOrder.enumerated() where dst >= 0 && Int(dst) < outFeatures {
                inv[Int(dst)] = Int32(pos)
            }
            let perm = MLXArray(inv, [outFeatures])
            eval(perm)
            self.inverseRowPermutation = perm
        } else {
            self.inverseRowPermutation = nil
        }
        super.init(weight: MLXArray([Float16(0)], [1, 1]), bias: nil)
        freeze()
        train(false)
    }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.size > 0 else {
            return MLXArray.zeros(x.shape.dropLast() + [outFeatures], dtype: x.dtype)
        }
        let rotated = SylvesterPaleyRHT.forward(x, factors: inFactors, outputDType: .float16)
        let tokens = rotated.size / max(1, inFeatures)
        var pieces: [MLXArray] = []
        pieces.reserveCapacity(groups.count)
        for group in groups {
            let meta = tokens == 1 ? group.matvecMeta : group.denseMeta
            pieces.append(TrellisSRAMMetalKernels.trellisMatmul(
                rotated, codes: group.codes, scales: group.scales, lut: group.lut, format: group.format, meta: meta
            ))
        }
        let joined = pieces.count == 1 ? pieces[0] : MLX.concatenated(pieces, axis: -1)
        let ordered = inverseRowPermutation.map { joined.take($0, axis: -1) } ?? joined
        return ordered.dtype == x.dtype ? ordered : ordered.asType(x.dtype)
    }
}

package final class LAMQOpGraphTableLinear: Linear {
    private let outFeatures: Int
    private let inFeatures: Int
    private let scalarWeight: MLXArray?
    private let trellisBuckets: [LAMQOpGraphGroupedTrellisLinear]
    private let inverseRowPermutation: MLXArray?

    public override var shape: (Int, Int) { (outFeatures, inFeatures) }

    package init(
        inFeatures: Int,
        outFeatures: Int,
        scalarWeight: MLXArray?,
        trellisBuckets: [LAMQOpGraphGroupedTrellisLinear],
        rowOrder: [Int32]
    ) {
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self.scalarWeight = scalarWeight
        self.trellisBuckets = trellisBuckets
        if rowOrder.count == outFeatures,
           rowOrder.enumerated().contains(where: { $0.element != Int32($0.offset) }) {
            var inv = [Int32](repeating: 0, count: outFeatures)
            for (pos, dst) in rowOrder.enumerated() where dst >= 0 && Int(dst) < outFeatures {
                inv[Int(dst)] = Int32(pos)
            }
            let perm = MLXArray(inv, [outFeatures])
            eval(perm)
            self.inverseRowPermutation = perm
        } else {
            self.inverseRowPermutation = nil
        }
        super.init(weight: MLXArray([Float16(0)], [1, 1]), bias: nil)
        freeze()
        train(false)
    }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.size > 0 else {
            return MLXArray.zeros(x.shape.dropLast() + [outFeatures], dtype: x.dtype)
        }
        let xHalf = x.asType(.float16)
        var pieces: [MLXArray] = []
        pieces.reserveCapacity((scalarWeight != nil ? 1 : 0) + trellisBuckets.count)
        if let scalarWeight {
            pieces.append(matmul(xHalf, scalarWeight.T))
        }
        for bucket in trellisBuckets {
            pieces.append(bucket(xHalf))
        }
        let joined = pieces.count == 1 ? pieces[0] : MLX.concatenated(pieces, axis: -1)
        let ordered = inverseRowPermutation.map { joined.take($0, axis: -1) } ?? joined
        return ordered.dtype == x.dtype ? ordered : ordered.asType(x.dtype)
    }
}

package struct OpGraphHostBucket {
    package let kind: String
    package let bits: Int
    package let stateBits: Int
    package let cols: Int
    package let wordsPerRow: Int
    package let signs: MLXArray
    package let wordsData: Data
    package let scales: [Float]
    package let table: [Float]
}

package final class LAMQOpGraphTableEmbedding: Embedding {
    private let embeddingCount: Int
    private let dimensions: Int
    private let bucketOfRow: [UInt16]
    private let localIndexOfRow: [Int32]
    private let buckets: [OpGraphHostBucket]

    public override var shape: (Int, Int) { (embeddingCount, dimensions) }

    package init(
        embeddingCount: Int,
        dimensions: Int,
        bucketOfRow: [UInt16],
        localIndexOfRow: [Int32],
        buckets: [OpGraphHostBucket]
    ) {
        self.embeddingCount = embeddingCount
        self.dimensions = dimensions
        self.bucketOfRow = bucketOfRow
        self.localIndexOfRow = localIndexOfRow
        self.buckets = buckets
        super.init(weight: MLXArray([Float16(0)], [1, 1]))
        freeze()
        train(false)
    }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let outShape = x.shape + [dimensions]
        let flat = x.asType(.int32).reshaped(-1)
        eval(flat)
        let ids = flat.asArray(Int32.self)
        guard !ids.isEmpty else { return MLXArray.zeros(outShape, dtype: .bfloat16) }

        var byBucket: [Int: [(outPos: Int, localRow: Int)]] = [:]
        for (pos, rawID) in ids.enumerated() {
            let tid = min(max(0, Int(rawID)), embeddingCount - 1)
            byBucket[Int(bucketOfRow[tid]), default: []].append((pos, Int(localIndexOfRow[tid])))
        }

        var flatOut = [Float](repeating: 0, count: ids.count * dimensions)
        for (bIdx, entries) in byBucket {
            let decoded = decodeBucketRows(buckets[bIdx], localRows: entries.map(\.localRow))
            for (k, entry) in entries.enumerated() {
                let srcOffset = k * dimensions
                let dstOffset = entry.outPos * dimensions
                flatOut.replaceSubrange(dstOffset ..< (dstOffset + dimensions), with: decoded[srcOffset ..< (srcOffset + dimensions)])
            }
        }
        return MLXArray(flatOut, outShape).asType(.bfloat16)
    }

    private func decodeBucketRows(_ bucket: OpGraphHostBucket, localRows: [Int]) -> [Float] {
        var rotVals = [Float](repeating: 0, count: localRows.count * dimensions)
        bucket.wordsData.withUnsafeBytes { rawBuf in
            let ptr = rawBuf.bindMemory(to: UInt32.self)
            for (rowOut, localRow) in localRows.enumerated() {
                let startWord = localRow * bucket.wordsPerRow
                let rowWords = Array(ptr[startWord ..< (startWord + bucket.wordsPerRow)])
                let indices: [UInt32]
                if bucket.kind == "trellis" {
                    indices = (try? LAMQBitStreamCodec.unpackTrellisStates(
                        rowWords, rows: 1, columns: dimensions, bits: bucket.bits, stateBits: bucket.stateBits
                    )) ?? [UInt32](repeating: 0, count: dimensions)
                } else {
                    indices = (try? LAMQBitStreamCodec.unpack(rowWords, rows: 1, columns: dimensions, bits: bucket.bits))
                        ?? [UInt32](repeating: 0, count: dimensions)
                }
                let scale = bucket.scales[localRow]
                let base = rowOut * dimensions
                for c in 0 ..< dimensions {
                    rotVals[base + c] = bucket.table[Int(indices[c])] * scale
                }
            }
        }
        let wRot = MLXArray(rotVals, [localRows.count, dimensions])
        let unrotated = (try? LAMQRHT.applyBackward(wRot, signs: bucket.signs)) ?? wRot
        eval(unrotated)
        return unrotated.asType(.float32).asArray(Float.self)
    }
}

private final class OpGraphBlobReader {
    let manifest: OpGraphPackedManifest
    let handle: FileHandle
    private var tableCache: [String: MLXArray] = [:]

    init(manifest: OpGraphPackedManifest, blobURL: URL) throws(BasaltError) {
        self.manifest = manifest
        do {
            let attrs = try FileManager.default.attributesOfItem(atPath: blobURL.resolvingSymlinksInPath().path)
            let size = (attrs[.size] as? Int64) ?? 0
            guard size >= Int64(manifest.blobBytes) else {
                throw BasaltError.weightsCorrupted(path: blobURL.path, reason: "opgraph weights.bin truncated")
            }
            self.handle = try FileHandle(forReadingFrom: blobURL)
        } catch let e as BasaltError {
            throw e
        } catch {
            throw .weightsCorrupted(path: blobURL.path, reason: error.localizedDescription)
        }
    }

    deinit {
        try? handle.close()
    }

    func resolveSpec(for name: String) throws(BasaltError) -> (canonical: String, spec: OpGraphTensorSpec) {
        var current = name
        var depth = 0
        while let spec = manifest.tensors[current], let next = spec.aliasOf {
            guard depth < 8 else {
                throw .weightsCorrupted(path: name, reason: "cyclic aliasOf in opgraph manifest")
            }
            current = next
            depth += 1
        }
        guard let spec = manifest.tensors[current] else {
            throw .weightsCorrupted(path: name, reason: "missing tensor spec '\(current)'")
        }
        guard spec.offset >= 0, spec.nbytes >= 0, spec.offset + spec.nbytes <= manifest.blobBytes else {
            throw .weightsCorrupted(path: current, reason: "opgraph slice out of bounds")
        }
        return (current, spec)
    }

    func readData(_ name: String) throws(BasaltError) -> (spec: OpGraphTensorSpec, data: Data) {
        let (_, spec) = try resolveSpec(for: name)
        do {
            try handle.seek(toOffset: UInt64(spec.offset))
            let data = try handle.read(upToCount: spec.nbytes) ?? Data()
            guard data.count == spec.nbytes else {
                throw BasaltError.weightsCorrupted(path: name, reason: "short read on opgraph blob")
            }
            return (spec, data)
        } catch let e as BasaltError {
            throw e
        } catch {
            throw .weightsCorrupted(path: name, reason: error.localizedDescription)
        }
    }

    func readArray(_ name: String, cacheAlias: Bool = false, castTo: DType? = nil) throws(BasaltError) -> MLXArray {
        let (canonical, spec) = try resolveSpec(for: name)
        if cacheAlias, let cached = tableCache[canonical] {
            return cached
        }
        let (_, data) = try readData(canonical)
        let raw = LAMQPackReader.makeMLXArray(from: data, spec: spec)
        let arr = castTo.map { raw.asType($0) } ?? raw
        if cacheAlias {
            eval(arr)
            tableCache[canonical] = arr
        }
        return arr
    }

    func readFloatArray(_ name: String) throws(BasaltError) -> [Float] {
        let arr = try readArray(name, castTo: .float32)
        eval(arr)
        return arr.asArray(Float.self)
    }

    func readUInt32Array(_ name: String) throws(BasaltError) -> [UInt32] {
        let arr = try readArray(name)
        eval(arr)
        return arr.asType(.uint32).asArray(UInt32.self)
    }
}

package enum LAMQOpGraphNativeLoader {
    private static let logger = BasaltLogger(module: "LAMQOpGraph")

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws -> ModelContainer? {
        guard case .opgraphPacked1(let manifest) = try LAMQFormatDetector.detectFormat(in: directory) else {
            return nil
        }
        let blobURL = directory.appending(component: manifest.blob)
        guard FileManager.default.fileExists(atPath: blobURL.path),
              HubPathContainment.isContainedOrHubBlob(blobURL, under: directory)
        else {
            throw BasaltError.weightsCorrupted(path: blobURL.path, reason: "opgraph weights.bin missing or outside bundle")
        }
        let reader = try OpGraphBlobReader(manifest: manifest, blobURL: blobURL.resolvingSymlinksInPath())
        let hasLMHead = manifest.matrices?["lm_head.weight"] != nil
        let (configData, config) = try LAMQTurbo4NativeLoader.loadQwen35Configuration(from: directory, untieHead: hasLMHead)
        let model = Qwen35Model(config)
        try installAll(into: model, manifest: manifest, reader: reader)
        eval(model)
        Memory.clearCache()
        logger.info("Loaded opgraph-packed-1 weights from \(directory.lastPathComponent)")
        return try await LAMQTurbo4NativeLoader.buildQwen35Container(
            directory: directory, configData: configData, model: model, tokenizerLoader: tokenizerLoader)
    }

    private static func installAll(
        into model: Qwen35Model,
        manifest: OpGraphPackedManifest,
        reader: OpGraphBlobReader
    ) throws(BasaltError) {
        var denseRaw: [String: MLXArray] = [:]
        for name in manifest.dense ?? [] {
            denseRaw[name] = try reader.readArray(name)
        }
        let sanitizedDense = model.sanitize(weights: denseRaw)

        var modules: [(String, Module)] = []
        for (name, spec) in (manifest.matrices ?? [:]).sorted(by: { $0.key < $1.key }) {
            let modulePath = resolveModulePath(for: name)
            if spec.kind == "grouped" {
                guard let signsKey = spec.signs else {
                    throw .modelConfigurationInvalid(path: name, reason: "opgraph grouped matrix missing signs")
                }
                let groupedSpec = OpGraphGroupedMatrixSpec(shape: spec.shape, signs: signsKey, groups: spec.groups ?? [])
                modules.append((modulePath, try buildGroupedLinear(groupedSpec, reader: reader)))
            } else if spec.kind == "table" {
                if name == "model.embed_tokens.weight" {
                    modules.append((modulePath, try buildTableEmbedding(spec, reader: reader)))
                } else {
                    modules.append((modulePath, try buildTableLinear(spec, reader: reader)))
                }
            }
        }
        model.update(modules: ModuleChildren.unflattened(modules))
        model.invalidateCompiledTraces()
        do {
            try model.update(parameters: ModuleParameters.unflattened(sanitizedDense), verify: .noUnusedKeys)
        } catch {
            throw .weightsCorrupted(path: "opgraph", reason: "dense parameter update failed: \(error.localizedDescription)")
        }
    }

    private static func resolveModulePath(for weightName: String) -> String {
        let trimmed = weightName.hasSuffix(".weight") ? String(weightName.dropLast(7)) : weightName
        return trimmed.hasPrefix("language_model.") ? trimmed : "language_model.\(trimmed)"
    }
}

extension LAMQOpGraphNativeLoader {

    private static func buildGroupedLinear(
        _ spec: OpGraphGroupedMatrixSpec,
        reader: OpGraphBlobReader,
        includeRowOrder: Bool = true
    ) throws(BasaltError) -> LAMQOpGraphGroupedTrellisLinear {
        guard spec.shape.count == 2, !spec.signs.isEmpty else {
            throw .modelConfigurationInvalid(path: "grouped", reason: "invalid opgraph grouped matrix spec")
        }
        let signsKey = spec.signs
        let (rows, cols) = (spec.shape[0], spec.shape[1])
        let signsArr = try reader.readArray(signsKey, cacheAlias: true, castTo: .float32)
        guard let inFactors = SylvesterPaleyRHT.factors(dimension: cols, signs: signsArr) else {
            throw .modelConfigurationInvalid(path: signsKey, reason: "unsupported RHT width \(cols)")
        }
        var groups: [OpGraphTrellisGroup] = []
        var rowOrder: [Int32] = []
        rowOrder.reserveCapacity(rows)
        for g in spec.groups {
            guard g.kind == "trellis", let format = trellisFormat(bits: g.bits) else {
                throw .modelConfigurationInvalid(path: g.key, reason: "unsupported opgraph trellis group \(g.kind) \(g.bits)-bit")
            }
            let codes = try reader.readArray("\(g.key).codes")
            let scales = try reader.readArray("\(g.key).scales", castTo: .float32)
            let lut = try reader.readArray("\(g.key).table", cacheAlias: true, castTo: .float16)
            groups.append(OpGraphTrellisGroup(format: format, rows: g.rows, cols: g.columns, codes: codes, scales: scales, lut: lut))
            if includeRowOrder, reader.manifest.tensors["\(g.key).rows"] != nil {
                rowOrder.append(contentsOf: try reader.readUInt32Array("\(g.key).rows").map(Int32.init))
            }
        }
        return LAMQOpGraphGroupedTrellisLinear(
            inFeatures: cols,
            outFeatures: rows,
            inFactors: inFactors,
            groups: groups,
            rowOrder: rowOrder.count == rows ? rowOrder : nil
        )
    }

    private static func buildTableLinear(
        _ spec: OpGraphMatrixSpec,
        reader: OpGraphBlobReader
    ) throws(BasaltError) -> LAMQOpGraphTableLinear {
        guard spec.shape.count == 2 else {
            throw .modelConfigurationInvalid(path: "table", reason: "invalid opgraph table shape")
        }
        let (outFeatures, inFeatures) = (spec.shape[0], spec.shape[1])
        var scalarChunks: [MLXArray] = []
        var trellisBuckets: [LAMQOpGraphGroupedTrellisLinear] = []
        var rowOrder: [Int32] = []
        rowOrder.reserveCapacity(outFeatures)
        var scalarRows: [Int32] = []

        for bucket in spec.buckets ?? [] {
            guard let bSpec = bucket.matrix else { continue }
            let bucketRowIDs = try reader.readUInt32Array(bucket.rows).map(Int32.init)
            if bSpec.groups.allSatisfy({ $0.kind == "trellis" }) {
                trellisBuckets.append(try buildGroupedLinear(bSpec, reader: reader, includeRowOrder: false))
                rowOrder.append(contentsOf: bucketRowIDs)
            } else {
                scalarChunks.append(try decodeScalarBucketDense(bSpec, reader: reader))
                scalarRows.append(contentsOf: bucketRowIDs)
            }
        }
        let finalOrder = scalarRows + rowOrder
        let scalarWeight: MLXArray? = scalarChunks.isEmpty ? nil : MLX.concatenated(scalarChunks, axis: 0).asType(.float16)
        if let scalarWeight { eval(scalarWeight) }
        return LAMQOpGraphTableLinear(
            inFeatures: inFeatures,
            outFeatures: outFeatures,
            scalarWeight: scalarWeight,
            trellisBuckets: trellisBuckets,
            rowOrder: finalOrder
        )
    }

    private static func decodeScalarBucketDense(
        _ spec: OpGraphGroupedMatrixSpec,
        reader: OpGraphBlobReader
    ) throws(BasaltError) -> MLXArray {
        let (rows, cols) = (spec.shape[0], spec.shape[1])
        var flat = [Float](repeating: 0, count: rows * cols)
        var rowOffset = 0
        for g in spec.groups {
            let words = try reader.readUInt32Array("\(g.key).codes")
            let scales = try reader.readFloatArray("\(g.key).scales")
            let table = try reader.readFloatArray("\(g.key).table")
            let codes = try LAMQBitStreamCodec.unpack(words, rows: g.rows, columns: g.columns, bits: g.bits)
            for r in 0 ..< g.rows {
                let sc = scales[r]
                let dstBase = (rowOffset + r) * cols
                let srcBase = r * g.columns
                for c in 0 ..< cols {
                    flat[dstBase + c] = table[Int(codes[srcBase + c])] * sc
                }
            }
            rowOffset += g.rows
        }
        let wRot = MLXArray(flat, [rows, cols])
        guard !spec.signs.isEmpty else { return wRot }
        let signs = try reader.readArray(spec.signs, cacheAlias: true, castTo: .float32)
        return try LAMQRHT.applyBackward(wRot, signs: signs)
    }
}

extension LAMQOpGraphNativeLoader {
    private static func buildTableEmbedding(
        _ spec: OpGraphMatrixSpec,
        reader: OpGraphBlobReader
    ) throws(BasaltError) -> LAMQOpGraphTableEmbedding {
        guard spec.shape.count == 2 else {
            throw .modelConfigurationInvalid(path: "embed", reason: "invalid opgraph embed shape")
        }
        let (vocabSize, hiddenSize) = (spec.shape[0], spec.shape[1])
        var bucketOfRow = [UInt16](repeating: 0, count: vocabSize)
        var localIndexOfRow = [Int32](repeating: 0, count: vocabSize)
        var buckets: [OpGraphHostBucket] = []

        for bucket in spec.buckets ?? [] {
            guard let bSpec = bucket.matrix, let group = bSpec.groups.first, bSpec.groups.count == 1 else {
                throw .modelConfigurationInvalid(path: bucket.rows, reason: "unsupported multi-group embedding bucket")
            }
            let bIdx = UInt16(buckets.count)
            let globalRows = try reader.readUInt32Array(bucket.rows)
            for (localIdx, globalRow) in globalRows.enumerated() where Int(globalRow) < vocabSize {
                bucketOfRow[Int(globalRow)] = bIdx
                localIndexOfRow[Int(globalRow)] = Int32(localIdx)
            }
            let (_, wordsData) = try reader.readData("\(group.key).codes")
            let scales = try reader.readFloatArray("\(group.key).scales")
            let table = try reader.readFloatArray("\(group.key).table")
            let signs = try reader.readArray(bSpec.signs, cacheAlias: true, castTo: .float32)
            let blocks = (group.columns + 31) / 32
            buckets.append(OpGraphHostBucket(
                kind: group.kind,
                bits: group.bits,
                stateBits: group.stateBits ?? 12,
                cols: group.columns,
                wordsPerRow: blocks * group.bits,
                signs: signs,
                wordsData: wordsData,
                scales: scales,
                table: table
            ))
        }
        return LAMQOpGraphTableEmbedding(
            embeddingCount: vocabSize,
            dimensions: hiddenSize,
            bucketOfRow: bucketOfRow,
            localIndexOfRow: localIndexOfRow,
            buckets: buckets
        )
    }

    private static func trellisFormat(bits: Int) -> LAMQFormat? {
        switch bits {
        case 1: .rtr1
        case 2: .rtr2
        case 3: .rtr3
        case 4: .rtr4
        default: nil
        }
    }
}
