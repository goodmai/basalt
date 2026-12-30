import BasaltCore
import Darwin
import Foundation
import MLX
import MLXNN

public struct CaleGramVaultScores: Sendable {
    public let vaultScores: [[[Float]]]
    public let recoveryScores: [[[Float]]]?
    public let kitReport: CaleKitVerificationReport?
    public let shardCount: Int

    public init(
        vaultScores: [[[Float]]],
        recoveryScores: [[[Float]]]? = nil,
        kitReport: CaleKitVerificationReport? = nil,
        shardCount: Int = 1
    ) {
        self.vaultScores = vaultScores
        self.recoveryScores = recoveryScores
        self.kitReport = kitReport
        self.shardCount = shardCount
    }
}

public enum CaleGramVaultIO: Sendable {
    public static let manifestFilename = "kit_manifest.json"
    public static let defaultShardFilename = "gram_vault-00001-of-00001.safetensors"
    public static let maxVaultManifestBytes = 16 * 1024 * 1024
    public static let maxVaultShardBytes = 512 * 1024 * 1024

    public static func writeVault(
        vaultScores: [[[Float]]],
        recoveryScores: [[[Float]]]? = nil,
        kitID: String,
        directory: URL,
        allowedRoots: [URL],
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> CaleKitVerificationReport {
        try validateScoreInputs(vaultScores: vaultScores, recoveryScores: recoveryScores, dtype: dtype)
        let targetDir = try CaleCartridgeManager.resolveValidatedOutputDirectory(directory, allowedRoots: allowedRoots)
        let tensors = buildVaultTensors(vaultScores: vaultScores, recoveryScores: recoveryScores, dtype: dtype)
        let shardData = try serializeVaultShard(tensors, kitID: kitID)
        let shardSHA = CanonicalManifestDigest.sha256Hex(of: shardData)
        let shardURL = targetDir.appending(component: defaultShardFilename)
        try ensureRegularOrMissing(shardURL)
        try PosixIO.writeAtomic(data: shardData, to: shardURL)
        _ = Darwin.chmod(shardURL.path, S_IRUSR | S_IWUSR)
        let records = try buildTensorRecords(shardURL: shardURL, vaultScores: vaultScores, recoveryScores: recoveryScores)
        let shardDesc = CaleKitShardDescriptor(
            relativePath: defaultShardFilename,
            byteSize: UInt64(shardData.count),
            sha256: shardSHA,
            tensors: records
        )
        let manifest = Cale32KKitManifest(
            kitID: kitID,
            contextLength: Cale32KKitVerifier.minimumContextLength,
            layerCount: vaultScores.count,
            workingMemoryOverheadBytes: 1_048_576,
            shards: [shardDesc]
        )
        let budget = UInt64(max(Int64(shardData.count) + 4_194_304, IOGPUMemoryGuard.live().hardCeilingBytes))
        let report = Cale32KKitVerifier.verify(manifest: manifest, availableMemoryBytes: budget)
        guard report.isValid else {
            let reason = report.violations.map(\.detail).joined(separator: "; ")
            throw .invalidRequestStructure(details: "cale gram vault verification failed: \(reason)")
        }
        try writeManifestAtomically(manifest, to: targetDir.appending(component: manifestFilename))
        return report
    }

    public static func loadVault(
        at rawPath: String,
        baseDir: URL,
        allowedRoots: [URL],
        availableMemoryBytes: UInt64? = nil
    ) throws(BasaltError) -> CaleGramVaultScores {
        let resolvedPath = try resolveVaultPath(rawPath, baseDir: baseDir)
        if let dirPath = try? VerifyPathPolicy.validateCheckpointDirectory(resolvedPath, allowedRoots: allowedRoots) {
            return try loadVaultDirectory(URL(fileURLWithPath: dirPath, isDirectory: true), availableMemoryBytes: availableMemoryBytes)
        }
        let fileData = try VerifyPathPolicy.readRegularFile(resolvedPath, allowedRoots: allowedRoots, maxBytes: maxVaultShardBytes)
        let arrays = try decodeSafetensors(data: fileData, path: resolvedPath)
        let parsed = try extractLayerScores(from: arrays, expectedLayers: nil, path: resolvedPath)
        return CaleGramVaultScores(vaultScores: parsed.vault, recoveryScores: parsed.recovery, kitReport: nil, shardCount: 1)
    }

    public static func verifyExportedBundle(
        at directory: URL,
        expectedPlan: CaleCarvePlan,
        donorWeights: CaleDonorMoEWeights? = nil
    ) throws(BasaltError) -> CaleCarveReloadVerification {
        let layout = try CaleNativeLoader.inspectLayout(at: directory)
        let payload = try CaleNativeLoader.loadBucketedLayers(from: directory, layout: layout)
        defer { payload.close() }
        guard payload.bucketedLayers.count == expectedPlan.layers.count else {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "cale reload layer count \(payload.bucketedLayers.count) != planned \(expectedPlan.layers.count)"
            )
        }
        guard let shardURL = layout.weightFileURLs.first else {
            throw .weightsCorrupted(path: directory.path, reason: "cale reload found no packed shard file")
        }
        let shardData = try PosixIO.readRegularFile(path: shardURL.path, maxBytes: CaleCircuitCarverMLX.maxInputSafetensorsBytes, allowSymlinks: false)
        let shardSHA = CanonicalManifestDigest.sha256Hex(of: shardData)
        let metrics = try verifyReloadedLayers(payload: payload, expectedPlan: expectedPlan, donorWeights: donorWeights, path: directory.path)
        return CaleCarveReloadVerification(
            format: layout.format.rawValue,
            reloadedLayerCount: payload.bucketedLayers.count,
            verifiedBucketCount: metrics.buckets,
            shardSHA256: shardSHA,
            maxForwardAbsError: metrics.maxAbsError
        )
    }
}

private extension CaleGramVaultIO {
    static func validateScoreInputs(
        vaultScores: [[[Float]]],
        recoveryScores: [[[Float]]]?,
        dtype: DType
    ) throws(BasaltError) {
        guard [.bfloat16, .float16, .float32].contains(dtype) else {
            throw .invalidRequestStructure(details: "cale gram vault requires bf16, fp16, or fp32 dtype")
        }
        guard let firstL = vaultScores.first, let firstE = firstL.first, !firstE.isEmpty else {
            throw .invalidRequestStructure(details: "cale gram vault scores must be non-empty")
        }
        let (experts, neurons) = (firstL.count, firstE.count)
        try validateScoreGrid(vaultScores, experts: experts, neurons: neurons, label: "gram vault")
        if let rec = recoveryScores {
            guard rec.count == vaultScores.count else {
                throw .invalidRequestStructure(details: "cale recovery vault layer count mismatch")
            }
            try validateScoreGrid(rec, experts: experts, neurons: neurons, label: "recovery vault")
        }
    }

    static func validateScoreGrid(_ grid: [[[Float]]], experts: Int, neurons: Int, label: String) throws(BasaltError) {
        for l in grid.indices {
            guard grid[l].count == experts else { throw .invalidRequestStructure(details: "cale \(label) expert mismatch at layer \(l)") }
            for e in 0 ..< experts {
                guard grid[l][e].count == neurons, grid[l][e].allSatisfy({ $0.isFinite && $0 >= 0 }) else {
                    throw .invalidRequestStructure(details: "cale \(label) invalid scores at layer \(l) expert \(e)")
                }
            }
        }
    }

    static func buildVaultTensors(
        vaultScores: [[[Float]]],
        recoveryScores: [[[Float]]]?,
        dtype: DType
    ) -> [String: MLXArray] {
        var tensors: [String: MLXArray] = [:]
        for (l, layer) in vaultScores.enumerated() {
            let key = l < 10 ? "L0\(l)" : "L\(l)"
            let flat = layer.flatMap { $0 }
            tensors["\(key).H_vault"] = MLXArray(flat, [layer.count, layer[0].count]).asType(dtype)
            if let rec = recoveryScores?[l] {
                tensors["\(key).H_rec"] = MLXArray(rec.flatMap { $0 }, [rec.count, rec[0].count]).asType(dtype)
            }
        }
        MLX.eval(Array(tensors.values))
        return tensors
    }

    static func serializeVaultShard(_ tensors: [String: MLXArray], kitID: String) throws(BasaltError) -> Data {
        do {
            return try MLX.saveToData(arrays: tensors, metadata: ["format": "cale_gram_vault_v1", "kit_id": kitID])
        } catch {
            throw .inferenceError("cale gram vault serialization failed: \(error.localizedDescription)")
        }
    }

    static func buildTensorRecords(
        shardURL: URL,
        vaultScores: [[[Float]]],
        recoveryScores: [[[Float]]]?
    ) throws(BasaltError) -> [CaleKitTensorRecord] {
        let shard = try SafetensorsShard(url: shardURL)
        var records: [CaleKitTensorRecord] = []
        for (l, layer) in vaultScores.enumerated() {
            let key = l < 10 ? "L0\(l)" : "L\(l)"
            try appendTensorRecord(name: "\(key).H_vault", layer: l, values: layer, shard: shard, into: &records)
            if let rec = recoveryScores?[l] {
                try appendTensorRecord(name: "\(key).H_rec", layer: l, values: rec, shard: shard, into: &records)
            }
        }
        return records
    }

    static func appendTensorRecord(
        name: String,
        layer: Int,
        values: [[Float]],
        shard: SafetensorsShard,
        into records: inout [CaleKitTensorRecord]
    ) throws(BasaltError) {
        guard let span = shard.span(of: name), span.offset >= 0, span.length > 0 else {
            throw .weightsCorrupted(path: name, reason: "cale gram vault missing tensor span")
        }
        var sumSq = 0.0
        var maxAbs = 0.0
        for row in values {
            for v in row {
                let d = Double(v)
                sumSq += d * d
                maxAbs = max(maxAbs, abs(d))
            }
        }
        records.append(CaleKitTensorRecord(
            name: name,
            layerIndex: layer,
            byteOffset: UInt64(span.offset),
            byteLength: UInt64(span.length),
            l2Norm: sumSq.squareRoot(),
            maxAbsValue: maxAbs
        ))
    }

    static func writeManifestAtomically(_ manifest: Cale32KKitManifest, to url: URL) throws(BasaltError) {
        try ensureRegularOrMissing(url)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data: Data
        do { data = try encoder.encode(manifest) }
        catch { throw .inferenceError("cale gram vault manifest encode failed: \(error.localizedDescription)") }
        try PosixIO.writeAtomic(data: data, to: url)
        _ = Darwin.chmod(url.path, S_IRUSR | S_IWUSR)
    }

    static func ensureRegularOrMissing(_ url: URL) throws(BasaltError) {
        var st = Darwin.stat()
        if Darwin.lstat(url.path, &st) == 0, (st.st_mode & S_IFMT) != S_IFREG {
            throw .invalidRequestStructure(details: "cale gram vault refuses non-regular destination '\(url.lastPathComponent)'")
        }
    }
}

private extension CaleGramVaultIO {
    static func resolveVaultPath(_ rawPath: String, baseDir: URL) throws(BasaltError) -> String {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\\"),
              !trimmed.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }),
              !trimmed.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .invalidRequestStructure(details: "cale: unsafe gram_vault_path '\(rawPath)'")
        }
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") { return trimmed }
        return baseDir.appending(path: trimmed).standardizedFileURL.path
    }

    static func loadVaultDirectory(_ dir: URL, availableMemoryBytes: UInt64?) throws(BasaltError) -> CaleGramVaultScores {
        let manifestURL = dir.appending(component: manifestFilename)
        var st = Darwin.stat()
        if Darwin.lstat(manifestURL.path, &st) == 0 {
            guard (st.st_mode & S_IFMT) == S_IFREG else {
                throw .modelConfigurationInvalid(path: manifestURL.path, reason: "cale: kit_manifest.json must be regular file")
            }
            return try loadVerifiedKitDirectory(dir, manifestURL: manifestURL, availableMemoryBytes: availableMemoryBytes)
        }
        let entries: [String]
        do { entries = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasSuffix(".safetensors") }.sorted() }
        catch { throw .modelConfigurationInvalid(path: dir.path, reason: "cale: failed to list gram vault directory") }
        guard !entries.isEmpty else { throw .modelConfigurationInvalid(path: dir.path, reason: "cale: gram vault directory has no safetensors shards") }
        var merged: [String: MLXArray] = [:]
        for name in entries {
            let shardURL = dir.appending(component: name)
            let data = try readContainedVaultFile(shardURL, under: dir)
            for (k, v) in try decodeSafetensors(data: data, path: shardURL.path) { merged[k] = v }
        }
        let parsed = try extractLayerScores(from: merged, expectedLayers: nil, path: dir.path)
        return CaleGramVaultScores(vaultScores: parsed.vault, recoveryScores: parsed.recovery, kitReport: nil, shardCount: entries.count)
    }

    static func loadVerifiedKitDirectory(
        _ dir: URL,
        manifestURL: URL,
        availableMemoryBytes: UInt64?
    ) throws(BasaltError) -> CaleGramVaultScores {
        let manifestData = try PosixIO.readRegularFile(path: manifestURL.path, maxBytes: maxVaultManifestBytes, allowSymlinks: false)
        let manifest: Cale32KKitManifest
        do { manifest = try JSONDecoder().decode(Cale32KKitManifest.self, from: manifestData) }
        catch { throw .modelConfigurationInvalid(path: manifestURL.path, reason: "cale: invalid kit_manifest.json: \(error.localizedDescription)") }
        let avail = availableMemoryBytes ?? UInt64(max(Int64(1_073_741_824), IOGPUMemoryGuard.live().hardCeilingBytes))
        let report = Cale32KKitVerifier.verify(manifest: manifest, availableMemoryBytes: avail)
        guard report.isValid else {
            let detail = report.violations.map(\.detail).joined(separator: "; ")
            throw .modelConfigurationInvalid(path: manifestURL.path, reason: "cale: 32K kit verification failed: \(detail)")
        }
        var merged: [String: MLXArray] = [:]
        for shard in manifest.shards {
            let shardURL = dir.appending(path: shard.relativePath)
            let data = try readContainedVaultFile(shardURL, under: dir)
            guard UInt64(data.count) == shard.byteSize else {
                throw .weightsCorrupted(path: shardURL.path, reason: "cale: gram vault shard size mismatch")
            }
            if let expectedSHA = shard.sha256 {
                guard CanonicalManifestDigest.sha256Hex(of: data) == expectedSHA.lowercased() else {
                    throw .weightsCorrupted(path: shardURL.path, reason: "cale: gram vault shard SHA-256 mismatch")
                }
            }
            for (k, v) in try decodeSafetensors(data: data, path: shardURL.path) { merged[k] = v }
        }
        let parsed = try extractLayerScores(from: merged, expectedLayers: manifest.layerCount, path: dir.path)
        return CaleGramVaultScores(vaultScores: parsed.vault, recoveryScores: parsed.recovery, kitReport: report, shardCount: manifest.shards.count)
    }

    static func readContainedVaultFile(_ fileURL: URL, under dir: URL) throws(BasaltError) -> Data {
        guard let rootCan = HubPathContainment.canonicalPath(dir.path),
              HubPathContainment.hasRealIntermediateDirectories(fileURL, under: dir) else {
            throw .invalidRequestStructure(details: "cale: gram vault shard escapes root directory")
        }
        let fd = try PosixIO.openRegularReadOnly(path: fileURL.path, allowSymlinks: false)
        let before = try fd.stat()
        let data = try fd.readAll(maxBytes: maxVaultShardBytes, path: fileURL.path)
        let after = try fd.stat()
        fd.close()
        guard let fileCan = HubPathContainment.canonicalPath(fileURL.path),
              fileCan.hasPrefix(rootCan.hasSuffix("/") ? rootCan : rootCan + "/"),
              after.st_size == before.st_size, after.st_ino == before.st_ino, after.st_dev == before.st_dev else {
            throw .weightsCorrupted(path: fileURL.path, reason: "cale: gram vault shard modified or escaped root")
        }
        return data
    }
}

private extension CaleGramVaultIO {
    static func decodeSafetensors(data: Data, path: String) throws(BasaltError) -> [String: MLXArray] {
        do { return try MLX.loadArrays(data: data, stream: .cpu) }
        catch { throw .weightsCorrupted(path: path, reason: "cale: failed to decode gram vault safetensors: \(error.localizedDescription)") }
    }

    static func extractLayerScores(
        from arrays: [String: MLXArray],
        expectedLayers: Int?,
        path: String
    ) throws(BasaltError) -> (vault: [[[Float]]], recovery: [[[Float]]]?) {
        let indices = Set(arrays.keys.compactMap(parseVaultLayerIndex)).sorted()
        guard !indices.isEmpty, indices == Array(0 ..< indices.count),
              expectedLayers == nil || indices.count == expectedLayers else {
            throw .weightsCorrupted(path: path, reason: "cale: gram vault layers must be contiguous 0..<L")
        }
        var vaultOut: [[[Float]]] = []
        var recOut: [[[Float]]] = []
        var hasRecovery = false
        for l in indices {
            guard let vaultTensor = lookupVaultTensor(in: arrays, layer: l, roles: ["H_vault", "gram_diag", "vault_scores", "gram_factor"]) else {
                throw .weightsCorrupted(path: path, reason: "cale: gram vault missing layer \(l) vault tensor")
            }
            vaultOut.append(try tensorToExpertScores(vaultTensor, layer: l, label: "H_vault"))
            if let recTensor = lookupVaultTensor(in: arrays, layer: l, roles: ["H_rec", "recovery_gram", "recovery_scores"]) {
                hasRecovery = true
                recOut.append(try tensorToExpertScores(recTensor, layer: l, label: "H_rec"))
            }
        }
        if hasRecovery, recOut.count != vaultOut.count {
            throw .weightsCorrupted(path: path, reason: "cale: recovery gram vault must cover all layers or none")
        }
        return (vaultOut, hasRecovery ? recOut : nil)
    }

    static func tensorToExpertScores(_ tensor: MLXArray, layer: Int, label: String) throws(BasaltError) -> [[Float]] {
        guard [.float16, .bfloat16, .float32].contains(tensor.dtype) else {
            throw .weightsCorrupted(path: "\(label)[\(layer)]", reason: "cale: unsupported gram tensor dtype \(tensor.dtype)")
        }
        let matrix: MLXArray
        if tensor.ndim == 2 {
            matrix = tensor.asType(.float32)
        } else if tensor.ndim == 3 {
            let f32 = tensor.asType(.float32)
            matrix = (f32 * f32).sum(axis: 1)
        } else {
            throw .weightsCorrupted(path: "\(label)[\(layer)]", reason: "cale: gram tensor rank \(tensor.ndim) must be 2 or 3")
        }
        let valid = (MLX.isFinite(matrix) .&& (matrix .>= Float(0))).all()
        MLX.eval(matrix, valid)
        guard valid.item(Bool.self) else {
            throw .weightsCorrupted(path: "\(label)[\(layer)]", reason: "cale: non-finite or negative gram vault energy")
        }
        let (experts, neurons) = (matrix.dim(0), matrix.dim(1))
        let flat = matrix.asArray(Float.self)
        return (0 ..< experts).map { e in (0 ..< neurons).map { c in let v = flat[e * neurons + c]; return v == 0.0 ? 0.0 : v } }
    }

    static func lookupVaultTensor(in map: [String: MLXArray], layer: Int, roles: [String]) -> MLXArray? {
        let s = layer < 10 ? "L0\(layer)" : "L\(layer)"
        for role in roles {
            for key in ["\(s).\(role)", "L\(layer).\(role)", "layers.\(layer).\(role)"] {
                if let found = map[key] { return found }
            }
        }
        return nil
    }

    static func parseVaultLayerIndex(_ key: String) -> Int? {
        let validRoles: Set<String> = ["H_vault", "gram_diag", "vault_scores", "gram_factor"]
        if key.hasPrefix("L"), let dot = key.firstIndex(of: ".") {
            guard validRoles.contains(String(key[key.index(after: dot)...])) else { return nil }
            let digits = key[key.index(after: key.startIndex) ..< dot]
            return !digits.isEmpty && digits.allSatisfy({ $0.isASCII && $0.isNumber }) ? Int(digits) : nil
        }
        let parts = key.split(separator: ".")
        if parts.count == 3, parts[0] == "layers", validRoles.contains(String(parts[2])), let idx = Int(parts[1]), idx >= 0 { return idx }
        return nil
    }
}

private extension CaleGramVaultIO {
    static func verifyReloadedLayers(
        payload: CaleLoadedPayload,
        expectedPlan: CaleCarvePlan,
        donorWeights: CaleDonorMoEWeights?,
        path: String
    ) throws(BasaltError) -> (buckets: Int, maxAbsError: Double?) {
        var totalBuckets = 0
        var maxErr: Double?
        for layerPlan in expectedPlan.layers {
            guard let module = payload.bucketedLayers[layerPlan.layerIndex] else {
                throw .weightsCorrupted(path: path, reason: "cale reload missing layer \(layerPlan.layerIndex)")
            }
            guard module.buckets.count == layerPlan.buckets.count else {
                throw .weightsCorrupted(path: path, reason: "cale reload bucket count mismatch at layer \(layerPlan.layerIndex)")
            }
            totalBuckets += module.buckets.count
            let err = try probeReloadedLayer(module: module, layerPlan: layerPlan, donorLayer: donorWeights?.layers[layerPlan.layerIndex])
            if let err { maxErr = max(maxErr ?? 0.0, err) }
        }
        return (totalBuckets, maxErr)
    }

    static func probeReloadedLayer(
        module: BucketedRaggedSwitchGLU,
        layerPlan: CaleCarveLayerPlan,
        donorLayer: CaleDonorLayerWeights?
    ) throws(BasaltError) -> Double? {
        let hidden = module.hiddenSize
        let numExperts = module.numExperts
        let xVals = (0 ..< (2 * hidden)).map { Float(($0 % 11) - 5) * 0.08 }
        let x = MLXArray(xVals, [1, 2, hidden]).asType(.bfloat16)
        let e0 = Int32(0)
        let e1 = Int32(min(1, max(0, numExperts - 1)))
        let indices = MLXArray([e0, e1, e1, e0], [1, 2, 2])
        let weights = MLXArray([Float(0.6), 0.4, 0.5, 0.5], [1, 2, 2]).asType(.bfloat16)
        let out = module(x, topkIndices: indices, topkWeights: weights).asType(.float32)
        let finite = MLX.isFinite(out).all()
        MLX.eval(out, finite)
        guard out.shape == [1, 2, hidden], finite.item(Bool.self) else {
            throw .weightsCorrupted(path: "L\(layerPlan.layerIndex)", reason: "cale reload produced non-finite output")
        }
        guard let donorLayer else { return nil }
        let ref = maskedDenseReference(x: x.asType(.float32), indices: [Int(e0), Int(e1), Int(e1), Int(e0)], weights: [0.6, 0.4, 0.5, 0.5], layerPlan: layerPlan, donor: donorLayer)
        let diff = MLX.max(MLX.abs(out - ref))
        MLX.eval(diff)
        let value = Double(diff.item(Float.self))
        guard value.isFinite else { throw .weightsCorrupted(path: "L\(layerPlan.layerIndex)", reason: "cale reload parity diff non-finite") }
        return value
    }

    static func maskedDenseReference(
        x: MLXArray,
        indices: [Int],
        weights: [Float],
        layerPlan: CaleCarveLayerPlan,
        donor: CaleDonorLayerWeights
    ) -> MLXArray {
        let hidden = donor.gateProj.dim(2)
        var tokenOutputs: [MLXArray] = []
        for t in 0 ..< 2 {
            let xt = x[0, t].reshaped(1, hidden)
            var accum = MLXArray.zeros([1, hidden], dtype: .float32)
            for k in 0 ..< 2 {
                let e = indices[t * 2 + k]
                let w = weights[t * 2 + k]
                let kept = (0 ..< layerPlan.activeMasks[e].count).filter { layerPlan.activeMasks[e][$0] }
                guard !kept.isEmpty else { continue }
                let idxArr = MLXArray(kept.map(Int32.init))
                let g = donor.gateProj[e].take(idxArr, axis: 0).asType(.float32)
                let u = donor.upProj[e].take(idxArr, axis: 0).asType(.float32)
                let d = donor.downProj[e].take(idxArr, axis: 1).asType(.float32)
                let act = MLXNN.silu(MLX.matmul(xt, g.T)) * MLX.matmul(xt, u.T)
                accum = accum + MLX.matmul(act, d.T) * w
            }
            tokenOutputs.append(accum)
        }
        return MLX.stacked(tokenOutputs, axis: 1)
    }
}

extension CaleCircuitCarverMLX {
    public static func executeFromSpecFile(
        request: CaleSurgeryCarveRequest,
        allowedRoots: [URL],
        fallbackDonor: CaleDonorMoEWeights? = nil
    ) throws(BasaltError) -> (report: CaleCarveExecutionReport, response: CaleSurgeryCarveResponse) {
        let carveSpec = try loadSpec(from: request.specPath, allowedRoots: allowedRoots)
        let carveMode = try parseCarveModeString(request.mode)
        let defaultFloor = carveMode == .specialist6B ? 2 : 0
        let config = CaleCarveConfig(
            mode: carveMode,
            floorPerExpert: carveSpec.floorPerExpert ?? defaultFloor,
            accordionFlat: carveSpec.accordionFlat ?? true,
            bucketWidths: carveSpec.bucketWidths ?? CaleCarveConfig.defaultBucketWidths,
            recoveryAlpha: carveSpec.recoveryAlpha ?? CaleCarveConfig.defaultRecoveryAlpha
        )
        let auditReport = try auditOverlap(spec: carveSpec)
        if request.auditOnly {
            let report = CaleCarveExecutionReport(alias: carveSpec.alias, mode: config.mode, auditOnly: true, auditReport: auditReport)
            return (report, makeSurgeryResponse(from: report))
        }
        guard let rawOut = request.outDir, !rawOut.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "cale: out_dir is required unless audit_only is true")
        }
        let resolved = try resolveSpecDonorAndVault(spec: carveSpec, specPath: request.specPath, allowedRoots: allowedRoots, fallbackDonor: fallbackDonor)
        let outURL = URL(fileURLWithPath: (rawOut as NSString).expandingTildeInPath, isDirectory: true)
        var report = try carve(
            spec: carveSpec, donorWeights: resolved.donor, config: config,
            auditOnly: false, outputDirectory: outURL, allowedRoots: allowedRoots
        )
        report.gramVaultVerified = resolved.vaultVerified
        if request.verifyReload, let plan = report.plan, let artifacts = report.artifacts {
            report.reloadVerification = try CaleGramVaultIO.verifyExportedBundle(
                at: URL(fileURLWithPath: artifacts.outputDirectory, isDirectory: true),
                expectedPlan: plan,
                donorWeights: resolved.donor
            )
        }
        return (report, makeSurgeryResponse(from: report))
    }

    private static func resolveSpecDonorAndVault(
        spec: CaleCarveSpec,
        specPath: String,
        allowedRoots: [URL],
        fallbackDonor: CaleDonorMoEWeights?
    ) throws(BasaltError) -> (donor: CaleDonorMoEWeights, vaultVerified: Bool) {
        let baseDir = URL(fileURLWithPath: specPath).deletingLastPathComponent()
        var vaultScores: CaleGramVaultScores?
        if let vaultPath = spec.gramVaultPath {
            vaultScores = try CaleGramVaultIO.loadVault(at: vaultPath, baseDir: baseDir, allowedRoots: allowedRoots)
        }
        let baseDonor: CaleDonorMoEWeights
        if spec.donorWeightsPath != nil {
            baseDonor = try loadDonorWeights(from: spec, specPath: specPath, allowedRoots: allowedRoots)
        } else if let fallbackDonor {
            baseDonor = fallbackDonor
        } else {
            throw .invalidRequestStructure(details: "cale: spec missing donor_weights_path and no live MoE donor loaded")
        }
        guard let vaultScores else { return (baseDonor, false) }
        let donorWithVault = CaleDonorMoEWeights(
            layers: baseDonor.layers.map { CaleDonorLayerWeights(gateProj: $0.gateProj, upProj: $0.upProj, downProj: $0.downProj) },
            expertScores: vaultScores.vaultScores,
            recoveryScores: vaultScores.recoveryScores ?? baseDonor.recoveryScores
        )
        return (donorWithVault, true)
    }

    private static func parseCarveModeString(_ raw: String?) throws(BasaltError) -> CaleCarveMode {
        guard let raw else { return .specialist6B }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines) {
        case "specialist_6b": return .specialist6B
        case "micro_jev_0p5": return .microJev0p5
        case "micro_jev_0p1": return .microJev0p1
        default: throw .invalidRequestStructure(details: "cale: unsupported carve mode '\(raw)'")
        }
    }

    private static func makeSurgeryResponse(from report: CaleCarveExecutionReport) -> CaleSurgeryCarveResponse {
        let artifacts = CaleSurgeryCarveArtifactSummary(
            outputDirectory: report.outputDirectory, safetensorsPath: report.safetensorsPath,
            manifestPath: report.manifestPath, packedTensorCount: report.packedTensorCount, safetensorsBytes: report.safetensorsBytes
        )
        let output = CaleSurgeryCarveOutputSummary(
            maskSHA256: report.plan?.maskSHA256, deletedPct: report.plan?.cartridgeMeta.budget.deletedPct,
            artifacts: artifacts, gramVaultVerified: report.gramVaultVerified, reloadVerification: report.reloadVerification
        )
        return CaleSurgeryCarveResponse(
            alias: report.alias, mode: report.mode.modeIdentifier,
            auditOnly: report.auditOnly, auditReport: report.auditReport, output: output
        )
    }
}
