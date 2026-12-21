import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct FWEMDirectoryInspection: Sendable, Equatable {
    public let config: FWEMCheckpointConfig
    public let safetensorsURL: URL
    public let tensorCount: Int
    public let fileSizeBytes: Int64
}

public enum FWEMLoader {
    private static let maxConfigBytes: Int64 = 256 * 1024
    private static let maxSafetensorsBytes: Int64 = 8 * 1024 * 1024 * 1024
    private static let maxSnapshotCount = 1_000_000_000
    private static let allowedSnapshotDTypes: Set<String> = ["F32", "BF16", "F16"]

    public static func inspectDirectory(at directory: URL) throws(BasaltError) -> FWEMDirectoryInspection {
        let configURL = directory.appendingPathComponent("config.json")
        let configData = try readSafeRegularFile(at: configURL, maxBytes: maxConfigBytes)
        let config: FWEMCheckpointConfig
        do {
            config = try JSONDecoder().decode(FWEMCheckpointConfig.self, from: configData)
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "Invalid FWEM config.json: \(error)")
        }
        guard config.format == FWEMCheckpointConfig.supportedFormat else {
            throw .modelConfigurationInvalid(
                path: configURL.path,
                reason: "Unsupported FWEM checkpoint format '\(config.format)'"
            )
        }
        let weightsURL = directory.appendingPathComponent("model.safetensors")
        let (header, identity) = try readSafetensorsHeaderSafe(at: weightsURL, maxBytes: maxSafetensorsBytes)
        return FWEMDirectoryInspection(
            config: config,
            safetensorsURL: weightsURL,
            tensorCount: header.tensors.count,
            fileSizeBytes: identity.size
        )
    }

    public static func loadAndAttach(
        from directory: URL,
        to model: any LanguageModel,
        options: FWEMRuntimeOptions
    ) throws(BasaltError) -> FWEMRuntime {
        let validatedOptions = try options.validated()
        let inspection = try inspectDirectory(at: directory)
        let (embedPath, originalEmbed) = try locateEmbedding(in: model)
        let (_, hiddenSize) = originalEmbed.shape
        let geometry = try inspection.config.validated(hiddenSize: hiddenSize)
        let readLimits = try inspection.config.resolvedReadLimits(options: validatedOptions)

        let rawTensors = try loadSafetensorsVerified(at: inspection.safetensorsURL, maxBytes: maxSafetensorsBytes).arrays
        let split = try splitTensors(rawTensors, model: model, path: inspection.safetensorsURL.path)
        let writer = FWEMWriterModule(config: inspection.config.model, geometry: geometry)
        let reader = FWEMReaderModule(hiddenSize: hiddenSize)
        do {
            try writer.update(parameters: ModuleParameters.unflattened(split.writer), verify: .all)
            try reader.update(parameters: ModuleParameters.unflattened(split.reader), verify: .all)
        } catch {
            throw .modelConfigurationInvalid(path: directory.path, reason: "FWEM weight mismatch: \(error)")
        }
        eval(writer.parameters().flattened().map(\.1) + reader.parameters().flattened().map(\.1))

        let loraApplied = try applyLoRAIfPresent(
            split.lora,
            config: inspection.config.model,
            to: model,
            path: directory.path
        )
        let rms = FWEMInjectedEmbedding.measureTokenEmbeddingRMS(originalEmbed)
        let injected = FWEMInjectedEmbedding(wrapping: originalEmbed)
        PHMAdapterApplicator.updateLeafModules(in: model, updates: [(embedPath, injected)])
        model.invalidateCompiledTraces()

        let runtime = FWEMRuntime(
            spec: FWEMRuntimeSpec(
                config: inspection.config,
                geometry: geometry,
                options: validatedOptions,
                readLimits: readLimits
            ),
            writer: writer,
            reader: reader,
            backbone: FWEMAttachedBackbone(
                embeddingPath: embedPath,
                injectedEmbedding: injected,
                tokenEmbeddingRMS: rms,
                loraApplied: loraApplied
            )
        )
        do {
            try verifyBackboneHiddenStateSupport(on: model, hiddenSize: hiddenSize)
        } catch {
            runtime.detach(from: model)
            throw error
        }
        return runtime
    }

    public static func saveMemoryState(_ state: FWEMMemoryState, to url: URL) throws(BasaltError) {
        let dir = url.deletingLastPathComponent()
        let tempURL = dir.appendingPathComponent(".fwem-\(UUID().uuidString).safetensors")
        let metadata: [String: String] = [
            "format": "fwem-memory-v1",
            "hidden_size": "\(state.geometry.hiddenSize)",
            "neuron_count": "\(state.geometry.neuronCount)",
            "precision": state.precision.rawValue,
            "write_count": "\(state.writeCount)",
            "evicted_tokens": "\(state.evictedTokens)",
        ]
        do {
            try save(arrays: ["w1": state.w1, "w2": state.w2], metadata: metadata, url: tempURL)
            if FileManager.default.fileExists(atPath: url.path) {
                _ = try FileManager.default.replaceItemAt(url, withItemAt: tempURL)
            } else {
                try FileManager.default.moveItem(at: tempURL, to: url)
            }
        } catch {
            try? FileManager.default.removeItem(at: tempURL)
            throw .inferenceHardwareFailure(reason: "Failed to save FWEM memory snapshot: \(error)")
        }
    }

    public static func loadMemoryState(
        from url: URL,
        geometry: FWEMValidatedGeometry,
        precision: FWEMStatePrecision
    ) throws(BasaltError) -> FWEMMemoryState {
        let maxBytes = Int64(geometry.memoryBytes(for: .float32)) + 64 * 1024
        let loaded = try loadSafetensorsVerified(at: url, maxBytes: maxBytes)
        let (writeCount, evictedTokens) = try validateSnapshotHeader(loaded.header, geometry: geometry, path: url.path)
        guard let rawW1 = loaded.arrays["w1"], let rawW2 = loaded.arrays["w2"] else {
            throw .modelConfigurationInvalid(path: url.path, reason: "FWEM memory snapshot missing w1 or w2")
        }
        try requireFiniteTensors(rawW1, rawW2, path: url.path, stage: "raw snapshot")
        let dtype: DType = precision == .float32 ? .float32 : .bfloat16
        let w1 = rawW1.asType(dtype)
        let w2 = rawW2.asType(dtype)
        eval(w1, w2)
        try requireFiniteTensors(w1, w2, path: url.path, stage: "converted \(precision.rawValue) snapshot")
        return FWEMMemoryState(
            w1: w1,
            w2: w2,
            geometry: geometry,
            precision: precision,
            writeCount: writeCount,
            evictedTokens: evictedTokens
        )
    }
}

extension FWEMLoader {
    private struct SplitTensors {
        var writer: [String: MLXArray]
        var reader: [String: MLXArray]
        var lora: [String: MLXArray]
    }

    private static func verifyBackboneHiddenStateSupport(
        on model: any LanguageModel,
        hiddenSize: Int
    ) throws(BasaltError) {
        let probeCache: [any KVCache]
        do {
            probeCache = try model.newCache(parameters: nil)
        } catch {
            throw .modelConfigurationInvalid(path: "fwem", reason: "Backbone failed cache allocation during FWEM probe: \(error)")
        }
        var lmState = LMOutput.State()
        lmState[mtpEmitFlagKey] = true
        let output = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped([1, 1])), cache: probeCache, state: lmState)
        guard let hidden = output.state?[mtpLastHiddenStatesKey],
              hidden.ndim == 3,
              hidden.dim(2) == hiddenSize else {
            throw .modelConfigurationInvalid(
                path: "fwem",
                reason: "Backbone model does not emit post-norm hidden states via mtpLastHiddenStatesKey with width \(hiddenSize)"
            )
        }
        eval(hidden)
    }

    private static func validateSnapshotHeader(
        _ header: ModelInspector.SafetensorsHeader,
        geometry: FWEMValidatedGeometry,
        path: String
    ) throws(BasaltError) -> (writeCount: Int, evictedTokens: Int) {
        guard header.metadata["format"] == "fwem-memory-v1" else {
            throw .modelConfigurationInvalid(path: path, reason: "FWEM memory snapshot missing format=fwem-memory-v1")
        }
        if let rawPrecision = header.metadata["precision"], FWEMStatePrecision(rawValue: rawPrecision) == nil {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid FWEM snapshot precision '\(rawPrecision)'")
        }
        guard header.tensors.count == 2,
              let t1 = header.tensors["w1"],
              let t2 = header.tensors["w2"],
              t1.shape == [geometry.neuronCount, geometry.hiddenSize],
              t2.shape == [geometry.hiddenSize, geometry.neuronCount],
              allowedSnapshotDTypes.contains(t1.dtype),
              allowedSnapshotDTypes.contains(t2.dtype) else {
            throw .modelConfigurationInvalid(path: path, reason: "FWEM memory snapshot tensor keys, shapes, or float dtypes invalid")
        }
        let writeCount = try parseBoundedCount(header.metadata["write_count"], name: "write_count", path: path)
        let evictedTokens = try parseBoundedCount(header.metadata["evicted_tokens"], name: "evicted_tokens", path: path)
        return (writeCount, evictedTokens)
    }

    private static func parseBoundedCount(_ raw: String?, name: String, path: String) throws(BasaltError) -> Int {
        guard let raw else { return 0 }
        guard let value = Int(raw), value >= 0, value <= maxSnapshotCount else {
            throw .modelConfigurationInvalid(path: path, reason: "FWEM snapshot \(name) '\(raw)' out of allowed range 0...\(maxSnapshotCount)")
        }
        return value
    }

    private static func requireFiniteTensors(_ a: MLXArray, _ b: MLXArray, path: String, stage: String) throws(BasaltError) {
        let af = a.asType(.float32)
        let bf = b.asType(.float32)
        let okA = all(logicalNot(isNaN(af)) .&& logicalNot(isInf(af)))
        let okB = all(logicalNot(isNaN(bf)) .&& logicalNot(isInf(bf)))
        eval(okA, okB)
        guard okA.item(Bool.self) && okB.item(Bool.self) else {
            throw .weightsCorrupted(path: path, reason: "Non-finite values in FWEM \(stage)")
        }
    }
}

extension FWEMLoader {
    private static func locateEmbedding(in model: any LanguageModel) throws(BasaltError) -> (String, Embedding) {
        for (path, module) in model.namedModules() {
            guard path == "embed_tokens" || path.hasSuffix(".embed_tokens") else { continue }
            if let existing = module as? FWEMInjectedEmbedding {
                throw .invalidRequestStructure(details: "FWEM runtime is already attached at \(path); detach first (\(existing.shape.1))")
            }
            if let embed = module as? Embedding {
                return (path, embed)
            }
        }
        throw .modelConfigurationInvalid(path: "fwem", reason: "Backbone model has no embed_tokens Embedding module")
    }

    private static func splitTensors(
        _ raw: [String: MLXArray],
        model: any LanguageModel,
        path: String
    ) throws(BasaltError) -> SplitTensors {
        let modelModules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var writer: [String: MLXArray] = [:]
        var reader: [String: MLXArray] = [:]
        var lora: [String: MLXArray] = [:]

        for (key, tensor) in raw {
            if let mapped = mapWriterKey(key) {
                writer[mapped] = tensor
            } else if key.hasPrefix("reader.") {
                reader[String(key.dropFirst("reader.".count))] = tensor
            } else if key.hasPrefix("lora.") {
                let (loraKey, transposed) = try mapLoRAEntry(key: key, tensor: tensor, modules: modelModules, path: path)
                lora[loraKey] = transposed
            }
        }
        return SplitTensors(writer: writer, reader: reader, lora: lora)
    }

    private static func mapWriterKey(_ key: String) -> String? {
        guard key.hasPrefix("writer.") else { return nil }
        let suffix = String(key.dropFirst("writer.".count))
        if suffix.hasPrefix("emb.0.") { return "emb0." + suffix.dropFirst("emb.0.".count) }
        if suffix.hasPrefix("emb.2.") { return "emb2." + suffix.dropFirst("emb.2.".count) }
        if suffix.hasPrefix("head.0.") { return "head0." + suffix.dropFirst("head.0.".count) }
        if suffix.hasPrefix("head.2.") { return "head2." + suffix.dropFirst("head.2.".count) }
        if suffix.hasPrefix("layers.") { return suffix }
        return nil
    }

    private static func mapLoRAEntry(
        key: String,
        tensor: MLXArray,
        modules: [String: Module],
        path: String
    ) throws(BasaltError) -> (String, MLXArray) {
        let dotted = String(key.dropFirst("lora.".count)).replacingOccurrences(of: "/", with: ".")
        let suffixes: [(String, String)] = [
            (".lora_A.default.weight", ".lora_a"),
            (".lora_B.default.weight", ".lora_b"),
            (".lora_A.weight", ".lora_a"),
            (".lora_B.weight", ".lora_b"),
        ]
        for (sourceSuffix, targetSuffix) in suffixes where dotted.hasSuffix(sourceSuffix) {
            let base = String(dotted.dropLast(sourceSuffix.count))
            let resolved: String
            if modules[base] is Linear {
                resolved = base
            } else if modules["language_model.\(base)"] is Linear {
                resolved = "language_model.\(base)"
            } else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "FWEM LoRA target '\(base)' not found as Linear in backbone model"
                )
            }
            guard tensor.ndim == 2 else {
                throw .modelConfigurationInvalid(path: path, reason: "FWEM LoRA tensor '\(key)' must be 2D")
            }
            return (resolved + targetSuffix, tensor.transposed())
        }
        throw .modelConfigurationInvalid(path: path, reason: "Unsupported FWEM LoRA key '\(key)'")
    }

    private static func applyLoRAIfPresent(
        _ loraTensors: [String: MLXArray],
        config: FWEMModelConfig,
        to model: any LanguageModel,
        path: String
    ) throws(BasaltError) -> Bool {
        guard !loraTensors.isEmpty else { return false }
        guard config.lora > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "FWEM checkpoint has LoRA tensors but config.lora == 0")
        }
        let loraConfig = LoRAConfiguration(
            numLayers: loraTensors.count / 2,
            fineTuneType: .lora,
            loraParameters: .init(rank: config.lora, scale: config.loraScale, keys: [])
        )
        let params = ModuleParameters.unflattened(loraTensors)
        do {
            try ExtendedLoRAContainer.apply(configuration: loraConfig, parameters: params, to: model)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .weightsCorrupted(path: path, reason: "Failed to apply FWEM LoRA adapter: \(error)")
        }
        PHMAdapterApplicator.reFreezeQuantizedModules(in: model)
        return true
    }
}

extension FWEMLoader {
    private struct FileIdentity: Equatable {
        let dev: dev_t
        let ino: ino_t
        let size: Int64
        let mtimeSec: Int
        let mtimeNsec: Int
    }

    private static func openSafeRegularFile(at url: URL, maxBytes: Int64) throws(BasaltError) -> (fd: Int32, identity: FileIdentity) {
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            let reason = errno == ELOOP ? "Refusing symlink at \(url.lastPathComponent)" : "Unreadable file at \(url.path)"
            throw .modelConfigurationInvalid(path: url.path, reason: reason)
        }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            close(fd)
            throw .modelConfigurationInvalid(path: url.path, reason: "Expected regular file at \(url.lastPathComponent)")
        }
        let size = Int64(st.st_size)
        guard size > 0, size <= maxBytes else {
            close(fd)
            throw .modelConfigurationInvalid(path: url.path, reason: "File size \(size) out of allowed bounds (1...\(maxBytes))")
        }
        let identity = FileIdentity(
            dev: st.st_dev,
            ino: st.st_ino,
            size: size,
            mtimeSec: st.st_mtimespec.tv_sec,
            mtimeNsec: st.st_mtimespec.tv_nsec
        )
        return (fd, identity)
    }

    private static func readExact(fd: Int32, count: Int, url: URL) throws(BasaltError) -> Data {
        var data = Data(count: count)
        let bytesRead = data.withUnsafeMutableBytes { buf -> Int in
            guard let base = buf.baseAddress else { return -1 }
            var total = 0
            while total < count {
                let n = read(fd, base.advanced(by: total), count - total)
                if n <= 0 { return n }
                total += n
            }
            return total
        }
        guard bytesRead == count else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Short read while reading \(url.lastPathComponent)")
        }
        return data
    }

    private static func readSafeRegularFile(at url: URL, maxBytes: Int64) throws(BasaltError) -> Data {
        let opened = try openSafeRegularFile(at: url, maxBytes: maxBytes)
        defer { close(opened.fd) }
        let data = try readExact(fd: opened.fd, count: Int(opened.identity.size), url: url)
        try verifyFileUnchanged(fd: opened.fd, expected: opened.identity, url: url)
        return data
    }

    private static func readSafetensorsHeaderSafe(
        at url: URL,
        maxBytes: Int64
    ) throws(BasaltError) -> (header: ModelInspector.SafetensorsHeader, identity: FileIdentity) {
        let opened = try openSafeRegularFile(at: url, maxBytes: maxBytes)
        defer { close(opened.fd) }
        guard opened.identity.size >= 8 else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Safetensors file too small")
        }
        let prefix = try readExact(fd: opened.fd, count: 8, url: url)
        guard let headerLen = ModelInspector.safetensorsHeaderLength(prefix, fileSize: opened.identity.size) else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid or corrupted safetensors header")
        }
        let headerData = try readExact(fd: opened.fd, count: headerLen, url: url)
        switch ModelInspector.parseSafetensorsHeader(headerData, fileSize: opened.identity.size) {
        case .success(let parsed):
            return (parsed, opened.identity)
        case .failure(let problem):
            throw .modelConfigurationInvalid(path: url.path, reason: problem.message)
        }
    }

    static func loadSafetensorsVerified(
        at url: URL,
        maxBytes: Int64,
        afterStage: (() -> Void)? = nil
    ) throws(BasaltError) -> (header: ModelInspector.SafetensorsHeader, arrays: [String: MLXArray]) {
        let opened = try openSafeRegularFile(at: url, maxBytes: maxBytes)
        defer { close(opened.fd) }
        guard opened.identity.size >= 8 else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Safetensors file too small")
        }
        let prefix = try readExact(fd: opened.fd, count: 8, url: url)
        guard let headerLen = ModelInspector.safetensorsHeaderLength(prefix, fileSize: opened.identity.size) else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid or corrupted safetensors header")
        }
        let headerData = try readExact(fd: opened.fd, count: headerLen, url: url)
        let header: ModelInspector.SafetensorsHeader
        switch ModelInspector.parseSafetensorsHeader(headerData, fileSize: opened.identity.size) {
        case .success(let parsed):
            header = parsed
        case .failure(let problem):
            throw .modelConfigurationInvalid(path: url.path, reason: problem.message)
        }
        let snapshotURL = try stageVerifiedSnapshot(fd: opened.fd, prefix: prefix, headerData: headerData, totalSize: opened.identity.size, sourceURL: url)
        defer { try? FileManager.default.removeItem(at: snapshotURL) }
        afterStage?()
        try verifyFileUnchanged(fd: opened.fd, expected: opened.identity, url: url)
        let arrays: [String: MLXArray]
        do {
            arrays = try loadArrays(url: snapshotURL)
        } catch {
            throw .weightsCorrupted(path: url.path, reason: "Failed to load safetensors: \(error)")
        }
        eval(Array(arrays.values))
        return (header, arrays)
    }

    private static func verifyFileUnchanged(fd: Int32, expected: FileIdentity, url: URL) throws(BasaltError) {
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .weightsCorrupted(path: url.path, reason: "File stat failed after staging \(url.lastPathComponent)")
        }
        let after = FileIdentity(
            dev: st.st_dev,
            ino: st.st_ino,
            size: Int64(st.st_size),
            mtimeSec: st.st_mtimespec.tv_sec,
            mtimeNsec: st.st_mtimespec.tv_nsec
        )
        guard after == expected else {
            throw .weightsCorrupted(path: url.path, reason: "File mutated concurrently during staging: \(url.lastPathComponent)")
        }
    }
}

extension FWEMLoader {
    private static func stageVerifiedSnapshot(
        fd: Int32,
        prefix: Data,
        headerData: Data,
        totalSize: Int64,
        sourceURL: URL
    ) throws(BasaltError) -> URL {
        let tempURL = FileManager.default.temporaryDirectory.appendingPathComponent(".fwem-load-\(UUID().uuidString).safetensors")
        let outFD = open(tempURL.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard outFD >= 0 else {
            throw .weightsCorrupted(path: sourceURL.path, reason: "Failed to create verified snapshot file")
        }
        var succeeded = false
        defer {
            close(outFD)
            if !succeeded { try? FileManager.default.removeItem(at: tempURL) }
        }
        try writeAll(fd: outFD, data: prefix, sourceURL: sourceURL)
        try writeAll(fd: outFD, data: headerData, sourceURL: sourceURL)
        var remaining = Int(totalSize) - prefix.count - headerData.count
        var buffer = [UInt8](repeating: 0, count: 1024 * 1024)
        while remaining > 0 {
            let toRead = min(buffer.count, remaining)
            let got = buffer.withUnsafeMutableBytes { ptr -> Int in
                guard let base = ptr.baseAddress else { return -1 }
                return read(fd, base, toRead)
            }
            guard got > 0 else {
                throw .weightsCorrupted(path: sourceURL.path, reason: "Short read while staging verified safetensors snapshot")
            }
            try writeAll(fd: outFD, data: Data(buffer[0 ..< got]), sourceURL: sourceURL)
            remaining -= got
        }
        succeeded = true
        return tempURL
    }

    private static func writeAll(fd: Int32, data: Data, sourceURL: URL) throws(BasaltError) {
        let ok = data.withUnsafeBytes { buf -> Bool in
            guard let base = buf.baseAddress else { return data.isEmpty }
            var written = 0
            while written < data.count {
                let n = write(fd, base.advanced(by: written), data.count - written)
                if n <= 0 { return false }
                written += n
            }
            return true
        }
        guard ok else {
            throw .weightsCorrupted(path: sourceURL.path, reason: "Failed writing verified safetensors snapshot")
        }
    }
}
