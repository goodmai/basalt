import BasaltCore
import Darwin
import Foundation
import MLX
import MLXNN

public enum CaleNativeLoader: Sendable {
    public static let maxConfigBytes = 4 * 1_048_576
    public static let maxShardBytes: UInt64 = 16 * 1_073_741_824
    static let realFloatDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    static func recognizedManifest(in directory: URL, entries: [String]? = nil) -> (name: String, data: Data)? {
        guard let rootCan = try? canonicalRoot(directory),
              let entries = entries ?? (try? listDirectoryEntries(at: rootCan)),
              let name = try? discoverManifestFilename(in: entries, path: rootCan),
              let (data, _) = try? readContainedBytes(relativePath: name, rootCanonical: rootCan, maxBytes: CaleCheckpointManifestCore.maxManifestBytes),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let rawFormat = obj["format"] as? String, CaleFormatKind.resolve(rawFormat) != nil else { return nil }
        return (name, data)
    }

    static func inspectSingleLayout(at directory: URL) throws(BasaltError) -> CaleLoadedLayout {
        let rootCan = try canonicalRoot(directory), rootURL = URL(fileURLWithPath: rootCan, isDirectory: true)
        let name = try discoverManifestFilename(in: try listDirectoryEntries(at: rootCan), path: rootCan)
        let (manifestData, manifestURL) = try readContainedBytes(relativePath: name, rootCanonical: rootCan, maxBytes: CaleCheckpointManifestCore.maxManifestBytes)
        let pleData = try readOptionalContainedBytes(relativePath: CalePLEStoreDescriptor.defaultFilename, rootCanonical: rootCan, maxBytes: CaleCheckpointManifestCore.maxPLEStoreBytes)?.data
        let (manifest, pleDesc) = try parseManifestAndPLE(manifestData: manifestData, pleData: pleData, rootURL: rootURL, rootCanonical: rootCan)
        let verified = try manifest.weightFiles.map { rel throws(BasaltError) in
            try withPinnedSafetensors(relativePath: rel, rootCanonical: rootCan, load: false, manifest: manifest).info
        }
        try validateManifestByteOffsets(manifest: manifest, shards: verified, path: manifestURL.path)
        let backboneURL = try resolveBackboneURL(format: manifest.format, weightURLs: verified.map(\.url), rootCanonical: rootCan)
        let config = try readOptionalConfiguration(rootCanonical: rootCan)
        let schedule = try resolveSchedule(manifest: manifest, config: config, pleDescriptor: pleDesc)
        let files = CaleCheckpointFiles(manifestURL: manifestURL, backboneURL: backboneURL, weightFileURLs: verified.map(\.url), hasConfigJSON: config != nil)
        var layout = CaleLoadedLayout(manifest: manifest, files: files, schedule: schedule, pleStoreDescriptor: pleDesc)
        layout.rawCore = verified.first?.rawCore
        return layout.withManifestDigest(manifestData)
    }

    public static func loadBucketedLayers(from directory: URL, layout: CaleLoadedLayout) throws(BasaltError) -> CaleLoadedPayload {
        guard layout.manifest.rawCore == nil, layout.rawCore == nil else {
            throw invalid(layout.manifestURL.path, "Raw Cale core requires the standalone runtime, not bucket replacements")
        }
        return try loadBucketedLayers(from: directory, layout: layout, scope: .checkpoint)
    }

    static func loadBucketedLayers(from directory: URL, layout: CaleLoadedLayout, scope: CaleLoadScope) throws(BasaltError) -> CaleLoadedPayload {
        guard scope != .cartridge || (layout.manifest.rawCore == nil && layout.rawCore == nil) else {
            throw invalid(layout.manifestURL.path, "Raw Cale core requires the standalone runtime, not bucket replacements")
        }
        let rootCan = try canonicalRoot(directory), rootURL = URL(fileURLWithPath: rootCan, isDirectory: true)
        let merged = try loadMergedWeightShards(layout: layout, rootCanonical: rootCan)
        var layers: [Int: BucketedRaggedSwitchGLU] = [:], liveMasks: [Int: MLXArray] = [:], sharedDeltas: [Int: MLXArray] = [:], consumed: Set<String> = []
        for spec in layout.manifest.layers {
            let built = try buildLayerModule(spec: spec, tensors: merged, topology: layout.manifest.topology, path: layout.manifestURL.path)
            layers[spec.layerIndex] = built.module
            if let mask = built.liveMask { liveMasks[spec.layerIndex] = mask }
            if let delta = built.sharedDelta { sharedDeltas[spec.layerIndex] = delta }
            consumed.formUnion(built.consumedKeys)
        }
        if scope == .cartridge {
            return CaleLoadedPayload(layout: layout, bucketedLayers: layers, liveExpertMasks: liveMasks, sharedExpertDownDeltas: sharedDeltas)
        }
        let pleStore = try openPLEStore(layout: layout, rootURL: rootURL, rootCanonical: rootCan)
        do throws(BasaltError) {
            let backbone = try loadBackboneTensors(layout: layout, merged: merged, consumed: consumed, rootCanonical: rootCan)
            return CaleLoadedPayload(layout: layout, bucketedLayers: layers, liveExpertMasks: liveMasks, sharedExpertDownDeltas: sharedDeltas, pleRowStore: pleStore, backboneWeights: backbone)
        } catch { pleStore?.close(); throw error }
    }

    static func readContainedConfigOrManifestData(in directory: URL, manifestURL: URL) throws(BasaltError) -> (data: Data, path: String) {
        let rootCan = try canonicalRoot(directory)
        if let cfg = try readOptionalContainedBytes(relativePath: "config.json", rootCanonical: rootCan, maxBytes: maxConfigBytes) { return (cfg.data, cfg.url.path) }
        return (try readManifestData(in: directory, manifestURL: manifestURL), manifestURL.path)
    }

    static func readManifestData(in directory: URL, manifestURL: URL) throws(BasaltError) -> Data {
        let rootCan = try canonicalRoot(directory)
        let prefix = rootPrefix(rootCan)
        guard manifestURL.isFileURL, manifestURL.path.hasPrefix(prefix) else { throw invalid(manifestURL.path, "manifest URL escapes root") }
        let res = try readContainedBytes(relativePath: String(manifestURL.path.dropFirst(prefix.count)), rootCanonical: rootCan, maxBytes: CaleCheckpointManifestCore.maxManifestBytes)
        return res.data
    }
}

extension CaleNativeLoader {
    private struct FileStamp: Equatable, Sendable {
        let dev: dev_t, ino: ino_t, size: Int64, mtimeSec: Int, mtimeNsec: Int
        init(_ st: Darwin.stat) { (dev, ino, size, mtimeSec, mtimeNsec) = (st.st_dev, st.st_ino, st.st_size, st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec) }
    }
    private struct VerifiedShard { let url: URL; let rawCore: CaleRawCoreLayout?; let stamp: FileStamp }

    static func invalid(_ path: String, _ reason: String) -> BasaltError { .modelConfigurationInvalid(path: path, reason: reason) }
    private static func corrupt(_ path: String, _ reason: String) -> BasaltError { .weightsCorrupted(path: path, reason: reason) }
    private static func rootPrefix(_ rootCanonical: String) -> String { rootCanonical.hasSuffix("/") ? rootCanonical : rootCanonical + "/" }

    static func canonicalRoot(_ directory: URL) throws(BasaltError) -> String {
        guard directory.isFileURL, PosixIO.isDirectoryNoFollow(path: directory.path),
              let canonical = PosixIO.realpath(directory.path), PosixIO.isDirectory(path: canonical) else { throw invalid(directory.path, "cale checkpoint root missing or not a real directory") }
        return canonical
    }
    private static func listDirectoryEntries(at rootCanonical: String) throws(BasaltError) -> [String] {
        do { return try FileManager.default.contentsOfDirectory(atPath: rootCanonical).sorted() }
        catch { throw invalid(rootCanonical, "failed to list directory: \(error.localizedDescription)") }
    }
    private static func discoverManifestFilename(in entries: [String], path: String) throws(BasaltError) -> String {
        if entries.contains("core_meta.json") { return "core_meta.json" }
        if entries.contains("cartridge_meta.json") { return "cartridge_meta.json" }
        let manifests = entries.filter { $0.hasSuffix(".manifest.json") }
        guard manifests.count == 1, let single = manifests.first else { throw invalid(path, "expected one Cale manifest file") }
        return single
    }
    private static func openContainedDescriptor(relativePath: String, rootCanonical: String) throws(BasaltError) -> PosixFileDescriptor {
        guard CaleCheckpointManifestCore.isSafeRelativePath(relativePath) else { throw invalid(relativePath, "unsafe relative path escapes root") }
        let parts = relativePath.split(separator: "/").map(String.init)
        guard let leaf = parts.last else { throw invalid(relativePath, "empty relative path") }
        var current = try PosixIO.openDirectory(path: rootCanonical, allowSymlinks: false)
        for part in parts.dropLast() { let next = try PosixIO.openAt(directory: current, name: part, flags: O_RDONLY | O_DIRECTORY | O_NONBLOCK); current = next }
        let fd = try PosixIO.openAt(directory: current, name: leaf, flags: O_RDONLY | O_NONBLOCK)
        let st = try fd.stat(), prefix = rootPrefix(rootCanonical)
        guard (st.st_mode & S_IFMT) == S_IFREG, st.st_size >= 0, UInt64(st.st_size) <= maxShardBytes,
              let resolved = PosixIO.realpath(prefix + relativePath), resolved.hasPrefix(prefix) else { fd.close(); throw invalid(relativePath, "entry must be a contained bounded regular file") }
        return fd
    }
    static func readContainedBytes(relativePath: String, rootCanonical: String, maxBytes: Int) throws(BasaltError) -> (data: Data, url: URL) {
        let fd = try openContainedDescriptor(relativePath: relativePath, rootCanonical: rootCanonical)
        let data = try fd.readAll(maxBytes: maxBytes, path: relativePath); fd.close()
        return (data, URL(fileURLWithPath: rootPrefix(rootCanonical) + relativePath))
    }
    private static func readOptionalContainedBytes(relativePath: String, rootCanonical: String, maxBytes: Int) throws(BasaltError) -> (data: Data, url: URL)? {
        var st = Darwin.stat()
        if Darwin.lstat(rootPrefix(rootCanonical) + relativePath, &st) != 0 {
            if errno == ENOENT { return nil }
            throw invalid(relativePath, "cannot inspect '\(relativePath)': \(PosixIO.errnoMessage())")
        }
        return try readContainedBytes(relativePath: relativePath, rootCanonical: rootCanonical, maxBytes: maxBytes)
    }

    private static func withPinnedSafetensors(relativePath: String, rootCanonical: String, load: Bool, manifest: CaleCheckpointManifest? = nil, standalone: CaleLoadedLayout? = nil) throws(BasaltError) -> (info: VerifiedShard, arrays: [String: MLXArray]) {
        let fd = try openContainedDescriptor(relativePath: relativePath, rootCanonical: rootCanonical)
        let before = FileStamp(try fd.stat()), url = URL(fileURLWithPath: rootPrefix(rootCanonical) + relativePath)
        let handle = FileHandle(fileDescriptor: fd.rawValue, closeOnDealloc: false)
        let shard = try SafetensorsShard(url: url, handle: handle, size: before.size, checkPayload: true)
        let rawCore = try CaleRawCoreLayout.inspect(manifest: manifest, shard: shard, handle: handle)
        var loaded: [String: MLXArray] = [:]
        if let standalone {
            guard let rawCore, rawCore == standalone.rawCore else { throw corrupt(url.path, "Raw Cale maps changed during load") }
            loaded = try CaleRawWeights.read(shard: shard, handle: handle, layout: standalone, load: load)
        } else if load {
            do { loaded = try MLX.loadArrays(url: url) }
            catch { fd.close(); throw corrupt(url.path, "failed to load safetensors: \(error.localizedDescription)") }
        }
        let after = FileStamp(try fd.stat()); fd.close()
        guard before == after else { throw corrupt(url.path, "safetensors shard modified during access") }
        return (VerifiedShard(url: url, rawCore: rawCore, stamp: before), loaded)
    }

    private static func loadPinnedSafetensors(url: URL, rootCanonical: String, layout: CaleLoadedLayout? = nil) throws(BasaltError) -> [String: MLXArray] {
        let prefix = rootPrefix(rootCanonical)
        guard url.isFileURL, url.path.hasPrefix(prefix) else { throw invalid(url.path, "shard path escapes root") }
        let shard = try withPinnedSafetensors(relativePath: String(url.path.dropFirst(prefix.count)), rootCanonical: rootCanonical, load: true, manifest: layout?.manifest)
        guard shard.info.rawCore == layout?.rawCore else { throw corrupt(url.path, "Raw Cale maps changed during load") }
        return shard.arrays
    }

    private static func loadMergedWeightShards(layout: CaleLoadedLayout, rootCanonical: String) throws(BasaltError) -> [String: MLXArray] {
        var merged: [String: MLXArray] = [:]
        for shardURL in layout.weightFileURLs {
            for (key, tensor) in try loadPinnedSafetensors(url: shardURL, rootCanonical: rootCanonical, layout: layout) {
                guard merged.updateValue(tensor, forKey: key) == nil else { throw corrupt(shardURL.path, "duplicate tensor key '\(key)'") }
            }
        }
        return merged
    }
}

extension CaleNativeLoader {
    package static func inspectRaw3B(at directory: URL) throws(BasaltError) -> CaleRawCoreLayout {
        try raw3B(at: directory, load: false).layout
    }

    static func raw3B(at directory: URL, load: Bool) throws(BasaltError) -> (layout: CaleRawCoreLayout, weights: CaleRawWeights) {
        let root = try canonicalRoot(directory)
        let layout = try inspectLayout(at: URL(fileURLWithPath: root, isDirectory: true))
        let topology = layout.manifest.topology
        guard let raw = layout.rawCore, layout.manifest.rawCore?.supports3B == true, raw.matches3B,
              layout.format == .coldStandaloneRCMBF16v2, !layout.hasConfigJSON, !layout.pleEnabled,
              topology.hiddenSize == 2048, topology.numExperts == 256, topology.numHiddenLayers == 36,
              layout.schedule.matchesRaw3B,
              layout.manifest.weightFiles.count == 1, let name = layout.manifest.weightFiles.first else {
            throw invalid(root, "Expected the standalone 36-layer Cale 3B BF16 raw core with its original manifest")
        }
        let result = try withPinnedSafetensors(relativePath: name, rootCanonical: root, load: load, manifest: layout.manifest, standalone: layout)
        return (raw, CaleRawWeights(arrays: result.arrays))
    }

    static func donorData(at directory: URL) throws(BasaltError) -> Data {
        let root = try canonicalRoot(directory)
        let data = try readContainedBytes(relativePath: "tokenizer.json", rootCanonical: root, maxBytes: 32 * 1_048_576).data
        guard CanonicalManifestDigest.sha256Hex(of: data) == "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e" else {
            throw invalid(root, "Expected the Qwen4-35B-A3B tokenizer from mlx-community/Qwen4-35B-A3B-4bit at 8f55c017")
        }
        return data
    }
}

extension CaleNativeLoader {
    private static func parseManifestAndPLE(manifestData: Data, pleData: Data?, rootURL: URL, rootCanonical: String) throws(BasaltError) -> (CaleCheckpointManifest, CalePLEStoreDescriptor?) {
        if pleData != nil, let obj = (try? JSONSerialization.jsonObject(with: manifestData)) as? [String: Any],
           let rawFmt = obj["format"] as? String, CaleFormatKind.resolve(rawFmt) == .coldStandaloneRCMBF16v2 {
            throw invalid(rootURL.path, "rcm_bf16_v2 requires PLE=OFF and forbids ple-store.json")
        }
        do throws(CaleManifestError) {
            return (try CaleCheckpointManifestCore.parse(manifestData: manifestData, pleStoreData: pleData, checkpointRoot: rootURL, requireExistingFiles: true), nil)
        } catch {
            guard let pleData, case .invalidJSON(let reason) = error, reason.hasPrefix("ple-store.json:") else {
                throw invalid(rootURL.path, error.localizedDescription)
            }
            return try parseDescriptorPLEFallback(manifestData: manifestData, pleData: pleData, rootURL: rootURL, rootCanonical: rootCanonical)
        }
    }

    private static func parseDescriptorPLEFallback(manifestData: Data, pleData: Data, rootURL: URL, rootCanonical: String) throws(BasaltError) -> (CaleCheckpointManifest, CalePLEStoreDescriptor?) {
        let descriptor = try CalePLEStoreDescriptor.decode(from: pleData, path: CalePLEStoreDescriptor.defaultFilename), prefix = rootPrefix(rootCanonical)
        for shardURL in try descriptor.resolveContainedShardURLs(in: rootURL) {
            guard shardURL.path.hasPrefix(prefix) else { throw invalid(shardURL.path, "PLE shard escapes root") }
            _ = try withPinnedSafetensors(relativePath: String(shardURL.path.dropFirst(prefix.count)), rootCanonical: rootCanonical, load: false)
        }
        do throws(CaleManifestError) {
            let manifest = try CaleCheckpointManifestCore.parse(manifestData: manifestData, pleStoreData: nil, checkpointRoot: rootURL, requireExistingFiles: true)
            guard manifest.format == .cartridgeMLXv1 else {
                throw .validationFailed([CaleManifestValidationIssue(code: .pleForbidden, field: "ple-store.json", message: "PLE forbidden")])
            }
            return (manifest, descriptor)
        } catch { throw invalid(rootURL.path, error.localizedDescription) }
    }

    private static func validateManifestByteOffsets(manifest: CaleCheckpointManifest, shards: [VerifiedShard], path: String) throws(BasaltError) {
        if let expected = manifest.expectedFileByteSize, shards.count == 1, UInt64(shards[0].stamp.size) != expected {
            throw corrupt(shards[0].url.path, "file byte size \(shards[0].stamp.size) != expected \(expected)")
        }
        let maxActual = shards.map { UInt64($0.stamp.size) }.max() ?? 0
        for key in manifest.tensorByteOffsets.keys.sorted() {
            let declared = manifest.tensorByteOffsets[key] ?? 0
            if let expected = manifest.expectedFileByteSize, declared > expected { throw corrupt(path, "tensor_byte_offsets[\(key)] > expected") }
            if shards.count == 1, declared > maxActual { throw corrupt(path, "tensor_byte_offsets[\(key)] > shard size \(maxActual)") }
        }
    }

    private static func resolveBackboneURL(format: CaleFormatKind, weightURLs: [URL], rootCanonical: String) throws(BasaltError) -> URL? {
        if format == .coldStandaloneRCMBF16v2 { return weightURLs.first }
        var st = Darwin.stat()
        if Darwin.lstat(rootPrefix(rootCanonical) + "backbone.safetensors", &st) != 0 {
            if errno == ENOENT { return nil }
            throw invalid("backbone.safetensors", "cannot inspect backbone.safetensors")
        }
        return try withPinnedSafetensors(relativePath: "backbone.safetensors", rootCanonical: rootCanonical, load: false).info.url
    }

    private static func readOptionalConfiguration(rootCanonical: String) throws(BasaltError) -> Qwen4ExpConfiguration? {
        guard let (data, url) = try readOptionalContainedBytes(relativePath: "config.json", rootCanonical: rootCanonical, maxBytes: maxConfigBytes) else { return nil }
        do { return try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data).validated() }
        catch let error as BasaltError { throw error }
        catch { throw invalid(url.path, "invalid config.json: \(error.localizedDescription)") }
    }

    static func resolveSchedule(manifest: CaleCheckpointManifest, config: Qwen4ExpConfiguration?, pleDescriptor: CalePLEStoreDescriptor?) throws(BasaltError) -> CaleQwen4LayerSchedule {
        let topology = manifest.topology
        let pleEnabled = manifest.format == .cartridgeMLXv1 && (manifest.pleEnabled || manifest.pleStore != nil || pleDescriptor != nil)
        let (donorCount, surviving) = try resolveSurvivingLayers(topology: topology, config: config)
        let kinds = try resolveLayerKinds(topology: topology, config: config, donorCount: donorCount, surviving: surviving)
        let pleIndices = try resolvePLECompactIndices(pleEnabled: pleEnabled, config: config, pleDescriptor: pleDescriptor, surviving: surviving)
        return try CaleQwen4LayerSchedule(donorLayerCount: donorCount, survivingDonorIndices: surviving, layerKinds: kinds, pleEnabled: pleEnabled, survivingPLECompactIndices: pleIndices)
    }

    private static func resolveSurvivingLayers(topology: CaleModelTopology, config: Qwen4ExpConfiguration?) throws(BasaltError) -> (Int, [Int]) {
        if !topology.keptOrigLayers.isEmpty {
            let kept = topology.keptOrigLayers, drop = topology.dropLayers
            let donor = max((kept.last ?? 0) + 1, (drop.max() ?? -1) + 1, kept.count + drop.count, config?.base.numHiddenLayers ?? 0)
            if !drop.isEmpty { guard kept.count + drop.count == donor else { throw invalid("cale_schedule", "kept/drop mismatch") } }
            return (donor, kept)
        }
        if !topology.dropLayers.isEmpty {
            let drop = topology.dropLayers, donor = max(topology.numHiddenLayers + drop.count, (drop.max() ?? -1) + 1)
            let dropSet = Set(drop), kept = (0 ..< donor).filter { !dropSet.contains($0) }
            guard kept.count == topology.numHiddenLayers else { throw invalid("cale_schedule", "drop_layers count mismatch") }
            return (donor, kept)
        }
        let count = max(topology.numHiddenLayers, config?.base.numHiddenLayers ?? 0)
        return (count, Array(0 ..< count))
    }

    private static func resolveLayerKinds(topology: CaleModelTopology, config: Qwen4ExpConfiguration?, donorCount: Int, surviving: [Int]) throws(BasaltError) -> [CaleQwen4LayerKind] {
        let raw = !topology.layerTypes.isEmpty ? topology.layerTypes : (config?.base.layerTypes ?? [])
        if raw.isEmpty { return surviving.map { ($0 + 1).isMultiple(of: 4) ? .indexedAttention : .linearAttention } }
        var parsed: [CaleQwen4LayerKind] = []; parsed.reserveCapacity(raw.count)
        for name in raw { parsed.append(try CaleQwen4LayerKind.parse(name)) }
        if parsed.count == surviving.count { return parsed }
        if parsed.count == donorCount { return surviving.map { parsed[$0] } }
        throw invalid("cale_schedule", "layer_types count \(parsed.count) mismatches schedule")
    }

    private static func resolvePLECompactIndices(pleEnabled: Bool, config: Qwen4ExpConfiguration?, pleDescriptor: CalePLEStoreDescriptor?, surviving: [Int]) throws(BasaltError) -> [Int] {
        guard pleEnabled else { return [] }
        if let layerID = pleDescriptor?.layerID {
            guard layerID >= 0, layerID < surviving.count else { throw invalid("ple-store.json", "PLE layer_id out of bounds") }
            return [layerID]
        }
        if let config, config.pleMode != .none {
            let rawIndices = config.pleMode == .engramMultiHead ? config.engramPLELayerIndices : [config.pleLayerIdx]
            if config.base.numHiddenLayers == surviving.count { return rawIndices.sorted() }
            var mapped: [Int] = []
            for donor in rawIndices {
                guard let compact = surviving.firstIndex(of: donor) else { throw invalid("cale_schedule", "PLE layer dropped") }
                mapped.append(compact)
            }
            return mapped.sorted()
        }
        return [surviving.count > 1 ? 1 : 0]
    }
}

private extension CaleNativeLoader {
    struct BuiltLayer { let module: BucketedRaggedSwitchGLU; let liveMask, sharedDelta: MLXArray?; let consumedKeys: Set<String> }
    struct BucketRemapEntry { let remap: MLXArray; let eLive: Int; let hasSentinel: Bool; let targetBucket: Int; let key: String }
    struct BucketBuildRequest { let prefix: String; let spec: CaleLayerBucketSpec; let active: MLXArray; let rawRows, eLive, width: Int }
    struct DownTransposeProbe { let dnW, dnS, dnB: MLXArray; let rows, hidden, width, bits, gs: Int; let path: String }

    static func resolveLayerPrefix(for spec: CaleLayerBucketSpec, in tensors: [String: MLXArray]) -> String {
        for candidate in ["\(spec.layerKey).", "core_ops.\(spec.layerKey).", "L\(spec.layerIndex)."] {
            if tensors.keys.contains(where: { $0.hasPrefix(candidate) }) { return candidate }
        }
        return "\(spec.layerKey)."
    }

    static func buildLayerModule(spec: CaleLayerBucketSpec, tensors: [String: MLXArray], topology: CaleModelTopology, path: String) throws(BasaltError) -> BuiltLayer {
        let prefix = resolveLayerPrefix(for: spec, in: tensors)
        var consumed: Set<String> = [], hiddenSize = topology.hiddenSize, numExperts = spec.numExperts ?? topology.numExperts
        var buckets: [RaggedExpertBucket] = [], remapEntries: [BucketRemapEntry] = []
        for idx in spec.bucketWidths.indices {
            let bp = "\(prefix)b\(idx)."
            let built = try buildBucket(index: idx, prefix: bp, spec: spec, tensors: tensors, expectedHidden: &hiddenSize, consumed: &consumed)
            let remap = try extractValidatedRemap(key: "\(bp)remap", tensors: tensors, numExperts: &numExperts, consumed: &consumed, path: path)
            let targetIndex = built.bucket.map { buckets.append($0); return buckets.count - 1 } ?? -1
            remapEntries.append(BucketRemapEntry(remap: remap, eLive: spec.bucketExpertCounts[idx], hasSentinel: built.hasSentinel, targetBucket: targetIndex, key: "\(bp)remap"))
        }
        guard let h = hiddenSize, h > 0, let e = numExperts, e > 0 else { throw corrupt(path, "missing hiddenSize/numExperts for \(spec.layerKey)") }
        let routing = try assembleRoutingMaps(entries: remapEntries, spec: spec, numExperts: e, path: path)
        let extras = try extractLayerExtras(prefix: prefix, tensors: tensors, hiddenSize: h, numExperts: e, consumed: &consumed)
        let module = BucketedRaggedSwitchGLU(buckets: buckets, expertBucketIndex: routing.bucketIndex, expertRemap: routing.localRemap, hiddenSize: h, bias: extras.bias)
        return BuiltLayer(module: module, liveMask: extras.liveMask, sharedDelta: extras.sharedDelta, consumedKeys: consumed)
    }

    static func extractValidatedRemap(key: String, tensors: [String: MLXArray], numExperts: inout Int?, consumed: inout Set<String>, path: String) throws(BasaltError) -> MLXArray {
        guard let remap = tensors[key] else { throw corrupt(path, "missing required tensor '\(key)'") }
        consumed.insert(key)
        guard remap.ndim == 1, remap.dim(0) > 0, remap.dim(0) <= CaleCheckpointManifestCore.maxExpertsPerLayer,
              numExperts == nil || numExperts == remap.dim(0) else { throw corrupt(path, "invalid remap shape at '\(key)'") }
        numExperts = remap.dim(0)
        return remap
    }

    static func buildBucket(
        index: Int, prefix: String, spec: CaleLayerBucketSpec, tensors: [String: MLXArray],
        expectedHidden: inout Int?, consumed: inout Set<String>
    ) throws(BasaltError) -> (bucket: RaggedExpertBucket?, hasSentinel: Bool) {
        let width = spec.bucketWidths[index], eLive = spec.bucketExpertCounts[index], activeKey = "\(prefix)active"
        guard let rawActive = tensors[activeKey] else { throw corrupt(activeKey, "missing active mask '\(activeKey)'") }
        consumed.insert(activeKey)
        let (active, hasSentinel) = try validateAndSliceActive(rawActive, eLive: eLive, width: width, key: activeKey)
        guard tensors["\(prefix)gu.weight"] != nil, tensors["\(prefix)dn.weight"] != nil else { throw corrupt(prefix, "missing gu/dn weight") }
        consumed.insert("\(prefix)gu.weight"); consumed.insert("\(prefix)dn.weight")
        let req = BucketBuildRequest(prefix: prefix, spec: spec, active: active, rawRows: rawActive.dim(0), eLive: eLive, width: width)
        let bucket = (spec.guFormat.mode == "affine" || spec.dnFormat.mode == "affine")
            ? try buildQuantizedBucket(req, tensors: tensors, expectedHidden: &expectedHidden, consumed: &consumed)
            : try buildDenseBucket(req, tensors: tensors, expectedHidden: &expectedHidden)
        return (bucket, hasSentinel)
    }

    static func validateAndSliceActive(_ rawActive: MLXArray, eLive: Int, width: Int, key: String) throws(BasaltError) -> (MLXArray, Bool) {
        guard rawActive.ndim == 2, rawActive.dim(1) == width, rawActive.dtype == .bool || rawActive.dtype == .uint8,
              rawActive.dim(0) == eLive || rawActive.dim(0) == eLive + 1 else { throw corrupt(key, "invalid active mask shape/dtype") }
        if rawActive.dtype == .uint8 {
            let binary = ((rawActive .== UInt8(0)) .|| (rawActive .== UInt8(1))).all(); eval(binary)
            guard binary.item(Bool.self) else { throw corrupt(key, "uint8 active mask has non-binary entries") }
        }
        let hasSentinel = rawActive.dim(0) == eLive + 1
        if hasSentinel {
            let sentinelActive = rawActive[eLive].asType(.bool).any(); eval(sentinelActive)
            guard !sentinelActive.item(Bool.self) else { throw corrupt(key, "sentinel row must be all-false") }
        }
        return (eLive > 0 ? contiguous(rawActive[0 ..< eLive]).asType(.bool) : MLXArray.zeros([0, width], dtype: .bool), hasSentinel)
    }

    static func buildDenseBucket(_ req: BucketBuildRequest, tensors: [String: MLXArray], expectedHidden: inout Int?) throws(BasaltError) -> RaggedExpertBucket? {
        guard let guDT = denseDType(for: req.spec.guFormat), let dnDT = denseDType(for: req.spec.dnFormat) else { throw invalid(req.prefix, "unsupported dense format") }
        guard tensors["\(req.prefix)gu.scales"] == nil, tensors["\(req.prefix)dn.scales"] == nil,
              let rawGU = tensors["\(req.prefix)gu.weight"], let rawDN = tensors["\(req.prefix)dn.weight"],
              rawGU.dtype == guDT, rawDN.dtype == dnDT, rawGU.ndim == 3, rawGU.dim(0) == req.rawRows, rawGU.dim(1) == 2 * req.width, rawGU.dim(2) > 0 else { throw corrupt(req.prefix, "dense gu.weight shape/dtype mismatch") }
        let hidden = rawGU.dim(2)
        guard expectedHidden == nil || expectedHidden == hidden else { throw corrupt(req.prefix, "bucket hiddenSize mismatch") }
        expectedHidden = hidden
        let downTranspose: Bool
        if rawDN.shape == [req.rawRows, hidden, req.width] { downTranspose = true }
        else if rawDN.shape == [req.rawRows, req.width, hidden] { downTranspose = false }
        else { throw corrupt(req.prefix, "dense dn.weight shape mismatch") }
        guard req.eLive > 0 else { return nil }
        return RaggedExpertBucket(gateUpWeight: sliceLeading(rawGU, count: req.eLive), downWeight: sliceLeading(rawDN, count: req.eLive), activeMask: req.active, downTranspose: downTranspose)
    }

    static func buildQuantizedBucket(_ req: BucketBuildRequest, tensors: [String: MLXArray], expectedHidden: inout Int?, consumed: inout Set<String>) throws(BasaltError) -> RaggedExpertBucket? {
        guard req.spec.guFormat.mode == "affine", req.spec.dnFormat.mode == "affine",
              let bits = req.spec.guFormat.bits, let gs = req.spec.guFormat.groupSize, bits == req.spec.dnFormat.bits, gs == req.spec.dnFormat.groupSize,
              BucketedRaggedPlan.supportedBits.contains(bits), BucketedRaggedPlan.supportedGroupSizes.contains(gs) else { throw invalid(req.prefix, "unsupported quantized bucket format") }
        guard let guW = tensors["\(req.prefix)gu.weight"], let guS = tensors["\(req.prefix)gu.scales"], let guB = tensors["\(req.prefix)gu.biases"],
              let dnW = tensors["\(req.prefix)dn.weight"], let dnS = tensors["\(req.prefix)dn.scales"], let dnB = tensors["\(req.prefix)dn.biases"] else { throw corrupt(req.prefix, "missing quantized weight/scales/biases") }
        for sfx in ["gu.scales", "gu.biases", "dn.scales", "dn.biases"] { consumed.insert(req.prefix + sfx) }
        guard guW.dtype == .uint32, dnW.dtype == .uint32, [guS.dtype, guB.dtype, dnS.dtype, dnB.dtype].allSatisfy({ realFloatDTypes.contains($0) }),
              guW.ndim == 3, guW.dim(0) == req.rawRows, guW.dim(1) == 2 * req.width, guW.dim(2) > 0 else { throw corrupt(req.prefix, "invalid quantized gu tensors") }
        let (totalBits, ov) = guW.dim(2).multipliedReportingOverflow(by: 32)
        guard !ov, totalBits.isMultiple(of: bits) else { throw corrupt(req.prefix, "packed gu width overflow") }
        let hidden = totalBits / bits, guGroup = [req.rawRows, 2 * req.width, hidden / gs]
        guard hidden > 0, hidden.isMultiple(of: gs), expectedHidden == nil || expectedHidden == hidden, guS.shape == guGroup, guB.shape == guGroup else { throw corrupt(req.prefix, "quantized hiddenSize or gu scales/biases shape mismatch") }
        expectedHidden = hidden
        let downT = try resolveQuantizedDownTranspose(DownTransposeProbe(dnW: dnW, dnS: dnS, dnB: dnB, rows: req.rawRows, hidden: hidden, width: req.width, bits: bits, gs: gs, path: req.prefix))
        guard req.eLive > 0 else { return nil }
        return RaggedExpertBucket(
            gateUpWeight: sliceLeading(guW, count: req.eLive), gateUpQuant: RaggedAffineQuantParams(scales: sliceLeading(guS, count: req.eLive), biases: sliceLeading(guB, count: req.eLive), bits: bits, groupSize: gs),
            downWeight: sliceLeading(dnW, count: req.eLive), downQuant: RaggedAffineQuantParams(scales: sliceLeading(dnS, count: req.eLive), biases: sliceLeading(dnB, count: req.eLive), bits: bits, groupSize: gs),
            activeMask: req.active, downTranspose: downT
        )
    }

    static func resolveQuantizedDownTranspose(_ p: DownTransposeProbe) throws(BasaltError) -> Bool {
        if p.width.isMultiple(of: p.gs), (p.width * p.bits).isMultiple(of: 32), p.dnW.shape == [p.rows, p.hidden, (p.width * p.bits) / 32],
           p.dnS.shape == [p.rows, p.hidden, p.width / p.gs], p.dnB.shape == [p.rows, p.hidden, p.width / p.gs] { return true }
        if p.hidden.isMultiple(of: p.gs), (p.hidden * p.bits).isMultiple(of: 32), p.dnW.shape == [p.rows, p.width, (p.hidden * p.bits) / 32],
           p.dnS.shape == [p.rows, p.width, p.hidden / p.gs], p.dnB.shape == [p.rows, p.width, p.hidden / p.gs] { return false }
        throw corrupt(p.path, "quantized dn.weight/scales/biases shape mismatch")
    }
}

private extension CaleNativeLoader {
    static func assembleRoutingMaps(entries: [BucketRemapEntry], spec: CaleLayerBucketSpec, numExperts: Int, path: String) throws(BasaltError) -> (bucketIndex: MLXArray, localRemap: MLXArray) {
        var bucketMap = [Int32](repeating: -1, count: numExperts), localMap = [Int32](repeating: -1, count: numExperts)
        for (idx, entry) in entries.enumerated() {
            let slots = try decodeRemapRow(entry: entry, numExperts: numExperts, path: path)
            if let declared = spec.remap, idx < declared.count, declared[idx] != slots { throw corrupt(path, "remap disagrees with manifest") }
            var usedLocal: Set<Int> = []
            for (donor, slot) in slots.enumerated() where slot >= 0 {
                guard bucketMap[donor] == -1, usedLocal.insert(slot).inserted else { throw corrupt(path, "duplicate or colliding remap slot") }
                bucketMap[donor] = Int32(entry.targetBucket); localMap[donor] = Int32(slot)
            }
            guard usedLocal.count == entry.eLive else { throw corrupt(path, "remap live count mismatch") }
        }
        return (MLXArray(bucketMap), MLXArray(localMap))
    }

    static func decodeRemapRow(entry: BucketRemapEntry, numExperts: Int, path: String) throws(BasaltError) -> [Int] {
        guard BucketedRaggedPlan.supportedIntegerDTypes.contains(entry.remap.dtype) else { throw corrupt(path, "remap requires integer dtype") }
        var decoded = [Int](repeating: -1, count: numExperts)
        switch entry.remap.dtype {
        case .uint8, .uint16, .uint32, .uint64:
            let wide = entry.remap.asType(.uint64); eval(wide)
            for (donor, raw) in wide.asArray(UInt64.self).enumerated() {
                if entry.hasSentinel && raw == UInt64(entry.eLive) { continue }
                guard raw < UInt64(entry.eLive) else { throw corrupt(path, "unsigned remap OOB at '\(entry.key)'") }
                decoded[donor] = Int(raw)
            }
        default:
            let wide = entry.remap.asType(.int64); eval(wide)
            for (donor, raw) in wide.asArray(Int64.self).enumerated() {
                if raw == -1 || (entry.hasSentinel && raw == Int64(entry.eLive)) { continue }
                guard raw >= 0, raw < Int64(entry.eLive) else { throw corrupt(path, "signed remap OOB at '\(entry.key)'") }
                decoded[donor] = Int(raw)
            }
        }
        return decoded
    }

    static func extractLayerExtras(prefix: String, tensors: [String: MLXArray], hiddenSize: Int, numExperts: Int, consumed: inout Set<String>) throws(BasaltError) -> (bias: MLXArray?, liveMask: MLXArray?, sharedDelta: MLXArray?) {
        var bias: MLXArray?, liveMask: MLXArray?, sharedDelta: MLXArray?
        if let rawBias = tensors["\(prefix)bias"] {
            consumed.insert("\(prefix)bias")
            guard rawBias.ndim == 1, rawBias.dim(0) == hiddenSize, realFloatDTypes.contains(rawBias.dtype) else { throw corrupt("\(prefix)bias", "invalid bias") }
            bias = rawBias
        }
        if let rawLive = tensors["\(prefix)live_r_mask"] {
            consumed.insert("\(prefix)live_r_mask")
            guard rawLive.ndim == 1, rawLive.dim(0) == numExperts, rawLive.dtype == .bool || rawLive.dtype == .uint8 else { throw corrupt("\(prefix)live_r_mask", "invalid live_r_mask") }
            liveMask = rawLive.asType(.bool)
        }
        if let rawDelta = tensors["\(prefix)dW_sh"] {
            consumed.insert("\(prefix)dW_sh")
            guard rawDelta.ndim == 2, rawDelta.dim(0) > 0, rawDelta.dim(1) == hiddenSize, realFloatDTypes.contains(rawDelta.dtype) else { throw corrupt("\(prefix)dW_sh", "invalid dW_sh") }
            sharedDelta = rawDelta
        }
        return (bias, liveMask, sharedDelta)
    }

    static func denseDType(for format: CaleQuantFormat) -> DType? {
        switch format.mode {
        case "bf16": .bfloat16
        case "fp16": .float16
        case "fp32": .float32
        default: nil
        }
    }

    static func sliceLeading(_ tensor: MLXArray, count: Int) -> MLXArray { tensor.dim(0) == count ? tensor : contiguous(tensor[0 ..< count]) }
}

private extension CaleNativeLoader {
    struct PLEGeometry {
        let weightCols, groupCount, rowWeightBytes, rowScalesBytes, rowBiasesBytes: Int
        let weightDType: DType; let scalesDType, biasesDType: DType?; let quantization: NGramQuantization?
    }

    struct PinnedPLEFiles {
        let sourceRoot, rootCanonical: String
        var fileIndices: [String: Int] = [:], urls: [URL] = [], fileSizes: [UInt64] = []

        mutating func pin(_ range: CaleTensorRange, expectedDType: DType, expectedShape: [Int]) throws(BasaltError) -> (Int, Int64) {
            guard CalePLEStoreDescriptor.parseDType(range.dtype) == expectedDType, range.shape == expectedShape, let endOffset = range.endOffset else { throw CaleNativeLoader.invalid(range.file, "PLE tensor range invalid") }
            let rel = sourceRoot == "." ? range.file : "\(sourceRoot)/\(range.file)"
            let idx: Int
            if let existing = fileIndices[rel] { idx = existing } else {
                let fd = try CaleNativeLoader.openContainedDescriptor(relativePath: rel, rootCanonical: rootCanonical)
                let size = try fd.stat().st_size; fd.close()
                idx = urls.count; fileIndices[rel] = idx
                urls.append(URL(fileURLWithPath: CaleNativeLoader.rootPrefix(rootCanonical) + rel)); fileSizes.append(UInt64(size))
            }
            guard endOffset <= fileSizes[idx] else { throw CaleNativeLoader.corrupt(rel, "PLE range exceeds file size") }
            return (idx, try CheckedOffset64.toInt64(range.offset, context: "cale ple range"))
        }

        mutating func pinOptional(_ range: CaleTensorRange?, dtype: DType?, shape: [Int], label: String) throws(BasaltError) -> (Int, Int64)? {
            guard let dtype else { return nil }
            guard let range else { throw CaleNativeLoader.invalid("ple-store.json", "missing PLE \(label)") }
            return try pin(range, expectedDType: dtype, expectedShape: shape)
        }
    }

    static func loadBackboneTensors(layout: CaleLoadedLayout, merged: [String: MLXArray], consumed: Set<String>, rootCanonical: String) throws(BasaltError) -> [String: MLXArray] {
        if layout.format == .coldStandaloneRCMBF16v2 {
            return merged.filter { !consumed.contains($0.key) }
        }
        guard let backboneURL = layout.backboneURL else { return [:] }
        return try loadPinnedSafetensors(url: backboneURL, rootCanonical: rootCanonical)
    }

    static func openPLEStore(layout: CaleLoadedLayout, rootURL: URL, rootCanonical: String) throws(BasaltError) -> NGramRowStore? {
        if layout.format == .coldStandaloneRCMBF16v2 {
            guard !layout.pleEnabled, layout.manifest.pleStore == nil, layout.pleStoreDescriptor == nil else { throw invalid(rootURL.path, "rcm_bf16_v2 requires PLE=OFF") }
            return nil
        }
        if let descriptor = layout.pleStoreDescriptor { return try NGramRowStore(calePLEStore: descriptor, rootDirectory: rootURL) }
        guard let pleSpec = layout.manifest.pleStore else { return nil }
        return try openRangePLEStore(spec: pleSpec, rootCanonical: rootCanonical, layerID: layout.schedule.survivingPLECompactIndices.first ?? 1)
    }

    static func openRangePLEStore(spec: CalePLEStoreSpec, rootCanonical: String, layerID: Int) throws(BasaltError) -> NGramRowStore {
        guard let totalRows = Int(exactly: spec.rowCount), totalRows > 0, let first = spec.shards.first else { throw invalid("ple-store.json", "invalid PLE shard range spec") }
        let geom = try resolvePLEGeometry(spec: spec, firstShard: first)
        var pinned = PinnedPLEFiles(sourceRoot: spec.sourceRoot, rootCanonical: rootCanonical), spans: [NGramShardSpan] = [], cursor = 0
        spans.reserveCapacity(spec.shards.count)
        for (idx, shard) in spec.shards.enumerated() {
            guard let rowStart = Int(exactly: shard.rowStart), let rowCount = Int(exactly: shard.rowCount), rowStart == cursor, rowCount > 0 else { throw invalid("ple-store.json", "non-contiguous PLE shard[\(idx)]") }
            let w = try pinned.pin(shard.weight, expectedDType: geom.weightDType, expectedShape: [rowCount, geom.weightCols])
            let s = try pinned.pinOptional(shard.scales, dtype: geom.scalesDType, shape: [rowCount, geom.groupCount], label: "scales")
            let b = try pinned.pinOptional(shard.biases, dtype: geom.biasesDType, shape: [rowCount, geom.groupCount], label: "biases")
            spans.append(NGramShardSpan(logicalShard: idx, rowStart: rowStart, rowCount: rowCount, weightFileIndex: w.0, weightOffset: w.1, scalesFileIndex: s?.0, scalesOffset: s?.1, biasesFileIndex: b?.0, biasesOffset: b?.1))
            let (next, ov) = cursor.addingReportingOverflow(rowCount)
            guard !ov else { throw invalid("ple-store.json", "PLE row count overflow") }
            cursor = next
        }
        guard cursor == totalRows else { throw invalid("ple-store.json", "PLE shard row sum mismatch") }
        let index = NGramTableIndex(tablePrefix: "cale_ple", totalRows: totalRows, embedDim: spec.rowWidth, weightCols: geom.weightCols, groupCount: geom.groupCount, weightDType: geom.weightDType, scalesDType: geom.scalesDType, biasesDType: geom.biasesDType, quantization: geom.quantization, rowWeightBytes: geom.rowWeightBytes, rowScalesBytes: geom.rowScalesBytes, rowBiasesBytes: geom.rowBiasesBytes, shards: spans)
        return try NGramRowStore(preindexed: index, urls: pinned.urls, config: NGramRowStoreConfig(tablePrefix: "cale_ple", quantization: geom.quantization, layerID: layerID))
    }

    static func resolvePLEGeometry(spec: CalePLEStoreSpec, firstShard: CalePLEShardRange) throws(BasaltError) -> PLEGeometry {
        guard let weightDT = CalePLEStoreDescriptor.parseDType(firstShard.weight.dtype) else { throw invalid("ple-store.json", "unsupported PLE weight dtype") }
        guard let quant = spec.quantization else {
            guard realFloatDTypes.contains(weightDT) else { throw invalid("ple-store.json", "invalid dense PLE dtype") }
            let (rowW, ov) = spec.rowWidth.multipliedReportingOverflow(by: weightDT.size)
            guard !ov, rowW > 0 else { throw invalid("ple-store.json", "PLE row byte overflow") }
            return PLEGeometry(weightCols: spec.rowWidth, groupCount: 0, rowWeightBytes: rowW, rowScalesBytes: 0, rowBiasesBytes: 0, weightDType: weightDT, scalesDType: nil, biasesDType: nil, quantization: nil)
        }
        guard let mode = QuantizationMode(rawValue: quant.mode), mode != .nvfp4, let bits = quant.bits, let gs = quant.groupSize,
              BucketedRaggedPlan.supportedBits.contains(bits), BucketedRaggedPlan.supportedGroupSizes.contains(gs),
              weightDT == .uint32, spec.rowWidth.isMultiple(of: gs), (spec.rowWidth * bits).isMultiple(of: 32),
              let rawScales = firstShard.scales, let scalesDT = CalePLEStoreDescriptor.parseDType(rawScales.dtype) else { throw invalid("ple-store.json", "invalid quantized PLE geometry") }
        let biasesDT: DType? = mode == .affine ? firstShard.biases.flatMap { CalePLEStoreDescriptor.parseDType($0.dtype) } : nil
        guard (mode == .affine ? (biasesDT == scalesDT && realFloatDTypes.contains(scalesDT)) : (scalesDT == .uint8 && firstShard.biases == nil)) else { throw invalid("ple-store.json", "invalid PLE scales/biases dtypes") }
        let weightCols = (spec.rowWidth * bits) / 32, groupCount = spec.rowWidth / gs
        return PLEGeometry(weightCols: weightCols, groupCount: groupCount, rowWeightBytes: weightCols * DType.uint32.size, rowScalesBytes: groupCount * scalesDT.size, rowBiasesBytes: biasesDT.map { groupCount * $0.size } ?? 0, weightDType: .uint32, scalesDType: scalesDT, biasesDType: biasesDT, quantization: NGramQuantization(groupSize: gs, bits: bits, mode: mode))
    }
}
