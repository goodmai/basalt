import Darwin
import Foundation

public enum NeutrinoDetectionError: Error, Sendable, Equatable, CustomStringConvertible {
    case directoryUnavailable(String)
    case pathEscapesRoot(String)
    case notRegularFile(String)
    case fileTooLarge(name: String, actual: Int64, limit: Int64)
    case invalidConfig(String)
    case invalidWeightsContainer(name: String, reason: String)
    case invalidManifest(String)
    case invalidContextTokens(Int)
    case budgetOverflow(Int)

    public var description: String {
        switch self {
        case .directoryUnavailable(let path): "Neutrino directory unavailable: \(path)"
        case .pathEscapesRoot(let name): "Neutrino file '\(name)' escapes model root"
        case .notRegularFile(let name): "Neutrino file '\(name)' is not a regular file"
        case .fileTooLarge(let name, let actual, let limit): "Neutrino file '\(name)' size \(actual) > limit \(limit)"
        case .invalidConfig(let reason): "Neutrino config invalid: \(reason)"
        case .invalidWeightsContainer(let name, let reason): "Neutrino container '\(name)' invalid: \(reason)"
        case .invalidManifest(let reason): "Neutrino WEIGHTS_MANIFEST.json invalid: \(reason)"
        case .invalidContextTokens(let tokens): "Neutrino context length \(tokens) must be non-negative"
        case .budgetOverflow(let tokens): "Neutrino RAM budget overflow for context length \(tokens)"
        }
    }
}

public struct NeutrinoLicenseAttribution: Sendable, Codable, Equatable {
    public static let fermionCommunityLicense11 = "Fermion Community License 1.1"
    public static let defaultNotice = "Weights are governed by Fermion Community License 1.1 (non-Apache-2.0); Basalt provides clean-room detection and loading only and never redistributes model weights."

    public let licenseIdentifier: String
    public let licenseFileName: String?
    public let detectedInDirectory: Bool
    public let redistributesWeights: Bool
    public let isApache2Compatible: Bool
    public let attributionNotice: String

    public init(
        licenseIdentifier: String = Self.fermionCommunityLicense11,
        licenseFileName: String? = nil,
        detectedInDirectory: Bool = false,
        redistributesWeights: Bool = false,
        isApache2Compatible: Bool = false,
        attributionNotice: String = Self.defaultNotice
    ) {
        (self.licenseIdentifier, self.licenseFileName, self.detectedInDirectory) = (licenseIdentifier, licenseFileName, detectedInDirectory)
        (self.redistributesWeights, self.isApache2Compatible, self.attributionNotice) = (redistributesWeights, isApache2Compatible, attributionNotice)
    }

    public var isCompliantAttribution: Bool {
        !redistributesWeights && !isApache2Compatible && !licenseIdentifier.isEmpty && !attributionNotice.isEmpty
    }
}

public struct NeutrinoWeightsManifest: Sendable, Codable, Equatable {
    public let format: String?
    public let modelType: String?
    public let averageBPW: Double?
    public let parameterBillions: Double?
    public let declaredFiles: [String]
    public let license: String?

    public init(
        format: String? = nil, modelType: String? = nil, averageBPW: Double? = nil,
        parameterBillions: Double? = nil, declaredFiles: [String] = [], license: String? = nil
    ) {
        (self.format, self.modelType, self.averageBPW) = (format, modelType, averageBPW)
        (self.parameterBillions, self.declaredFiles, self.license) = (parameterBillions, declaredFiles, license)
    }

    public var weightsFiles: [String] { declaredFiles.filter { $0.hasSuffix(".weights") } }
}

public struct NeutrinoDetectedWeightFile: Sendable, Codable, Equatable {
    public enum Kind: String, Sendable, Codable, Equatable {
        case weightsFV51 = "fv51_mac"
        case draftEagle3 = "feag3m01"
    }

    public let filename: String
    public let kind: Kind
    public let headerLengthBytes: UInt64
    public let fileSizeBytes: Int64

    public init(filename: String, kind: Kind, headerLengthBytes: UInt64, fileSizeBytes: Int64) {
        (self.filename, self.kind, self.headerLengthBytes, self.fileSizeBytes) = (filename, kind, headerLengthBytes, fileSizeBytes)
    }
}

public struct NeutrinoFacetDescriptor: Sendable, Codable, Equatable {
    public let quant: String
    public let effectiveBPW: Double
    public let parameterBillions: Double
    public let quantizationAliases: [String]
    public let staticWeightBytes: Int64
    public let licenseIdentifier: String

    public init(
        quant: String = NeutrinoModelDetectionCore.defaultQuant,
        effectiveBPW: Double = NeutrinoModelDetectionCore.defaultEffectiveBPW,
        parameterBillions: Double = NeutrinoModelDetectionCore.defaultParameterBillions,
        quantizationAliases: [String] = ["fv51", "1.45bpw", "sub2bit", "neutrino2"],
        staticWeightBytes: Int64 = NeutrinoModelDetectionCore.defaultStaticWeightBytes,
        licenseIdentifier: String = NeutrinoLicenseAttribution.fermionCommunityLicense11
    ) {
        (self.quant, self.effectiveBPW, self.parameterBillions) = (quant, effectiveBPW, parameterBillions)
        (self.quantizationAliases, self.staticWeightBytes, self.licenseIdentifier) = (quantizationAliases, staticWeightBytes, licenseIdentifier)
    }

    public static let neutrino2 = NeutrinoFacetDescriptor()

    public func toModelDescriptorFacets(id: String, metadata: ModelFacetMetadata = .init()) -> ModelDescriptorFacets {
        let explicit = metadata.author?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let author: String
        let name: String
        if let slash = id.firstIndex(of: "/") {
            let prefix = String(id[..<slash])
            author = explicit.isEmpty ? prefix : explicit
            name = String(id[id.index(after: slash)...])
        } else {
            (author, name) = (explicit, id)
        }
        var facets = ModelDescriptorFacets(id: id, author: author, name: name)
        (facets.quantization, facets.bitWidth, facets.parameterBillions) = (quant, effectiveBPW, parameterBillions)
        (facets.quantizationAliases, facets.sizeBytes) = (quantizationAliases, metadata.sizeBytes ?? staticWeightBytes)
        (facets.modifiedAt, facets.createdAt, facets.downloads, facets.likes) = (metadata.modifiedAt, metadata.createdAt, metadata.downloads, metadata.likes)
        facets.tags = ["neutrino2", quant, "mlx"]
        return facets
    }
}

public enum NeutrinoKVBudgetMode: String, Sendable, Codable, Equatable, CaseIterable {
    case fermionCompact = "fermion_compact"
    case fermionAll4Bit = "fermion_all_4bit"
    case hybridBF16 = "hybrid_bf16"
}

public struct NeutrinoRAMBudgetEstimate: Sendable, Codable, Equatable {
    public struct KVBreakdown: Sendable, Codable, Equatable {
        public let globalBytes: Int64, localBytes: Int64, draftKVBytes: Int64, fixedConvBytes: Int64

        public init(globalBytes: Int64, localBytes: Int64, draftKVBytes: Int64, fixedConvBytes: Int64) {
            (self.globalBytes, self.localBytes, self.draftKVBytes, self.fixedConvBytes) = (globalBytes, localBytes, draftKVBytes, fixedConvBytes)
        }

        public var totalBytes: Int64 {
            Int64(clamping: Int128(globalBytes) + Int128(localBytes) + Int128(draftKVBytes) + Int128(fixedConvBytes))
        }

        public init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let (g, l) = (try c.decode(Int64.self, forKey: .globalBytes), try c.decode(Int64.self, forKey: .localBytes))
            let (d, f) = (try c.decode(Int64.self, forKey: .draftKVBytes), try c.decode(Int64.self, forKey: .fixedConvBytes))
            guard g >= 0, l >= 0, d >= 0, f >= 0, Int128(g) + Int128(l) + Int128(d) + Int128(f) <= Int128(Int64.max) else {
                throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "invalid KVBreakdown"))
            }
            self.init(globalBytes: g, localBytes: l, draftKVBytes: d, fixedConvBytes: f)
        }
    }

    public let contextTokens: Int
    public let kvMode: NeutrinoKVBudgetMode
    public let staticWeightBytes: Int64
    public let draftWeightBytes: Int64
    public let kv: KVBreakdown
    public let draftActive: Bool

    public init(
        contextTokens: Int, kvMode: NeutrinoKVBudgetMode, staticWeightBytes: Int64,
        draftWeightBytes: Int64, kv: KVBreakdown, draftActive: Bool
    ) {
        (self.contextTokens, self.kvMode, self.staticWeightBytes) = (contextTokens, kvMode, staticWeightBytes)
        (self.draftWeightBytes, self.kv, self.draftActive) = (draftWeightBytes, kv, draftActive)
    }

    public var globalKVBytes: Int64 { kv.globalBytes }
    public var localKVBytes: Int64 { kv.localBytes }
    public var draftKVBytes: Int64 { kv.draftKVBytes }
    public var fixedConvStateBytes: Int64 { kv.fixedConvBytes }
    public var totalKVBytes: Int64 { kv.totalBytes }
    public var totalRAMBytes: Int64 {
        Int64(clamping: Int128(staticWeightBytes) + Int128(draftWeightBytes) + Int128(kv.totalBytes))
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let (ctx, mode) = (try c.decode(Int.self, forKey: .contextTokens), try c.decode(NeutrinoKVBudgetMode.self, forKey: .kvMode))
        let (sw, dw) = (try c.decode(Int64.self, forKey: .staticWeightBytes), try c.decode(Int64.self, forKey: .draftWeightBytes))
        let (kv, da) = (try c.decode(KVBreakdown.self, forKey: .kv), try c.decode(Bool.self, forKey: .draftActive))
        guard ctx >= 0, sw >= 0, dw >= 0, Int128(sw) + Int128(dw) + Int128(kv.totalBytes) <= Int128(Int64.max) else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "invalid NeutrinoRAMBudgetEstimate"))
        }
        self.init(contextTokens: ctx, kvMode: mode, staticWeightBytes: sw, draftWeightBytes: dw, kv: kv, draftActive: da)
    }
    public var fits63GBCeiling: Bool { totalRAMBytes <= NeutrinoModelDetectionCore.targetRAMCeilingBytes }
    public var fits16GBMac: Bool { fitLevel(forPhysicalRAMBytes: NeutrinoModelDetectionCore.mac16GBBytes).fitsResident }
    public func fits(ramLimitBytes: Int64) -> Bool { ramLimitBytes >= 0 && totalRAMBytes <= ramLimitBytes }

    public func fitLevel(forWorkingSetBudgetBytes budgetBytes: Int64) -> FitLevel {
        MemoryEvaluator.fitLevel(required: ByteCount(totalRAMBytes), budget: ByteCount(max(0, budgetBytes)))
    }

    public func fitLevel(forPhysicalRAMBytes ramBytes: Int64) -> FitLevel {
        fitLevel(forWorkingSetBudgetBytes: max(0, ramBytes) / 4 * 3)
    }
}

public struct NeutrinoModelDetection: Sendable, Codable, Equatable {
    public struct DetectedContainers: Sendable, Codable, Equatable {
        public let primaryWeights: NeutrinoDetectedWeightFile?
        public let additionalWeights: [NeutrinoDetectedWeightFile]
        public let draftHead: NeutrinoDetectedWeightFile?
        public let rejectedFiles: [String]

        public init(
            primaryWeights: NeutrinoDetectedWeightFile?,
            additionalWeights: [NeutrinoDetectedWeightFile] = [],
            draftHead: NeutrinoDetectedWeightFile? = nil,
            rejectedFiles: [String] = []
        ) {
            (self.primaryWeights, self.additionalWeights, self.draftHead, self.rejectedFiles) =
                (primaryWeights, additionalWeights, draftHead, rejectedFiles)
        }
    }

    public let directoryPath: String
    public let modelType: String?
    public let containers: DetectedContainers
    public let manifest: NeutrinoWeightsManifest?
    public let license: NeutrinoLicenseAttribution
    public let facets: NeutrinoFacetDescriptor

    public init(
        directoryPath: String, modelType: String?, containers: DetectedContainers,
        manifest: NeutrinoWeightsManifest?, license: NeutrinoLicenseAttribution, facets: NeutrinoFacetDescriptor
    ) {
        (self.directoryPath, self.modelType, self.containers) = (directoryPath, modelType, containers)
        (self.manifest, self.license, self.facets) = (manifest, license, facets)
    }

    public var detectedByModelType: Bool { NeutrinoModelDetectionCore.isNeutrinoModelType(modelType) }
    public var primaryWeights: NeutrinoDetectedWeightFile? { containers.primaryWeights }
    public var additionalWeights: [NeutrinoDetectedWeightFile] { containers.additionalWeights }
    public var draftHead: NeutrinoDetectedWeightFile? { containers.draftHead }
    public var rejectedWeightFiles: [String] { containers.rejectedFiles }
    public var isNeutrino2: Bool { detectedByModelType || containers.primaryWeights != nil }
    public var hasDraftHead: Bool { containers.draftHead != nil }
    public var effectiveStaticWeightBytes: Int64 {
        containers.primaryWeights?.fileSizeBytes ?? NeutrinoModelDetectionCore.defaultStaticWeightBytes
    }
    public var effectiveDraftHeadBytes: Int64 {
        containers.draftHead?.fileSizeBytes ?? (hasDraftHead ? NeutrinoModelDetectionCore.defaultDraftHeadBytes : 0)
    }
}

public enum NeutrinoModelDetectionCore: Sendable {
    public static let modelType = "neutrino2"
    public static let canonicalWeightsFilename = "neutrino-2-mac.weights"
    public static let canonicalDraftFilename = "neutrino-2-draft-mac-v4.weights"
    public static let weightsManifestFilename = "WEIGHTS_MANIFEST.json"
    public static let licenseFilename = "LICENSE.md"
    public static let defaultStaticWeightBytes: Int64 = 4_841_920_896
    public static let defaultDraftHeadBytes: Int64 = 137_539_456
    public static let targetContextTokens = 131_072
    public static let targetRAMCeilingBytes: Int64 = 6_300_000_000
    public static let draftContextCutoffTokens = 32_768
    public static let mac16GBBytes: Int64 = 16 * 1_073_741_824
    public static let defaultQuant = "fv51"
    public static let defaultEffectiveBPW = 1.45
    public static let defaultParameterBillions = 26.4
    public static let maxConfigBytes = 4 * 1024 * 1024
    public static let maxManifestBytes = 4 * 1024 * 1024
    public static let maxLicenseBytes = 512 * 1024

    static let globalVisits: Int64 = 8
    static let localVisits: Int64 = 40
    static let localSlidingWindow: Int64 = 1024
    static let fermion4BitBytesPerVisitToken: Int64 = 1152
    static let bf16BytesPerVisitToken: Int64 = 4096
    static let shortConvFixedStateBytes: Int64 = 1_916_928
    static let draftLayerWindows: [Int64] = [1024, 8192, 1024]

    public static let downloadAllowPatterns: [String] = [
        "*.weights", weightsManifestFilename, "config.json", "generation_config.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
        "chat_template.jinja", "tokenizer.model", "vocab.json", "merges.txt", "tiktoken.model", licenseFilename,
    ]
    private static let allowedExactFilenames = Set(downloadAllowPatterns.filter { !$0.hasPrefix("*") })

    public static func isNeutrinoModelType(_ modelType: String?) -> Bool {
        guard let raw = modelType?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return false }
        return raw.lowercased() == self.modelType
    }

    public static func extractModelType(from config: [String: Any]) -> String? {
        if let top = normalizedString(config["model_type"]) { return top }
        if let text = config["text_config"] as? [String: Any], let nested = normalizedString(text["model_type"]) { return nested }
        return nil
    }

    private static func normalizedString(_ value: Any?) -> String? {
        guard let text = (value as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else { return nil }
        return text
    }
}

extension NeutrinoModelDetectionCore {
    public static func detect(in directory: URL) throws(NeutrinoDetectionError) -> NeutrinoModelDetection {
        guard PosixIO.isDirectory(path: directory.path), let canonicalDir = HubPathContainment.canonicalPath(directory.path) else {
            throw .directoryUnavailable(directory.path)
        }
        let rootURL = URL(fileURLWithPath: canonicalDir, isDirectory: true)
        let modelType = try readOptionalConfigModelType(in: rootURL)
        let containers = try scanWeightContainers(in: rootURL)
        let manifest = try readOptionalManifest(in: rootURL)
        let license = try readLicenseAttribution(in: rootURL, manifest: manifest)
        let facets = buildFacetDescriptor(containers: containers, manifest: manifest, license: license)
        return NeutrinoModelDetection(
            directoryPath: canonicalDir, modelType: modelType ?? manifest?.modelType,
            containers: containers, manifest: manifest, license: license, facets: facets
        )
    }

    public static func inspectWeightContainer(at fileURL: URL, under directory: URL) throws(NeutrinoDetectionError) -> NeutrinoDetectedWeightFile {
        let filename = fileURL.lastPathComponent
        guard HubPathContainment.isContainedOrHubBlob(fileURL, under: directory),
              let canonical = HubPathContainment.canonicalPath(fileURL.path) else { throw .pathEscapesRoot(filename) }
        let descriptor: PosixFileDescriptor
        do { descriptor = try PosixIO.openRegularReadOnly(path: canonical) } catch { throw .notRegularFile(filename) }
        let info: Darwin.stat
        do { info = try descriptor.stat() } catch { throw .notRegularFile(filename) }
        let fileSize = Int64(info.st_size)
        guard fileSize >= Int64(NeutrinoFV51Constants.prefixBytes) else {
            throw .invalidWeightsContainer(name: filename, reason: "truncated 16-byte header")
        }
        let prefix = try readHeaderPrefix(from: descriptor, filename: filename)
        descriptor.close()
        return try parseContainerPrefix(prefix, filename: filename, fileSize: fileSize)
    }

    public static func readWeightsManifest(at fileURL: URL, under directory: URL) throws(NeutrinoDetectionError) -> NeutrinoWeightsManifest {
        let data = try readContainedRegularFile(fileURL, under: directory, maxBytes: maxManifestBytes)
        guard let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .invalidManifest("manifest root must be a JSON object")
        }
        return NeutrinoWeightsManifest(
            format: (object["format"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
            modelType: (object["model_type"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
            averageBPW: extractManifestDouble(object, keys: ["avg_bpw", "average_bpw", "effective_bpw"], range: 0.5 ... 8.0),
            parameterBillions: extractManifestDouble(object, keys: ["parameter_billions", "parameters_b"], range: 0.01 ... 10_000.0),
            declaredFiles: try extractManifestFiles(from: object),
            license: (object["license"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        )
    }

    private static func readOptionalConfigModelType(in rootURL: URL) throws(NeutrinoDetectionError) -> String? {
        let configURL = rootURL.appendingPathComponent("config.json")
        guard PosixIO.lstat(path: configURL.path) != nil else { return nil }
        let data = try readContainedRegularFile(configURL, under: rootURL, maxBytes: maxConfigBytes)
        guard let json = (try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)) as? [String: Any] else {
            throw .invalidConfig("config.json must be a JSON object")
        }
        return extractModelType(from: json)
    }

    private static func readOptionalManifest(in rootURL: URL) throws(NeutrinoDetectionError) -> NeutrinoWeightsManifest? {
        let manifestURL = rootURL.appendingPathComponent(weightsManifestFilename)
        guard PosixIO.lstat(path: manifestURL.path) != nil else { return nil }
        return try readWeightsManifest(at: manifestURL, under: rootURL)
    }

    private static func readLicenseAttribution(
        in rootURL: URL, manifest: NeutrinoWeightsManifest?
    ) throws(NeutrinoDetectionError) -> NeutrinoLicenseAttribution {
        let licenseURL = rootURL.appendingPathComponent(licenseFilename)
        guard PosixIO.lstat(path: licenseURL.path) != nil else {
            return NeutrinoLicenseAttribution(licenseIdentifier: manifest?.license ?? NeutrinoLicenseAttribution.fermionCommunityLicense11)
        }
        let data = try readContainedRegularFile(licenseURL, under: rootURL, maxBytes: maxLicenseBytes)
        let text = String(decoding: data, as: UTF8.self)
        let hasFermion = text.range(of: "Fermion Community License 1.1", options: .caseInsensitive) != nil
        let identifier = hasFermion ? NeutrinoLicenseAttribution.fermionCommunityLicense11 : (manifest?.license ?? NeutrinoLicenseAttribution.fermionCommunityLicense11)
        return NeutrinoLicenseAttribution(licenseIdentifier: identifier, licenseFileName: licenseFilename, detectedInDirectory: true)
    }

    private static func scanWeightContainers(in rootURL: URL) throws(NeutrinoDetectionError) -> NeutrinoModelDetection.DetectedContainers {
        let entries: [String]
        do { entries = try FileManager.default.contentsOfDirectory(atPath: rootURL.path).sorted() }
        catch { throw .directoryUnavailable(rootURL.path) }
        var fv51: [NeutrinoDetectedWeightFile] = []
        var draftHead: NeutrinoDetectedWeightFile?
        var rejected: [String] = []
        for name in entries where HubPathContainment.isSafePathComponent(name) && name.hasSuffix(".weights") {
            do throws(NeutrinoDetectionError) {
                let detected = try inspectWeightContainer(at: rootURL.appendingPathComponent(name), under: rootURL)
                if detected.kind == .weightsFV51 { fv51.append(detected) }
                else if draftHead == nil || detected.filename == canonicalDraftFilename { draftHead = detected }
            } catch { rejected.append(name) }
        }
        let primaryIdx = fv51.firstIndex(where: { $0.filename == canonicalWeightsFilename }) ?? fv51.indices.first
        let additional = fv51.enumerated().compactMap { $0.offset == primaryIdx ? nil : $0.element }
        return NeutrinoModelDetection.DetectedContainers(
            primaryWeights: primaryIdx.map { fv51[$0] }, additionalWeights: additional, draftHead: draftHead, rejectedFiles: rejected
        )
    }
}

extension NeutrinoModelDetectionCore {
    private static func readContainedRegularFile(_ fileURL: URL, under directory: URL, maxBytes: Int) throws(NeutrinoDetectionError) -> Data {
        let filename = fileURL.lastPathComponent
        guard HubPathContainment.isContainedOrHubBlob(fileURL, under: directory),
              let canonical = HubPathContainment.canonicalPath(fileURL.path) else { throw .pathEscapesRoot(filename) }
        let descriptor: PosixFileDescriptor
        do { descriptor = try PosixIO.openRegularReadOnly(path: canonical) } catch { throw .notRegularFile(filename) }
        let info: Darwin.stat
        do { info = try descriptor.stat() } catch { throw .notRegularFile(filename) }
        let size = Int64(info.st_size)
        guard size >= 0, size <= Int64(maxBytes) else { throw .fileTooLarge(name: filename, actual: size, limit: Int64(maxBytes)) }
        do { return try descriptor.readAll(maxBytes: maxBytes, path: filename) } catch { throw .notRegularFile(filename) }
    }

    private static func readHeaderPrefix(from descriptor: borrowing PosixFileDescriptor, filename: String) throws(NeutrinoDetectionError) -> [UInt8] {
        let fd = descriptor.rawValue
        var bytes = [UInt8](repeating: 0, count: Int(NeutrinoFV51Constants.prefixBytes))
        var offset = 0
        while offset < bytes.count {
            let count = bytes.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(fd, base + offset, raw.count - offset, off_t(offset))
            }
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { throw .invalidWeightsContainer(name: filename, reason: "short header read") }
            offset += count
        }
        return bytes
    }

    private static func parseContainerPrefix(_ bytes: [UInt8], filename: String, fileSize: Int64) throws(NeutrinoDetectionError) -> NeutrinoDetectedWeightFile {
        let magic = String(decoding: bytes[0 ..< 8], as: UTF8.self)
        let kind: NeutrinoDetectedWeightFile.Kind
        if magic == NeutrinoFV51Constants.magicString { kind = .weightsFV51 }
        else if magic == NeutrinoEagle3Header.magic { kind = .draftEagle3 }
        else { throw .invalidWeightsContainer(name: filename, reason: "unsupported magic '\(magic)'") }
        var headerLength: UInt64 = 0
        for idx in 0 ..< 8 { headerLength |= UInt64(bytes[8 + idx]) << UInt64(idx * 8) }
        let (headerEnd, overflow) = headerLength.addingReportingOverflow(NeutrinoFV51Constants.prefixBytes)
        guard headerLength > 0, headerLength <= NeutrinoFV51Constants.maxHeaderBytes, !overflow, headerEnd <= UInt64(fileSize) else {
            throw .invalidWeightsContainer(name: filename, reason: "header length \(headerLength) out of bounds")
        }
        return NeutrinoDetectedWeightFile(filename: filename, kind: kind, headerLengthBytes: headerLength, fileSizeBytes: fileSize)
    }

    private static func extractManifestFiles(from object: [String: Any]) throws(NeutrinoDetectionError) -> [String] {
        var collected: [String] = []
        if let list = object["files"] as? [String] { collected.append(contentsOf: list) }
        else if let items = object["files"] as? [[String: Any]] {
            for item in items {
                if let name = (item["filename"] as? String) ?? (item["path"] as? String) ?? (item["name"] as? String) { collected.append(name) }
            }
        } else if let map = object["files"] as? [String: Any] { collected.append(contentsOf: map.keys.sorted()) }
        for key in ["weights_file", "draft_file"] { if let single = object[key] as? String { collected.append(single) } }
        var (unique, seen) = ([String](), Set<String>())
        for raw in collected {
            guard HubPathContainment.isSafePathComponent(raw) else { throw .invalidManifest("unsafe filename '\(raw)'") }
            if seen.insert(raw).inserted { unique.append(raw) }
        }
        return unique
    }

    private static func extractManifestDouble(_ object: [String: Any], keys: [String], range: ClosedRange<Double>) -> Double? {
        for key in keys {
            if let num = object[key] as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID(), num.doubleValue.isFinite, range.contains(num.doubleValue) {
                return num.doubleValue
            }
        }
        return nil
    }

    private static func buildFacetDescriptor(
        containers: NeutrinoModelDetection.DetectedContainers, manifest: NeutrinoWeightsManifest?, license: NeutrinoLicenseAttribution
    ) -> NeutrinoFacetDescriptor {
        let bpw = manifest?.averageBPW ?? defaultEffectiveBPW
        let params = manifest?.parameterBillions ?? defaultParameterBillions
        return NeutrinoFacetDescriptor(
            quant: defaultQuant, effectiveBPW: bpw, parameterBillions: params,
            quantizationAliases: [defaultQuant, "\(ModelDescriptorFacets.trimDecimal(bpw))bpw", "sub2bit", modelType],
            staticWeightBytes: containers.primaryWeights?.fileSizeBytes ?? defaultStaticWeightBytes,
            licenseIdentifier: license.licenseIdentifier
        )
    }
}

extension NeutrinoModelDetectionCore {
    public static func isDraftActive(contextTokens: Int, requestedDraftTokens: Int = 0) -> Bool {
        guard contextTokens >= 0, requestedDraftTokens >= 0 else { return false }
        let (projected, overflow) = contextTokens.addingReportingOverflow(requestedDraftTokens)
        return !overflow && projected <= draftContextCutoffTokens
    }

    public static func estimateRAMBudget(
        contextTokens: Int, kvMode: NeutrinoKVBudgetMode = .fermionCompact, includeDraftHead: Bool = false,
        staticWeightBytes: Int64 = defaultStaticWeightBytes, draftHeadBytes: Int64 = defaultDraftHeadBytes
    ) throws(NeutrinoDetectionError) -> NeutrinoRAMBudgetEstimate {
        guard contextTokens >= 0, staticWeightBytes >= 0, draftHeadBytes >= 0 else { throw .invalidContextTokens(contextTokens) }
        let tokens = Int64(contextTokens)
        let (globalBytes, localBytes) = try computeKVBytes(tokens: tokens, kvMode: kvMode, contextTokens: contextTokens)
        let draftActive = includeDraftHead && isDraftActive(contextTokens: contextTokens)
        let activeDraftWeights = draftActive ? draftHeadBytes : 0
        let draftKVBytes = draftActive ? try computeDraftKVBytes(tokens: tokens, contextTokens: contextTokens) : 0
        let kv = NeutrinoRAMBudgetEstimate.KVBreakdown(
            globalBytes: globalBytes, localBytes: localBytes, draftKVBytes: draftKVBytes, fixedConvBytes: shortConvFixedStateBytes
        )
        let totalKV = try checkedAdd(
            try checkedAdd(globalBytes, localBytes, contextTokens: contextTokens),
            try checkedAdd(draftKVBytes, shortConvFixedStateBytes, contextTokens: contextTokens),
            contextTokens: contextTokens
        )
        _ = try checkedAdd(try checkedAdd(staticWeightBytes, activeDraftWeights, contextTokens: contextTokens), totalKV, contextTokens: contextTokens)
        return NeutrinoRAMBudgetEstimate(
            contextTokens: contextTokens, kvMode: kvMode, staticWeightBytes: staticWeightBytes,
            draftWeightBytes: activeDraftWeights, kv: kv, draftActive: draftActive
        )
    }

    public static func maxContextTokens(
        ramLimitBytes: Int64 = targetRAMCeilingBytes, kvMode: NeutrinoKVBudgetMode = .fermionCompact,
        staticWeightBytes: Int64 = defaultStaticWeightBytes
    ) -> Int {
        let fixedBase = Int128(max(0, staticWeightBytes)) + Int128(shortConvFixedStateBytes)
        guard ramLimitBytes > 0, Int128(ramLimitBytes) >= fixedBase else { return 0 }
        let room = Int128(ramLimitBytes) - fixedBase
        let (globalRate, localRate) = visitRates(for: kvMode)
        let localCap = Int128(localRate) * Int128(localSlidingWindow)
        let combined = Int128(globalRate) + Int128(localRate)
        if combined > 0, room / combined < Int128(localSlidingWindow) { return Int(clamping: room / combined) }
        guard room >= localCap, globalRate > 0 else { return 0 }
        return Int(clamping: (room - localCap) / Int128(globalRate))
    }

    public static func isAllowedDownloadPath(_ relativePath: String) -> Bool {
        guard !relativePath.isEmpty, !relativePath.hasPrefix("/"), !relativePath.contains("\\"), !relativePath.contains("\0") else { return false }
        let components = relativePath.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard !components.isEmpty, components.allSatisfy({ HubPathContainment.isSafePathComponent($0) && !$0.hasPrefix(".") }),
              let filename = components.last else { return false }
        return allowedExactFilenames.contains(filename) || (filename.hasSuffix(".weights") && filename.count > ".weights".count)
    }

    public static func filterDownloadableFiles(_ filenames: [String]) -> [String] {
        var (allowed, seen) = ([String](), Set<String>())
        for path in filenames where isAllowedDownloadPath(path) && seen.insert(path).inserted { allowed.append(path) }
        return allowed
    }

    public static func facetDescriptor(detection: NeutrinoModelDetection? = nil) -> NeutrinoFacetDescriptor { detection?.facets ?? .neutrino2 }

    public static func modelFacets(
        id: String, detection: NeutrinoModelDetection? = nil, metadata: ModelFacetMetadata = .init()
    ) -> ModelDescriptorFacets {
        facetDescriptor(detection: detection).toModelDescriptorFacets(id: id, metadata: metadata)
    }

    private static func visitRates(for kvMode: NeutrinoKVBudgetMode) -> (globalPerToken: Int64, localPerToken: Int64) {
        switch kvMode {
        case .fermionCompact: (globalVisits * fermion4BitBytesPerVisitToken, localVisits * bf16BytesPerVisitToken)
        case .fermionAll4Bit: (globalVisits * fermion4BitBytesPerVisitToken, localVisits * fermion4BitBytesPerVisitToken)
        case .hybridBF16: (globalVisits * bf16BytesPerVisitToken, localVisits * bf16BytesPerVisitToken)
        }
    }

    private static func computeKVBytes(tokens: Int64, kvMode: NeutrinoKVBudgetMode, contextTokens: Int) throws(NeutrinoDetectionError) -> (Int64, Int64) {
        let (globalRate, localRate) = visitRates(for: kvMode)
        return (try checkedMul(tokens, globalRate, contextTokens: contextTokens), try checkedMul(min(tokens, localSlidingWindow), localRate, contextTokens: contextTokens))
    }

    private static func computeDraftKVBytes(tokens: Int64, contextTokens: Int) throws(NeutrinoDetectionError) -> Int64 {
        var total: Int64 = 0
        for window in draftLayerWindows {
            total = try checkedAdd(total, try checkedMul(min(tokens, window), bf16BytesPerVisitToken, contextTokens: contextTokens), contextTokens: contextTokens)
        }
        return total
    }

    private static func checkedMul(_ lhs: Int64, _ rhs: Int64, contextTokens: Int) throws(NeutrinoDetectionError) -> Int64 {
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else { throw .budgetOverflow(contextTokens) }
        return product
    }

    private static func checkedAdd(_ lhs: Int64, _ rhs: Int64, contextTokens: Int) throws(NeutrinoDetectionError) -> Int64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else { throw .budgetOverflow(contextTokens) }
        return sum
    }
}
