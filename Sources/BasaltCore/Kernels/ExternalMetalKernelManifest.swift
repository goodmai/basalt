import CryptoKit
import Darwin
import Foundation

public struct ExternalKernelTensorSpec: Codable, Sendable, Equatable, Hashable {
    public let name: String
    public let dtype: KernelIRDType
    public let shape: [Int]
    public let isConstant: Bool

    public init(
        name: String,
        dtype: KernelIRDType,
        shape: [Int],
        isConstant: Bool = false
    ) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.isConstant = isConstant
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name)
        dtype = try c.decode(KernelIRDType.self, forKey: .dtype)
        shape = try c.decode([Int].self, forKey: .shape)
        isConstant = try c.decodeIfPresent(Bool.self, forKey: .isConstant) ?? false
    }
}

public struct ExternalKernelTemplateArgSpec: Codable, Sendable, Equatable, Hashable {
    public enum Kind: String, Codable, Sendable, Equatable, Hashable {
        case dtype
        case int
        case bool
    }

    public let name: String
    public let kind: Kind
    public let dtypeValue: KernelIRDType?
    public let intValue: Int?
    public let boolValue: Bool?

    public init(
        name: String,
        kind: Kind,
        dtypeValue: KernelIRDType? = nil,
        intValue: Int? = nil,
        boolValue: Bool? = nil
    ) {
        self.name = name
        self.kind = kind
        self.dtypeValue = dtypeValue
        self.intValue = intValue
        self.boolValue = boolValue
    }

    public static func dtype(name: String, _ value: KernelIRDType) -> ExternalKernelTemplateArgSpec {
        ExternalKernelTemplateArgSpec(name: name, kind: .dtype, dtypeValue: value)
    }

    public static func int(name: String, _ value: Int) -> ExternalKernelTemplateArgSpec {
        ExternalKernelTemplateArgSpec(name: name, kind: .int, intValue: value)
    }

    public static func bool(name: String, _ value: Bool) -> ExternalKernelTemplateArgSpec {
        ExternalKernelTemplateArgSpec(name: name, kind: .bool, boolValue: value)
    }
}

public struct ExternalKernelDispatchSpec: Codable, Sendable, Equatable, Hashable {
    public let grid: [Int]
    public let threadgroup: [Int]
    public let sharedMemoryBytes: Int
    public let ensureRowContiguous: Bool
    public let atomicOutputs: Bool
    public let templateArgs: [ExternalKernelTemplateArgSpec]

    public init(
        grid: [Int],
        threadgroup: [Int],
        sharedMemoryBytes: Int = 0,
        ensureRowContiguous: Bool = true,
        atomicOutputs: Bool = false,
        templateArgs: [ExternalKernelTemplateArgSpec] = []
    ) {
        self.grid = grid
        self.threadgroup = threadgroup
        self.sharedMemoryBytes = sharedMemoryBytes
        self.ensureRowContiguous = ensureRowContiguous
        self.atomicOutputs = atomicOutputs
        self.templateArgs = templateArgs
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        grid = try c.decode([Int].self, forKey: .grid)
        threadgroup = try c.decode([Int].self, forKey: .threadgroup)
        sharedMemoryBytes = try c.decodeIfPresent(Int.self, forKey: .sharedMemoryBytes) ?? 0
        ensureRowContiguous = try c.decodeIfPresent(Bool.self, forKey: .ensureRowContiguous) ?? true
        atomicOutputs = try c.decodeIfPresent(Bool.self, forKey: .atomicOutputs) ?? false
        templateArgs = try c.decodeIfPresent([ExternalKernelTemplateArgSpec].self, forKey: .templateArgs) ?? []
    }
}

public struct ExternalKernelProvenance: Codable, Sendable, Equatable, Hashable {
    public let sourceISA: KernelSourceISA
    public let sourceCommit: String
    public let transpilerVersion: String
    public let oracleMaxAbsError: Double
    public let dj12ConstantPtrTemplate: Bool
    public let dj18FastMathSanitized: Bool

    public init(
        sourceISA: KernelSourceISA,
        sourceCommit: String = "HEAD",
        transpilerVersion: String = "0.1.0",
        oracleMaxAbsError: Double = 0.0,
        dj12ConstantPtrTemplate: Bool = false,
        dj18FastMathSanitized: Bool = false
    ) {
        self.sourceISA = sourceISA
        self.sourceCommit = sourceCommit
        self.transpilerVersion = transpilerVersion
        self.oracleMaxAbsError = oracleMaxAbsError
        self.dj12ConstantPtrTemplate = dj12ConstantPtrTemplate
        self.dj18FastMathSanitized = dj18FastMathSanitized
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sourceISA = try c.decode(KernelSourceISA.self, forKey: .sourceISA)
        sourceCommit = try c.decodeIfPresent(String.self, forKey: .sourceCommit) ?? "HEAD"
        transpilerVersion = try c.decodeIfPresent(String.self, forKey: .transpilerVersion) ?? "0.1.0"
        oracleMaxAbsError = try c.decodeIfPresent(Double.self, forKey: .oracleMaxAbsError) ?? 0.0
        dj12ConstantPtrTemplate = try c.decodeIfPresent(Bool.self, forKey: .dj12ConstantPtrTemplate) ?? false
        dj18FastMathSanitized = try c.decodeIfPresent(Bool.self, forKey: .dj18FastMathSanitized) ?? false
    }
}

public struct ExternalKernelBundleManifest: Codable, Sendable, Equatable, Hashable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int = ExternalKernelBundleManifest.currentSchemaVersion
    public let kernelName: String
    public let sourceRelativePath: String
    public let sourceSHA256: String
    public var headerSource: String?
    public let inputSpecs: [ExternalKernelTensorSpec]
    public let outputSpecs: [ExternalKernelTensorSpec]
    public let dispatch: ExternalKernelDispatchSpec
    public var tolerance: Double = 1e-4
    public var provenance: ExternalKernelProvenance = ExternalKernelProvenance(sourceISA: .tileIR)

    public init(
        kernelName: String,
        sourceRelativePath: String,
        sourceSHA256: String,
        inputSpecs: [ExternalKernelTensorSpec],
        outputSpecs: [ExternalKernelTensorSpec],
        dispatch: ExternalKernelDispatchSpec
    ) {
        self.kernelName = kernelName
        self.sourceRelativePath = sourceRelativePath
        self.sourceSHA256 = sourceSHA256
        self.inputSpecs = inputSpecs
        self.outputSpecs = outputSpecs
        self.dispatch = dispatch
    }

    public func withMetadata(
        tolerance: Double? = nil,
        provenance: ExternalKernelProvenance? = nil,
        headerSource: String? = nil,
        schemaVersion: Int? = nil
    ) -> ExternalKernelBundleManifest {
        var copy = self
        if let tolerance { copy.tolerance = tolerance }
        if let provenance { copy.provenance = provenance }
        if let headerSource { copy.headerSource = headerSource }
        if let schemaVersion { copy.schemaVersion = schemaVersion }
        return copy
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try c.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? Self.currentSchemaVersion
        kernelName = try c.decode(String.self, forKey: .kernelName)
        sourceRelativePath = try c.decode(String.self, forKey: .sourceRelativePath)
        sourceSHA256 = try c.decode(String.self, forKey: .sourceSHA256)
        headerSource = try c.decodeIfPresent(String.self, forKey: .headerSource)
        inputSpecs = try c.decode([ExternalKernelTensorSpec].self, forKey: .inputSpecs)
        outputSpecs = try c.decode([ExternalKernelTensorSpec].self, forKey: .outputSpecs)
        dispatch = try c.decode(ExternalKernelDispatchSpec.self, forKey: .dispatch)
        tolerance = try c.decode(Double.self, forKey: .tolerance)
        provenance = try c.decode(ExternalKernelProvenance.self, forKey: .provenance)
    }

    public func canonicalJSONData() throws(BasaltError) -> Data {
        try validate()
        return try CanonicalManifestDigest.canonicalJSONData(self)
    }

    public static func decode(fromCanonicalJSON data: Data) throws(BasaltError) -> ExternalKernelBundleManifest {
        let decoded: ExternalKernelBundleManifest
        do {
            decoded = try JSONDecoder().decode(ExternalKernelBundleManifest.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(
                path: "manifest.json",
                reason: "invalid ExternalKernelBundleManifest JSON: \(error.localizedDescription)"
            )
        }
        try decoded.validate()
        return decoded
    }

    public func toIRManifest(
        metalStandard: String = KernelLoweredTarget.metal32.rawValue,
        verified: Bool = false
    ) -> ExternalMetalKernelManifest {
        var ir = ExternalMetalKernelManifest(
            kernelName: kernelName,
            sourceISA: provenance.sourceISA,
            sourceCommit: provenance.sourceCommit,
            entryPoint: kernelName,
            metalStandard: metalStandard,
            metalSourceSHA256: sourceSHA256.lowercased()
        )
        ir.dispatchGrid = dispatch.grid.map(String.init)
        ir.dispatchThreadgroup = dispatch.threadgroup.map(String.init)
        ir.sharedMemoryBytes = dispatch.sharedMemoryBytes
        ir.dj12ConstantPtrTemplate = provenance.dj12ConstantPtrTemplate
        ir.dj18FastMathSanitized = provenance.dj18FastMathSanitized
        ir.oracleMaxAbsError = provenance.oracleMaxAbsError
        ir.verified = verified
        return ir
    }
}

extension ExternalKernelBundleManifest {
    public func validate() throws(BasaltError) {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw .modelConfigurationInvalid(path: kernelName, reason: "unsupported manifest schemaVersion \(schemaVersion)")
        }
        let trimmedName = kernelName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedName.isEmpty, !kernelName.contains("\0") else {
            throw .modelConfigurationInvalid(path: "manifest.json", reason: "kernelName must be non-empty")
        }
        try ExternalKernelBundleLoader.validateRelativePath(sourceRelativePath, label: "sourceRelativePath")
        try Self.validateSHA256Hex(sourceSHA256, path: sourceRelativePath)
        guard tolerance.isFinite, tolerance >= 0 else {
            throw .modelConfigurationInvalid(path: kernelName, reason: "tolerance must be finite and >= 0")
        }
        guard provenance.oracleMaxAbsError.isFinite, provenance.oracleMaxAbsError >= 0 else {
            throw .modelConfigurationInvalid(path: kernelName, reason: "provenance.oracleMaxAbsError must be finite and >= 0")
        }
        try validateTensorSpecs()
        try validateDispatchSpec()
    }

    private func validateTensorSpecs() throws(BasaltError) {
        guard !inputSpecs.isEmpty, inputSpecs.count <= KernelIRLimits.maxBindings else {
            throw .modelConfigurationInvalid(path: kernelName, reason: "inputSpecs count \(inputSpecs.count) out of bounds")
        }
        guard !outputSpecs.isEmpty, outputSpecs.count <= KernelIRLimits.maxBindings else {
            throw .modelConfigurationInvalid(path: kernelName, reason: "outputSpecs count \(outputSpecs.count) out of bounds")
        }
        var seen: Set<String> = []
        for spec in inputSpecs + outputSpecs {
            guard !spec.name.isEmpty, !spec.name.contains("\0"), seen.insert(spec.name).inserted else {
                throw .modelConfigurationInvalid(path: kernelName, reason: "invalid or duplicate tensor spec name '\(spec.name)'")
            }
            guard !spec.shape.isEmpty, spec.shape.count <= KernelIRLimits.maxRank else {
                throw .modelConfigurationInvalid(path: kernelName, reason: "tensor '\(spec.name)' rank \(spec.shape.count) out of bounds")
            }
            var elements: Int64 = 1
            for dim in spec.shape {
                guard dim > 0 else {
                    throw .modelConfigurationInvalid(path: kernelName, reason: "tensor '\(spec.name)' has non-positive dimension \(dim)")
                }
                let (next, overflow) = elements.multipliedReportingOverflow(by: Int64(dim))
                guard !overflow, next <= KernelIRLimits.maxTensorElements else {
                    throw .modelConfigurationInvalid(path: kernelName, reason: "tensor '\(spec.name)' element count exceeds bounds")
                }
                elements = next
            }
        }
    }

    private func validateDispatchSpec() throws(BasaltError) {
        guard dispatch.grid.count == 3, dispatch.grid.allSatisfy({ $0 > 0 }) else {
            throw .modelConfigurationInvalid(path: kernelName, reason: "dispatch.grid must have 3 positive integers")
        }
        guard dispatch.threadgroup.count == 3, dispatch.threadgroup.allSatisfy({ $0 > 0 }) else {
            throw .modelConfigurationInvalid(path: kernelName, reason: "dispatch.threadgroup must have 3 positive integers")
        }
        guard dispatch.sharedMemoryBytes >= 0, dispatch.sharedMemoryBytes <= KernelIRLimits.maxSharedMemoryBytes else {
            throw .modelConfigurationInvalid(path: kernelName, reason: "dispatch.sharedMemoryBytes exceeds \(KernelIRLimits.maxSharedMemoryBytes)")
        }
        for arg in dispatch.templateArgs {
            guard !arg.name.isEmpty, !arg.name.contains("\0") else {
                throw .modelConfigurationInvalid(path: kernelName, reason: "template arg name must be non-empty")
            }
            let validValue: Bool = switch arg.kind {
            case .dtype: arg.dtypeValue != nil
            case .int: arg.intValue != nil
            case .bool: arg.boolValue != nil
            }
            guard validValue else {
                throw .modelConfigurationInvalid(path: kernelName, reason: "template arg '\(arg.name)' missing typed value for \(arg.kind.rawValue)")
            }
        }
    }

    private static func validateSHA256Hex(_ hex: String, path: String) throws(BasaltError) {
        let lower = hex.lowercased()
        let isHex = lower.utf8.allSatisfy { ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102) }
        guard lower.count == 64, isHex else {
            throw .modelConfigurationInvalid(path: path, reason: "sourceSHA256 must be a 64-character hex digest")
        }
    }
}

extension ExternalMetalKernelManifest {
    public func matchesSourceDigest(_ sourceData: Data) -> Bool {
        CanonicalManifestDigest.sha256Hex(of: sourceData) == metalSourceSHA256.lowercased()
    }
}

public struct LoadedExternalKernelBundle: Sendable, Equatable {
    public let bundleRoot: URL
    public let manifestURL: URL
    public let sourceURL: URL
    public let manifest: ExternalKernelBundleManifest
    public let metalSource: String
    public let digestHex: String

    public init(
        bundleRoot: URL,
        manifestURL: URL,
        sourceURL: URL,
        manifest: ExternalKernelBundleManifest,
        metalSource: String,
        digestHex: String
    ) {
        self.bundleRoot = bundleRoot
        self.manifestURL = manifestURL
        self.sourceURL = sourceURL
        self.manifest = manifest
        self.metalSource = metalSource
        self.digestHex = digestHex
    }
}

public enum ExternalKernelBundleLoader {
    public static let defaultManifestFilenames = ["manifest.json", "kernel.x2m.json"]
    public static let maxManifestBytes = 1_048_576
    public static let maxMetalSourceBytes = 4_194_304

    public static func sha256Hex(of source: String) -> String {
        CanonicalManifestDigest.sha256Hex(of: Data(source.utf8))
    }

    public static func load(
        from bundleDirectory: URL,
        manifestFilename: String? = nil
    ) throws(BasaltError) -> LoadedExternalKernelBundle {
        let resolvedRoot = try verifiedBundleDirectory(bundleDirectory)
        let manifestRel = try resolveManifestRelativePath(in: resolvedRoot, override: manifestFilename)
        let manifestCandidate = resolvedRoot.appending(path: manifestRel)
        let (resolvedManifestURL, manifestData) = try readContainedRegularFile(
            manifestCandidate,
            under: resolvedRoot,
            maxBytes: maxManifestBytes
        )
        let manifest = try ExternalKernelBundleManifest.decode(fromCanonicalJSON: manifestData)
        try validateRelativePath(manifest.sourceRelativePath, label: "sourceRelativePath")
        let sourceCandidate = resolvedRoot.appending(path: manifest.sourceRelativePath)
        let (resolvedSourceURL, sourceData) = try readContainedRegularFile(
            sourceCandidate,
            under: resolvedRoot,
            maxBytes: maxMetalSourceBytes
        )
        let digestHex = CanonicalManifestDigest.sha256Hex(of: sourceData)
        guard digestHex == manifest.sourceSHA256.lowercased() else {
            throw .weightsCorrupted(
                path: resolvedSourceURL.path,
                reason: "SHA-256 mismatch: expected \(manifest.sourceSHA256.lowercased()), got \(digestHex)"
            )
        }
        guard let metalSource = String(data: sourceData, encoding: .utf8) else {
            throw .weightsCorrupted(path: resolvedSourceURL.path, reason: "kernel source is not valid UTF-8")
        }
        return LoadedExternalKernelBundle(
            bundleRoot: resolvedRoot,
            manifestURL: resolvedManifestURL,
            sourceURL: resolvedSourceURL,
            manifest: manifest,
            metalSource: metalSource,
            digestHex: digestHex
        )
    }

    public static func validateRelativePath(_ relativePath: String, label: String) throws(BasaltError) {
        guard !relativePath.isEmpty,
              !relativePath.contains("\0"),
              !relativePath.contains("\\"),
              !relativePath.hasPrefix("/") else {
            throw .modelConfigurationInvalid(path: relativePath, reason: "\(label) must be a relative path inside the bundle")
        }
        let parts = relativePath.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.isEmpty, !parts.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else {
            throw .modelConfigurationInvalid(path: relativePath, reason: "\(label) contains invalid path traversal component")
        }
    }

    public static func readContainedRegularFile(
        _ fileURL: URL,
        under rootDirectory: URL,
        maxBytes: Int
    ) throws(BasaltError) -> (resolvedURL: URL, data: Data) {
        let resolvedRoot = rootDirectory.resolvingSymlinksInPath().standardizedFileURL
        guard let canonicalRoot = HubPathContainment.canonicalPath(resolvedRoot.path) else {
            throw .modelConfigurationInvalid(path: rootDirectory.path, reason: "bundle directory does not exist")
        }
        let relative = try verifyIntermediateRealDirectories(
            fileURL,
            rawRoot: rootDirectory.standardizedFileURL,
            resolvedRoot: resolvedRoot,
            canonicalRoot: canonicalRoot
        )
        let targetPath = canonicalRoot.hasSuffix("/") ? canonicalRoot + relative : canonicalRoot + "/" + relative
        let resolvedFile = fileURL.resolvingSymlinksInPath().standardizedFileURL
        let rootPrefix = canonicalRoot.hasSuffix("/") ? canonicalRoot : canonicalRoot + "/"
        guard resolvedFile.path.hasPrefix(rootPrefix),
              let canonicalFile = HubPathContainment.canonicalPath(targetPath),
              canonicalFile.hasPrefix(rootPrefix),
              canonicalFile == resolvedFile.path else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "path escapes bundle directory")
        }
        let data = try readRegularFileNoFollow(at: targetPath, maxBytes: maxBytes)
        return (URL(fileURLWithPath: canonicalFile), data)
    }

    private static func verifiedBundleDirectory(_ bundleDirectory: URL) throws(BasaltError) -> URL {
        let resolved = bundleDirectory.resolvingSymlinksInPath().standardizedFileURL
        var st = stat()
        guard Darwin.lstat(resolved.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else {
            throw .modelConfigurationInvalid(path: bundleDirectory.path, reason: "kernel bundle path is not a directory")
        }
        guard let canonical = HubPathContainment.canonicalPath(resolved.path) else {
            throw .modelConfigurationInvalid(path: bundleDirectory.path, reason: "unable to canonicalize bundle directory")
        }
        return URL(fileURLWithPath: canonical)
    }

    private static func resolveManifestRelativePath(
        in resolvedRoot: URL,
        override: String?
    ) throws(BasaltError) -> String {
        if let override {
            try validateRelativePath(override, label: "manifestFilename")
            return override
        }
        for name in defaultManifestFilenames {
            let candidate = resolvedRoot.appending(path: name)
            var st = stat()
            if Darwin.lstat(candidate.path, &st) == 0 {
                return name
            }
        }
        throw .modelConfigurationInvalid(
            path: resolvedRoot.path,
            reason: "no kernel manifest found (expected \(defaultManifestFilenames.joined(separator: " or ")))"
        )
    }

    private static func verifyIntermediateRealDirectories(
        _ fileURL: URL,
        rawRoot: URL,
        resolvedRoot: URL,
        canonicalRoot: String
    ) throws(BasaltError) -> String {
        let rawPath = fileURL.path
        let rawParts = rawPath.split(separator: "/", omittingEmptySubsequences: false)
        guard !rawPath.isEmpty, !rawPath.contains("\0"), !rawParts.contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "path traversal is forbidden")
        }
        let stdFile = fileURL.standardizedFileURL.path
        let candidates = [canonicalRoot, resolvedRoot.path, rawRoot.path].map {
            $0.hasSuffix("/") ? $0 : $0 + "/"
        }
        guard let matchedPrefix = candidates.first(where: { stdFile.hasPrefix($0) }) else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "path escapes bundle directory")
        }
        let relative = String(stdFile.dropFirst(matchedPrefix.count))
        let components = relative.split(separator: "/", omittingEmptySubsequences: false)
        guard !components.isEmpty, !components.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "invalid relative path inside bundle")
        }
        var cursor = URL(fileURLWithPath: canonicalRoot)
        for component in components.dropLast() {
            cursor = cursor.appending(path: String(component))
            var st = stat()
            guard Darwin.lstat(cursor.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else {
                throw .modelConfigurationInvalid(path: rawPath, reason: "intermediate path escapes bundle or is a symlink")
            }
        }
        return relative
    }

    private static func readRegularFileNoFollow(at path: String, maxBytes: Int) throws(BasaltError) -> Data {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: String(cString: Darwin.strerror(errno)))
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .modelConfigurationInvalid(path: path, reason: "bundle artifact must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= Int64(maxBytes) else {
            throw .modelConfigurationInvalid(path: path, reason: "bundle artifact exceeds \(maxBytes) byte limit")
        }
        do {
            let data = try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: maxBytes + 1) ?? Data()
            guard data.count <= maxBytes else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "bundle artifact exceeds \(maxBytes) byte limit")
            }
            return data
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: error.localizedDescription)
        }
    }
}
