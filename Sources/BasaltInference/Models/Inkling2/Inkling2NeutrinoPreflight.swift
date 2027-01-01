import BasaltCore
import Darwin
import Foundation

public struct Inkling2NeutrinoPreflight: Sendable, Equatable {
    public let detection: NeutrinoModelDetection
    public let geometry: Inkling2NeutrinoGeometry
    public let primaryContainer: NeutrinoFV51Container
    public let draftHeader: NeutrinoEagle3Header?

    public init(
        detection: NeutrinoModelDetection,
        geometry: Inkling2NeutrinoGeometry,
        primaryContainer: NeutrinoFV51Container,
        draftHeader: NeutrinoEagle3Header? = nil
    ) {
        self.detection = detection
        self.geometry = geometry
        self.primaryContainer = primaryContainer
        self.draftHeader = draftHeader
    }
}

extension Inkling2Checkpoint {
    static func preflightNeutrino(
        in directory: URL,
        modelType: String? = NeutrinoModelDetectionCore.modelType,
        path: String? = nil
    ) throws(BasaltError) -> Inkling2NeutrinoPreflight {
        let effectivePath = path ?? directory.path
        guard let result = try preflightNeutrinoIfPresent(in: directory, modelType: modelType, path: effectivePath) else {
            throw .modelConfigurationInvalid(
                path: effectivePath,
                reason: "Directory is not a Neutrino-2 FV51MAC1 checkpoint (missing model_type 'neutrino2' and .weights containers)"
            )
        }
        return result
    }

    static func preflightNeutrinoIfPresent(
        in directory: URL,
        modelType: String?,
        path: String
    ) throws(BasaltError) -> Inkling2NeutrinoPreflight? {
        let isNeutrinoType = NeutrinoModelDetectionCore.isNeutrinoModelType(modelType)
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        let hasWeights = entries.contains { $0.hasSuffix(".weights") }
        let hasManifest = entries.contains(NeutrinoModelDetectionCore.weightsManifestFilename)
        let isInklingType = modelType.map { Inkling2Model.modelTypes.contains($0.lowercased()) } ?? false
        guard isNeutrinoType || hasWeights || (isInklingType && hasManifest) else { return nil }

        let detection: NeutrinoModelDetection
        do throws(NeutrinoDetectionError) {
            detection = try NeutrinoModelDetectionCore.detect(in: directory)
        } catch {
            throw mapDetectionError(error, path: path)
        }
        return try validateDetectedNeutrino(detection, entries: entries, path: path)
    }

    private static func validateDetectedNeutrino(
        _ detection: NeutrinoModelDetection,
        entries: [String],
        path: String
    ) throws(BasaltError) -> Inkling2NeutrinoPreflight? {
        let rootURL = URL(fileURLWithPath: detection.directoryPath, isDirectory: true)
        if let badFile = detection.rejectedWeightFiles.first {
            throw diagnoseRejectedWeightFile(badFile, in: rootURL, path: path)
        }
        if !detection.isNeutrino2 {
            if let draft = detection.draftHead, !entries.contains(where: { $0.hasSuffix(".safetensors") }) {
                throw .weightsCorrupted(
                    path: path,
                    reason: "Neutrino-2 Eagle3 draft container '\(draft.filename)' found without primary FV51MAC1 weights or safetensors"
                )
            }
            return nil
        }
        guard let primaryFile = detection.primaryWeights else {
            throw .weightsCorrupted(
                path: path,
                reason: "Neutrino-2 checkpoint is missing a valid FV51MAC1 .weights container (expected '\(NeutrinoModelDetectionCore.canonicalWeightsFilename)')"
            )
        }
        let primaryContainer = try parseFV51Container(filename: primaryFile.filename, in: rootURL, path: path)
        for extra in detection.additionalWeights {
            _ = try parseFV51Container(filename: extra.filename, in: rootURL, path: path)
        }
        let (geometry, vocabSize) = try validateNeutrinoConfig(in: rootURL, path: path, container: primaryContainer)
        var draftHeader: NeutrinoEagle3Header?
        if let draft = detection.draftHead {
            let header = try validateDraftContainer(draft, in: rootURL, geometry: geometry, path: path)
            if primaryContainer.embeddedConfiguration != nil {
                guard header.vocabSize == vocabSize, header.attention.targetLayerIds == geometry.fourTapVisitIds else {
                    throw .modelConfigurationInvalid(path: path, reason: "Neutrino-2 draft vocabulary or core exit taps mismatch")
                }
            }
            draftHeader = header
        }
        do throws(NeutrinoDetectionError) {
            _ = try NeutrinoModelDetectionCore.estimateRAMBudget(
                contextTokens: 0,
                includeDraftHead: detection.hasDraftHead,
                staticWeightBytes: detection.effectiveStaticWeightBytes,
                draftHeadBytes: detection.effectiveDraftHeadBytes
            )
        } catch {
            throw mapDetectionError(error, path: path)
        }
        return Inkling2NeutrinoPreflight(
            detection: detection,
            geometry: geometry,
            primaryContainer: primaryContainer,
            draftHeader: draftHeader
        )
    }
}

extension Inkling2Checkpoint {
    private static func parseFV51Container(
        filename: String,
        in rootURL: URL,
        path: String
    ) throws(BasaltError) -> NeutrinoFV51Container {
        let fileURL = rootURL.appendingPathComponent(filename)
        do throws(NeutrinoFV51Error) {
            return try NeutrinoFV51Container.parse(fileURL: fileURL, under: rootURL).container
        } catch {
            throw .weightsCorrupted(
                path: path,
                reason: "Neutrino-2 FV51MAC1 container '\(filename)' failed preflight validation: \(error.description)"
            )
        }
    }

    private static func validateNeutrinoConfig(
        in rootURL: URL, path: String, container: NeutrinoFV51Container
    ) throws(BasaltError) -> (Inkling2NeutrinoGeometry, Int) {
        let configURL = rootURL.appendingPathComponent("config.json")
        guard PosixIO.lstat(path: configURL.path) != nil else {
            throw .modelConfigurationInvalid(path: path, reason: "Neutrino-2 checkpoint is missing config.json")
        }
        let data = try HubPathContainment.readContainedFile(
            configURL, under: rootURL, maxBytes: NeutrinoModelDetectionCore.maxConfigBytes
        )
        let config: Inkling2Configuration
        do {
            config = try Inkling2Configuration.neutrinoConfiguration(sidecar: data, container: container)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "Neutrino-2 config.json is invalid: \(error.localizedDescription)")
        }
        let geometry: Inkling2NeutrinoGeometry
        do throws(Inkling2NeutrinoRuntimeError) {
            geometry = try Inkling2NeutrinoGeometry(configuration: config).validated()
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: error.description)
        }
        do throws(Inkling2Configuration.Invalid) {
            _ = try config.validated()
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "Neutrino-2 Inkling-2 config invalid: \(error.description)")
        }
        return (geometry, config.unpaddedVocabSize)
    }

    private static func validateDraftContainer(
        _ draft: NeutrinoDetectedWeightFile,
        in rootURL: URL,
        geometry: Inkling2NeutrinoGeometry,
        path: String
    ) throws(BasaltError) -> NeutrinoEagle3Header {
        let fileURL = rootURL.appendingPathComponent(draft.filename)
        guard HubPathContainment.isContainedOrHubBlob(fileURL, under: rootURL),
              let canonical = HubPathContainment.canonicalPath(fileURL.path) else {
            throw .weightsCorrupted(path: path, reason: "Neutrino-2 Eagle3 draft '\(draft.filename)' escapes model directory")
        }
        let (totalHeaderU64, overflow) = draft.headerLengthBytes.addingReportingOverflow(NeutrinoFV51Constants.prefixBytes)
        guard !overflow, let totalHeader = Int(exactly: totalHeaderU64), totalHeader > 0 else {
            throw .weightsCorrupted(path: path, reason: "Neutrino-2 Eagle3 draft '\(draft.filename)' header length out of bounds")
        }
        let descriptor: PosixFileDescriptor
        do throws(BasaltError) {
            descriptor = try PosixIO.openRegularReadOnly(path: canonical)
        } catch {
            throw .weightsCorrupted(path: path, reason: "Neutrino-2 Eagle3 draft '\(draft.filename)' is unreadable: \(error.localizedDescription)")
        }
        let info: Darwin.stat
        do throws(BasaltError) {
            info = try descriptor.stat()
        } catch {
            throw .weightsCorrupted(path: path, reason: "Neutrino-2 Eagle3 draft '\(draft.filename)' stat failed: \(error.localizedDescription)")
        }
        let fileSize = Int64(info.st_size)
        guard Int64(totalHeader) <= fileSize else {
            throw .weightsCorrupted(path: path, reason: "Neutrino-2 Eagle3 draft '\(draft.filename)' header truncated (\(totalHeader) > \(fileSize))")
        }
        let headerData = try readBoundedPrefix(from: descriptor, count: totalHeader, filename: draft.filename, path: path)
        descriptor.close()
        return try parseAndMatchDraftHeader(
            headerData, fileSize: UInt64(max(0, fileSize)), filename: draft.filename, geometry: geometry, path: path
        )
    }
}

extension Inkling2Checkpoint {
    private static func parseAndMatchDraftHeader(
        _ headerData: Data,
        fileSize: UInt64,
        filename: String,
        geometry: Inkling2NeutrinoGeometry,
        path: String
    ) throws(BasaltError) -> NeutrinoEagle3Header {
        let header: NeutrinoEagle3Header
        do throws(NeutrinoEagle3Error) {
            header = try NeutrinoEagle3Header.parse(headerData, fileSize: fileSize)
        } catch {
            throw .weightsCorrupted(
                path: path,
                reason: "Neutrino-2 Eagle3 draft container '\(filename)' failed preflight validation: \(error.description)"
            )
        }
        guard header.hiddenSize == geometry.hiddenSize else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "Neutrino-2 Eagle3 draft hidden_size \(header.hiddenSize) != model hidden_size \(geometry.hiddenSize)"
            )
        }
        guard header.attention.targetLayerIds.allSatisfy({ (0 ... geometry.totalVisits).contains($0) }) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "Neutrino-2 Eagle3 draft target_layer_ids \(header.attention.targetLayerIds) outside model visits 0...\(geometry.totalVisits)"
            )
        }
        return header
    }

    private static func readBoundedPrefix(
        from descriptor: borrowing PosixFileDescriptor,
        count: Int,
        filename: String,
        path: String
    ) throws(BasaltError) -> Data {
        let fd = descriptor.rawValue
        var bytes = [UInt8](repeating: 0, count: count)
        var offset = 0
        while offset < count {
            let chunk = bytes.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(fd, base + offset, count - offset, off_t(offset))
            }
            if chunk < 0, errno == EINTR { continue }
            guard chunk > 0 else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "Neutrino-2 Eagle3 draft container '\(filename)' truncated during header read"
                )
            }
            offset += chunk
        }
        return Data(bytes)
    }

    private static func diagnoseRejectedWeightFile(_ filename: String, in rootURL: URL, path: String) -> BasaltError {
        do throws(NeutrinoDetectionError) {
            _ = try NeutrinoModelDetectionCore.inspectWeightContainer(
                at: rootURL.appendingPathComponent(filename), under: rootURL
            )
            return .weightsCorrupted(path: path, reason: "Neutrino-2 weight container '\(filename)' was rejected during preflight")
        } catch {
            return .weightsCorrupted(
                path: path,
                reason: "Neutrino-2 weight container '\(filename)' is malformed or truncated: \(error.description)"
            )
        }
    }

    private static func mapDetectionError(_ error: NeutrinoDetectionError, path: String) -> BasaltError {
        switch error {
        case .directoryUnavailable, .invalidConfig, .invalidContextTokens, .budgetOverflow:
            .modelConfigurationInvalid(path: path, reason: error.description)
        case .pathEscapesRoot, .notRegularFile, .fileTooLarge, .invalidWeightsContainer, .invalidManifest:
            .weightsCorrupted(path: path, reason: error.description)
        }
    }
}
