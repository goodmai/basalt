import BasaltCore
import Darwin
import Foundation

public enum NeutrinoContainerMagic: String, Sendable, Codable, Equatable, CaseIterable {
    case weightsV51Mac = "FV51MAC1"
    case draftEagle3V2 = "FEAG3M01"

    public static let headerPrefixByteCount = 16
    public static let maxHeaderBytes: UInt64 = 16 * 1024 * 1024

    public var expectedFormatPrefix: String {
        switch self {
        case .weightsV51Mac: "fermion_v51_mac_v1"
        case .draftEagle3V2: "fermion_v51_eagle3_v2_nf4_mac_v2"
        }
    }
}

public struct NeutrinoContainerSignature: Sendable, Codable, Equatable {
    public let filename: String
    public let magic: NeutrinoContainerMagic
    public let headerLengthBytes: UInt64
    public let fileSizeBytes: Int64

    public init(filename: String, magic: NeutrinoContainerMagic, headerLengthBytes: UInt64, fileSizeBytes: Int64) {
        self.filename = filename
        self.magic = magic
        self.headerLengthBytes = headerLengthBytes
        self.fileSizeBytes = fileSizeBytes
    }
}

public struct NeutrinoCheckpointInspection: Sendable, Codable, Equatable {
    public let directoryPath: String
    public let weights: NeutrinoContainerSignature?
    public let draftHead: NeutrinoContainerSignature?
    public let rejectedEntries: [String]

    public init(
        directoryPath: String,
        weights: NeutrinoContainerSignature?,
        draftHead: NeutrinoContainerSignature?,
        rejectedEntries: [String] = []
    ) {
        self.directoryPath = directoryPath
        self.weights = weights
        self.draftHead = draftHead
        self.rejectedEntries = rejectedEntries
    }

    public var isNeutrino2Checkpoint: Bool { weights != nil }
    public var hasDraftHead: Bool { draftHead != nil }
}

public enum NeutrinoInspectionError: Error, Sendable, Equatable {
    case directoryUnavailable(String)
    case pathEscapesRoot(String)
    case notRegularFile(String)
    case truncatedHeader(String)
    case unknownMagic(String)
    case invalidHeaderLength(String, UInt64)
}

public enum NeutrinoWeightTier: String, Sendable, Codable, Equatable, CaseIterable {
    case appleSiliconFV51 = "fv51_mac"
    case cudaPacked = "fv51_cuda"
    case officialNVFP4 = "official_nvfp4"
    case referenceBF16 = "reference_bf16"
}

public enum NeutrinoKVStorageMode: String, Sendable, Codable, Equatable, CaseIterable {
    case fermionKV4Bit = "fermion_kv_4bit"
    case hybridBF16 = "hybrid_swa_bf16"
    case unwindowedBF16 = "unwindowed_bf16"
}

public struct NeutrinoMemoryEstimate: Sendable, Codable, Equatable {
    public let contextTokens: Int
    public let weightTier: NeutrinoWeightTier
    public let kvMode: NeutrinoKVStorageMode
    public let draftActive: Bool
    public let weightBytes: Int64
    public let draftWeightBytes: Int64
    public let globalKVBytes: Int64
    public let localKVBytes: Int64
    public let draftKVBytes: Int64
    public let fixedConvStateBytes: Int64

    public var totalKVBytes: Int64 { globalKVBytes + localKVBytes + draftKVBytes + fixedConvStateBytes }
    public var totalBytes: Int64 { weightBytes + draftWeightBytes + totalKVBytes }
    public func fits(ramLimitBytes: Int64) -> Bool { totalBytes <= ramLimitBytes }
}

public enum NeutrinoDraftRefusalReason: String, Sendable, Codable, Equatable, CaseIterable {
    case draftHeadNotPresent = "draft_head_not_present"
    case invalidContextTokens = "invalid_context_tokens"
    case invalidLookaheadTokens = "invalid_lookahead_tokens"
    case contextExceedsCutoff = "context_exceeds_cutoff"
    case lookaheadExceedsMaximum = "lookahead_exceeds_maximum"
}

public enum NeutrinoDraftDecision: Sendable, Codable, Equatable {
    case enabled(lookaheadTokens: Int, remainingContextHeadroom: Int)
    case disabled(reason: NeutrinoDraftRefusalReason)
}

public enum NeutrinoValidationError: Error, Sendable, Equatable {
    case negativeContextTokens(Int)
    case contextTokensOverflow(Int)
    case draftRefused(NeutrinoDraftRefusalReason)
}

public struct NeutrinoWeightFootprints: Sendable, Codable, Equatable {
    public let appleSiliconBytes: Int64
    public let cudaBytes: Int64
    public let officialNVFP4Bytes: Int64
    public let referenceBF16Bytes: Int64
    public let draftHeadBytes: Int64
    public let canonicalAppleSiliconFilename: String
    public let canonicalDraftFilename: String

    public func bytes(for tier: NeutrinoWeightTier) -> Int64 {
        switch tier {
        case .appleSiliconFV51: appleSiliconBytes
        case .cudaPacked: cudaBytes
        case .officialNVFP4: officialNVFP4Bytes
        case .referenceBF16: referenceBF16Bytes
        }
    }
}

public struct NeutrinoDraftPolicy: Sendable, Codable, Equatable {
    public let maxLookaheadTokens: Int
    public let contextCutoffTokens: Int
    public let tapLayerIDs: [Int]
    public let tapCaptureMode: String
    public let layerWindows: [Int]
    public let shortlistVocabSize: Int
    public let losslessRejectionSampling: Bool

    public func allowsDrafting(atContextTokens contextTokens: Int) -> Bool {
        contextTokens >= 0 && contextTokens < contextCutoffTokens
    }

    public func evaluate(contextTokens: Int, requestedLookahead: Int, draftHeadPresent: Bool) -> NeutrinoDraftDecision {
        guard draftHeadPresent else { return .disabled(reason: .draftHeadNotPresent) }
        guard contextTokens >= 0 else { return .disabled(reason: .invalidContextTokens) }
        guard requestedLookahead >= 1 else { return .disabled(reason: .invalidLookaheadTokens) }
        guard requestedLookahead <= maxLookaheadTokens else { return .disabled(reason: .lookaheadExceedsMaximum) }
        let (projected, overflow) = contextTokens.addingReportingOverflow(requestedLookahead)
        guard !overflow, projected <= contextCutoffTokens else { return .disabled(reason: .contextExceedsCutoff) }
        return .enabled(lookaheadTokens: requestedLookahead, remainingContextHeadroom: contextCutoffTokens - projected)
    }

    public func validate(
        contextTokens: Int,
        requestedLookahead: Int,
        draftHeadPresent: Bool
    ) throws(NeutrinoValidationError) -> Int {
        switch evaluate(contextTokens: contextTokens, requestedLookahead: requestedLookahead, draftHeadPresent: draftHeadPresent) {
        case .enabled(let lookahead, _): return lookahead
        case .disabled(let reason): throw .draftRefused(reason)
        }
    }
}

public struct NeutrinoFermionKVBudget: Sendable, Codable, Equatable {
    public let targetContextTokens: Int
    public let ramCeilingBytes: Int64
    public let kvBits: Int
    public let quantizedGroupSize: Int
}

public struct NeutrinoLicenseMetadata: Sendable, Codable, Equatable {
    public let identifier: String
    public let isApache2Compatible: Bool
    public let redistributesWeights: Bool
    public let bundlesProprietaryRuntime: Bool
    public let requiresCleanRoomReader: Bool
    public let nonApacheWarning: String

    public var satisfiesCleanRoomBoundary: Bool {
        !isApache2Compatible && !redistributesWeights && !bundlesProprietaryRuntime && requiresCleanRoomReader && !nonApacheWarning.isEmpty
    }
}

public enum NeutrinoGateCProbeDomain: String, Sendable, Codable, Equatable, CaseIterable {
    case gpqaDiamondScience = "gpqa_diamond_science"
    case strictIFEval = "ifeval_strict"
    case strictJSONToolCall = "strict_json_tool_call"
    case longContextRecall131K = "long_context_recall_131k"
    case draftCutoff32KTransition = "draft_cutoff_32k_transition"
    case numericStabilityZeroNaN = "numeric_stability_zero_nan"
}

public struct NeutrinoBenchmarkSignal: Sendable, Codable, Equatable {
    public let benchmark: String
    public let baselineScore: Double
    public let reportedScore: Double
    public let isDegradationZone: Bool

    public var retentionRatio: Double { baselineScore > 0 ? reportedScore / baselineScore : 0 }
    public var absoluteDrop: Double { max(0, baselineScore - reportedScore) }
}

public struct NeutrinoGateCContract: Sendable, Codable, Equatable {
    public let epistemicStatus: String
    public let reportedAggregateRetention: Double
    public let plainThroughputTargetTokPerSec: Double
    public let draftThroughputTargetTokPerSec: Double
    public let benchmarkSignals: [NeutrinoBenchmarkSignal]
    public let requiredProbeDomains: [NeutrinoGateCProbeDomain]

    public var degradationZones: [NeutrinoBenchmarkSignal] { benchmarkSignals.filter(\.isDegradationZone) }

    public func missingRequiredDomains(covered: Set<NeutrinoGateCProbeDomain>) -> [NeutrinoGateCProbeDomain] {
        requiredProbeDomains.filter { !covered.contains($0) }
    }

    public func isComplete(covered: Set<NeutrinoGateCProbeDomain>) -> Bool {
        missingRequiredDomains(covered: covered).isEmpty
    }
}

public struct Inkling2NeutrinoProfile: Sendable, Codable, Equatable {
    public let modelID: String
    public let draftModelID: String
    public let baseArchitecture: String
    public let modelTypes: [String]
    public let parameterCount: Int64
    public let averageBitsPerWeight: Double
    public let totalLayers: Int
    public let globalLayerIDs: [Int]
    public let localLayerCount: Int
    public let slidingWindowSize: Int
    public let loopCoreStart: Int
    public let loopCoreEnd: Int
    public let loopPasses: Int
    public let attentionHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let hiddenSize: Int
    public let shortConvKernelSize: Int
    public let vocabSize: Int
    public let unpaddedVocabSize: Int
    public let eosTokenID: Int
    public let weights: NeutrinoWeightFootprints
    public let draftPolicy: NeutrinoDraftPolicy
    public let kvBudget: NeutrinoFermionKVBudget
    public let license: NeutrinoLicenseMetadata
    public let gateC: NeutrinoGateCContract

    public var totalVisits: Int {
        let layers = max(0, totalLayers)
        let start = min(max(0, loopCoreStart), layers)
        let end = min(max(start, loopCoreEnd), layers)
        return layers + max(0, loopPasses - 1) * (end - start)
    }

    public var globalVisits: Int {
        let layers = max(0, totalLayers)
        let start = min(max(0, loopCoreStart), layers)
        let end = min(max(start, loopCoreEnd), layers)
        let globalSet = Set(globalLayerIDs)
        let prelude = (0 ..< start).count { globalSet.contains($0) }
        let core = (start ..< end).count { globalSet.contains($0) }
        let coda = (end ..< layers).count { globalSet.contains($0) }
        return prelude + core * max(1, loopPasses) + coda
    }

    public var localVisits: Int { totalVisits - globalVisits }

    public var shortConvFixedStateBytes: Int64 {
        guard shortConvKernelSize > 1 else { return 0 }
        let channels = Int64(2 * kvHeads * headDim + 2 * hiddenSize)
        return Int64(totalVisits) * Int64(shortConvKernelSize - 1) * channels * 2
    }

    public static let neutrino2 = Inkling2NeutrinoProfile(
        modelID: "FermionResearch/Neutrino-2",
        draftModelID: "FermionResearch/Neutrino-2-Draft",
        baseArchitecture: "Inkling2LoopForConditionalGeneration",
        modelTypes: ["neutrino2", "inkling2_loop", "inkling2_loop_text"],
        parameterCount: 26_400_000_000,
        averageBitsPerWeight: 1.45,
        totalLayers: 24,
        globalLayerIDs: [5, 11, 17, 23],
        localLayerCount: 20,
        slidingWindowSize: 1024,
        loopCoreStart: 6,
        loopCoreEnd: 18,
        loopPasses: 3,
        attentionHeads: 24,
        kvHeads: 8,
        headDim: 128,
        hiddenSize: 2304,
        shortConvKernelSize: 4,
        vocabSize: 201_024,
        unpaddedVocabSize: 200_058,
        eosTokenID: 200_006,
        weights: NeutrinoWeightFootprints(
            appleSiliconBytes: 4_841_920_896,
            cudaBytes: 4_795_427_584,
            officialNVFP4Bytes: 19_530_000_000,
            referenceBF16Bytes: 52_140_000_000,
            draftHeadBytes: 137_539_456,
            canonicalAppleSiliconFilename: "neutrino-2-mac.weights",
            canonicalDraftFilename: "neutrino-2-draft-mac-v4.weights"
        ),
        draftPolicy: NeutrinoDraftPolicy(
            maxLookaheadTokens: 16,
            contextCutoffTokens: 32_768,
            tapLayerIDs: [17, 29, 41, 48],
            tapCaptureMode: "core_exit_post_l17_plus_final_norm",
            layerWindows: [1024, 8192, 1024],
            shortlistVocabSize: 32_826,
            losslessRejectionSampling: true
        ),
        kvBudget: NeutrinoFermionKVBudget(targetContextTokens: 131_072, ramCeilingBytes: 6_300_000_000, kvBits: 4, quantizedGroupSize: 64),
        license: NeutrinoLicenseMetadata(
            identifier: "Fermion Community License 1.1",
            isApache2Compatible: false,
            redistributesWeights: false,
            bundlesProprietaryRuntime: false,
            requiresCleanRoomReader: true,
            nonApacheWarning: "Weights are governed by Fermion Community License 1.1 (non-Apache-2.0); Basalt provides a clean-room Metal reader only and never redistributes weights or proprietary Fermion binaries."
        ),
        gateC: NeutrinoGateCContract(
            epistemicStatus: "self_reported_unverified",
            reportedAggregateRetention: 0.988,
            plainThroughputTargetTokPerSec: 44.4,
            draftThroughputTargetTokPerSec: 102.1,
            benchmarkSignals: [
                NeutrinoBenchmarkSignal(benchmark: "GPQA-Diamond", baselineScore: 0.8561, reportedScore: 0.7879, isDegradationZone: true),
                NeutrinoBenchmarkSignal(benchmark: "IFEval (strict)", baselineScore: 0.9298, reportedScore: 0.8965, isDegradationZone: true),
                NeutrinoBenchmarkSignal(benchmark: "MATH-500", baselineScore: 0.9840, reportedScore: 0.9840, isDegradationZone: false),
                NeutrinoBenchmarkSignal(benchmark: "HumanEval+", baselineScore: 0.9268, reportedScore: 0.9329, isDegradationZone: false),
                NeutrinoBenchmarkSignal(benchmark: "BFCL", baselineScore: 0.7613, reportedScore: 0.7806, isDegradationZone: false),
                NeutrinoBenchmarkSignal(benchmark: "MGSM", baselineScore: 0.8938, reportedScore: 0.8978, isDegradationZone: false),
            ],
            requiredProbeDomains: NeutrinoGateCProbeDomain.allCases
        )
    )
}

extension Inkling2NeutrinoProfile {
    func matches(_ config: Inkling2Configuration) -> Bool {
        guard config.hiddenSize == hiddenSize, config.layers == totalLayers, config.heads == attentionHeads,
              config.kvHeads == kvHeads, config.headDim == headDim, config.slidingWindow == slidingWindowSize,
              config.shortConvKernel == shortConvKernelSize, config.unpaddedVocabSize == unpaddedVocabSize,
              config.globalLayers == globalLayerIDs, let loop = config.loop
        else { return false }
        return loop.coreStart == loopCoreStart && loop.coreEnd == loopCoreEnd && loop.numPasses == loopPasses
    }

    public func estimateMemory(
        contextTokens: Int,
        weightTier: NeutrinoWeightTier = .appleSiliconFV51,
        kvMode: NeutrinoKVStorageMode = .fermionKV4Bit,
        draftAttached: Bool = false
    ) throws(NeutrinoValidationError) -> NeutrinoMemoryEstimate {
        guard contextTokens >= 0 else { throw .negativeContextTokens(contextTokens) }
        let tokens = Int64(contextTokens)
        let bf16PerVisit = Int64(2) * Int64(kvHeads) * Int64(headDim) * 2
        let (globalKV, localKV) = try kvBytes(tokens: tokens, bf16PerVisit: bf16PerVisit, kvMode: kvMode, contextTokens: contextTokens)
        let draftActive = draftAttached && draftPolicy.allowsDrafting(atContextTokens: contextTokens)
        let draftWeights = draftActive ? weights.draftHeadBytes : 0
        let draftKV = draftActive ? try draftKVBytes(tokens: tokens, bf16PerVisit: bf16PerVisit, contextTokens: contextTokens) : 0
        let modelWeights = weights.bytes(for: weightTier)
        let totalKV = try checkedAdd(
            try checkedAdd(globalKV, localKV, contextTokens: contextTokens),
            try checkedAdd(draftKV, shortConvFixedStateBytes, contextTokens: contextTokens),
            contextTokens: contextTokens
        )
        _ = try checkedAdd(try checkedAdd(modelWeights, draftWeights, contextTokens: contextTokens), totalKV, contextTokens: contextTokens)
        return NeutrinoMemoryEstimate(
            contextTokens: contextTokens, weightTier: weightTier, kvMode: kvMode, draftActive: draftActive,
            weightBytes: modelWeights, draftWeightBytes: draftWeights, globalKVBytes: globalKV,
            localKVBytes: localKV, draftKVBytes: draftKV, fixedConvStateBytes: shortConvFixedStateBytes
        )
    }

    private func kvBytes(
        tokens: Int64,
        bf16PerVisit: Int64,
        kvMode: NeutrinoKVStorageMode,
        contextTokens: Int
    ) throws(NeutrinoValidationError) -> (global: Int64, local: Int64) {
        let windowHeld = min(tokens, Int64(slidingWindowSize))
        switch kvMode {
        case .fermionKV4Bit:
            let perToken = try checkedMul(Int64(globalVisits), fermionKVBytesPerVisitToken(), contextTokens: contextTokens)
            let localPerToken = try checkedMul(Int64(localVisits), bf16PerVisit, contextTokens: contextTokens)
            return (try checkedMul(tokens, perToken, contextTokens: contextTokens), try checkedMul(windowHeld, localPerToken, contextTokens: contextTokens))
        case .hybridBF16:
            let perToken = try checkedMul(Int64(globalVisits), bf16PerVisit, contextTokens: contextTokens)
            let localPerToken = try checkedMul(Int64(localVisits), bf16PerVisit, contextTokens: contextTokens)
            return (try checkedMul(tokens, perToken, contextTokens: contextTokens), try checkedMul(windowHeld, localPerToken, contextTokens: contextTokens))
        case .unwindowedBF16:
            let perToken = try checkedMul(Int64(totalVisits), bf16PerVisit, contextTokens: contextTokens)
            return (try checkedMul(tokens, perToken, contextTokens: contextTokens), 0)
        }
    }

    private func fermionKVBytesPerVisitToken() -> Int64 {
        let elements = Int64(2) * Int64(kvHeads) * Int64(headDim)
        let packedBytes = (elements * Int64(kvBudget.kvBits) + 7) / 8
        let groupSize = Int64(max(1, kvBudget.quantizedGroupSize))
        return packedBytes + ((elements + groupSize - 1) / groupSize) * 4
    }

    private func draftKVBytes(tokens: Int64, bf16PerVisit: Int64, contextTokens: Int) throws(NeutrinoValidationError) -> Int64 {
        var total: Int64 = 0
        for window in draftPolicy.layerWindows {
            let held = min(tokens, Int64(max(0, window)))
            total = try checkedAdd(total, try checkedMul(held, bf16PerVisit, contextTokens: contextTokens), contextTokens: contextTokens)
        }
        return total
    }

    private func checkedMul(_ lhs: Int64, _ rhs: Int64, contextTokens: Int) throws(NeutrinoValidationError) -> Int64 {
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else { throw .contextTokensOverflow(contextTokens) }
        return product
    }

    private func checkedAdd(_ lhs: Int64, _ rhs: Int64, contextTokens: Int) throws(NeutrinoValidationError) -> Int64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else { throw .contextTokensOverflow(contextTokens) }
        return sum
    }
}

extension Inkling2NeutrinoProfile {
    public static func inspectContainerHeader(at fileURL: URL, under directory: URL) throws(NeutrinoInspectionError) -> NeutrinoContainerSignature {
        let filename = fileURL.lastPathComponent
        guard HubPathContainment.isContainedOrHubBlob(fileURL, under: directory),
              let resolved = HubPathContainment.canonicalPath(fileURL.path)
        else { throw .pathEscapesRoot(filename) }
        let descriptor: PosixFileDescriptor
        do { descriptor = try PosixIO.openRegularReadOnly(path: resolved) } catch { throw .notRegularFile(filename) }
        let info: Darwin.stat
        do { info = try descriptor.stat() } catch { throw .notRegularFile(filename) }
        let fileSize = Int64(info.st_size)
        guard fileSize >= Int64(NeutrinoContainerMagic.headerPrefixByteCount) else { throw .truncatedHeader(filename) }
        let headerBytes = try readHeaderPrefix(from: descriptor, filename: filename)
        descriptor.close()
        return try parseHeaderPrefix(headerBytes, filename: filename, fileSize: fileSize)
    }

    public static func inspectCheckpointDirectory(at directory: URL) throws(NeutrinoInspectionError) -> NeutrinoCheckpointInspection {
        guard PosixIO.isDirectory(path: directory.path),
              let canonicalDir = HubPathContainment.canonicalPath(directory.path)
        else { throw .directoryUnavailable(directory.path) }
        let names: [String]
        do { names = try FileManager.default.contentsOfDirectory(atPath: canonicalDir).sorted() } catch { throw .directoryUnavailable(directory.path) }
        let rootURL = URL(fileURLWithPath: canonicalDir, isDirectory: true)
        var weights: NeutrinoContainerSignature?
        var draftHead: NeutrinoContainerSignature?
        var rejected: [String] = []
        for name in names where HubPathContainment.isSafePathComponent(name) && name.hasSuffix(".weights") {
            do throws(NeutrinoInspectionError) {
                let signature = try inspectContainerHeader(at: rootURL.appendingPathComponent(name), under: rootURL)
                assign(signature, weights: &weights, draftHead: &draftHead)
            } catch {
                rejected.append(name)
            }
        }
        return NeutrinoCheckpointInspection(directoryPath: canonicalDir, weights: weights, draftHead: draftHead, rejectedEntries: rejected)
    }

    private static func assign(
        _ signature: NeutrinoContainerSignature,
        weights: inout NeutrinoContainerSignature?,
        draftHead: inout NeutrinoContainerSignature?
    ) {
        switch signature.magic {
        case .weightsV51Mac:
            if weights == nil || signature.filename == neutrino2.weights.canonicalAppleSiliconFilename { weights = signature }
        case .draftEagle3V2:
            if draftHead == nil || signature.filename == neutrino2.weights.canonicalDraftFilename { draftHead = signature }
        }
    }

    private static func readHeaderPrefix(from descriptor: borrowing PosixFileDescriptor, filename: String) throws(NeutrinoInspectionError) -> [UInt8] {
        let fd = descriptor.rawValue
        var bytes = [UInt8](repeating: 0, count: NeutrinoContainerMagic.headerPrefixByteCount)
        var offset = 0
        while offset < bytes.count {
            let count = bytes.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(fd, base + offset, raw.count - offset, off_t(offset))
            }
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { throw .truncatedHeader(filename) }
            offset += count
        }
        return bytes
    }

    private static func parseHeaderPrefix(_ bytes: [UInt8], filename: String, fileSize: Int64) throws(NeutrinoInspectionError) -> NeutrinoContainerSignature {
        let magicText = String(decoding: bytes[0 ..< 8], as: UTF8.self)
        guard let magic = NeutrinoContainerMagic(rawValue: magicText) else { throw .unknownMagic(filename) }
        let headerLength = decodeLittleEndianUInt64(bytes, offset: 8)
        let (totalHeader, overflow) = headerLength.addingReportingOverflow(UInt64(NeutrinoContainerMagic.headerPrefixByteCount))
        guard headerLength > 0, headerLength <= NeutrinoContainerMagic.maxHeaderBytes, !overflow, totalHeader <= UInt64(fileSize) else {
            throw .invalidHeaderLength(filename, headerLength)
        }
        return NeutrinoContainerSignature(filename: filename, magic: magic, headerLengthBytes: headerLength, fileSizeBytes: fileSize)
    }

    private static func decodeLittleEndianUInt64(_ bytes: [UInt8], offset: Int) -> UInt64 {
        var value: UInt64 = 0
        for index in 0 ..< 8 { value |= UInt64(bytes[offset + index]) << UInt64(index * 8) }
        return value
    }
}
