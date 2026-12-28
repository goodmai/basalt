import Foundation

public struct GlimmerRooflineModel: Sendable, Codable, Equatable {
    public static let bytesPerGiB: Int64 = 1_073_741_824
    public static let bytesPerGB: Double = 1_000_000_000.0
    public static let defaultRuntimeOverheadBytes: Int64 = 1_200_000_000
    public static let defaultM4Pro24GB = GlimmerRooflineModel()

    public let architecture: Architecture
    public let hardware: Hardware
    public let runtimeOverheadBytes: Int64

    enum CodingKeys: String, CodingKey {
        case architecture, hardware
        case runtimeOverheadBytes = "runtime_overhead_bytes"
    }

    public init(
        architecture: Architecture = .museGlimmer15_30B,
        hardware: Hardware = .m4Pro24GB,
        runtimeOverheadBytes: Int64 = GlimmerRooflineModel.defaultRuntimeOverheadBytes
    ) {
        self.architecture = architecture
        self.hardware = hardware
        self.runtimeOverheadBytes = max(0, runtimeOverheadBytes)
    }

    public func weightFootprint(for quantization: Quantization) -> WeightFootprint {
        let computedResident = computedWeightBytes(for: quantization, vocabCopies: architecture.tiedEmbeddings ? 1.0 : 2.0)
        let computedActive = computedWeightBytes(for: quantization, vocabCopies: 1.0)
        let resident = positiveOverride(quantization.measuredResidentWeightBytes) ?? computedResident
        let active: Int64
        if let measuredActive = positiveOverride(quantization.measuredActiveWeightBytes) {
            active = measuredActive
        } else if let measuredResident = positiveOverride(quantization.measuredResidentWeightBytes) {
            let scaled = quantization.layerBitsPerWeight > 0 && computedResident > 0
            active = scaled
                ? Self.safeInt64(Double(measuredResident) * (Double(computedActive) / Double(computedResident)))
                : measuredResident
        } else {
            active = computedActive
        }
        return WeightFootprint(residentBytes: resident, activeDecodeBytes: active)
    }

    public func kvBytes(contextLength: Int, kvBytesPerElement: Double = 2.0) -> Int64 {
        guard contextLength > 0, kvBytesPerElement.isFinite, kvBytesPerElement > 0 else { return 0 }
        let slidingLayers = min(architecture.numLayers, architecture.attention.slidingAttentionLayers)
        let fullTokens = Double(architecture.fullAttentionLayers) * Double(contextLength)
        let slidingTokens = Double(slidingLayers) * Double(min(contextLength, architecture.attention.slidingWindow))
        let perTokenElements = 2.0 * Double(architecture.attention.kvHeads) * Double(architecture.attention.headDim)
        return Self.safeInt64((fullTokens + slidingTokens) * perTokenElements * kvBytesPerElement)
    }

    public func estimate(
        quantization: Quantization,
        contextLength: Int = 4_096,
        draftWeightBytes: Int64 = 0,
        kvBytesPerElement: Double = 2.0
    ) -> RooflineEstimate {
        let clampedContext = max(0, contextLength)
        let clampedDraft = max(0, draftWeightBytes)
        let weights = weightFootprint(for: quantization)
        let kv = kvBytes(contextLength: clampedContext, kvBytesPerElement: kvBytesPerElement)
        let totalResident = Self.saturatingSum([weights.residentBytes, kv, clampedDraft, runtimeOverheadBytes])
        let memory = MemoryHeadroom(
            draftWeightBytes: clampedDraft,
            runtimeOverheadBytes: runtimeOverheadBytes,
            totalResidentBytes: totalResident,
            recommendedWorkingSetBytes: hardware.recommendedWorkingSetBytes,
            pressureWarningBytes: hardware.pressureWarningBytes,
            fitsWithoutPressureWarning: totalResident <= hardware.pressureWarningBytes
        )
        let throughput = decodeThroughput(activeWeightBytes: weights.activeDecodeBytes, kvBytes: kv)
        return RooflineEstimate(
            quantization: quantization, contextLength: clampedContext,
            weights: weights, kvBytes: kv, memory: memory, throughput: throughput
        )
    }

    private func computedWeightBytes(for quantization: Quantization, vocabCopies: Double) -> Int64 {
        let layerBytes = Self.safeInt64(
            Double(architecture.layerLinearParameterCount) * (max(0, quantization.layerBitsPerWeight) / 8.0)
        )
        let vocabBytes = Self.safeInt64(
            vocabCopies * Double(architecture.embeddingParameterCount) * (max(0, quantization.vocabBitsPerWeight) / 8.0)
        )
        let preScale = quantization.hasPreScales ? architecture.preScaleBytes : 0
        return Self.saturatingSum([layerBytes, vocabBytes, architecture.normBytes, preScale])
    }

    private func decodeThroughput(activeWeightBytes: Int64, kvBytes: Int64) -> DecodeThroughput {
        let activeBytes = Self.saturatingSum([activeWeightBytes, kvBytes])
        let bwBytesPerSec = hardware.peakBandwidthGBps * Self.bytesPerGB
        let hasBW = bwBytesPerSec > 0 && activeBytes > 0
        let bwMs = hasBW ? (Double(activeBytes) / bwBytesPerSec) * 1_000.0 : 0
        let bwTPS = hasBW ? bwBytesPerSec / Double(activeBytes) : 0
        let flopsPerToken = 2.0 * Double(architecture.activeLinearParameterCount)
        let fp16FLOPsPerSec = hardware.peakFP16TFLOPS * 1_000_000_000_000.0
        let computeMs = fp16FLOPsPerSec > 0 ? (flopsPerToken / fp16FLOPsPerSec) * 1_000.0 : 0
        let computeTPS = computeMs > 0 ? 1_000.0 / computeMs : 0
        return DecodeThroughput(
            activeBytesPerToken: activeBytes, bandwidthLimitedMs: bwMs,
            bandwidthLimitedTPS: bwTPS, computeLimitedMs: computeMs,
            rooflineTPS: computeTPS > 0 ? min(bwTPS, computeTPS) : bwTPS
        )
    }

    private func positiveOverride(_ value: Int64?) -> Int64? {
        guard let value, value > 0 else { return nil }
        return value
    }

    fileprivate static func safeInt64(_ value: Double) -> Int64 {
        guard value > 0 else { return 0 }
        return value >= Double(Int64.max) ? Int64.max : Int64(value.rounded())
    }

    fileprivate static func saturatingSum(_ values: [Int64]) -> Int64 {
        var total: Int64 = 0
        for value in values where value > 0 {
            let (next, overflow) = total.addingReportingOverflow(value)
            total = overflow ? Int64.max : next
        }
        return total
    }
}

extension GlimmerRooflineModel {
    public struct AttentionShape: Sendable, Codable, Equatable {
        public let attentionHeads, kvHeads, headDim, slidingAttentionLayers, slidingWindow: Int

        enum CodingKeys: String, CodingKey {
            case attentionHeads = "attention_heads", kvHeads = "kv_heads", headDim = "head_dim"
            case slidingAttentionLayers = "sliding_attention_layers", slidingWindow = "sliding_window"
        }

        public init(
            attentionHeads: Int, kvHeads: Int, headDim: Int,
            slidingAttentionLayers: Int, slidingWindow: Int
        ) {
            self.attentionHeads = max(0, attentionHeads)
            self.kvHeads = max(0, kvHeads)
            self.headDim = max(0, headDim)
            self.slidingAttentionLayers = max(0, slidingAttentionLayers)
            self.slidingWindow = max(0, slidingWindow)
        }
    }

    public struct Architecture: Sendable, Codable, Equatable {
        public static let museGlimmer15_30B = Architecture(
            numLayers: 52, hiddenSize: 6_656, intermediateSize: 19_968,
            vocabSize: 202_048, tiedEmbeddings: false,
            attention: AttentionShape(
                attentionHeads: 32, kvHeads: 2, headDim: 128,
                slidingAttentionLayers: 39, slidingWindow: 2_048
            )
        )

        public let numLayers, hiddenSize, intermediateSize, vocabSize: Int
        public let tiedEmbeddings: Bool
        public let attention: AttentionShape

        enum CodingKeys: String, CodingKey {
            case numLayers = "num_layers", hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
            case vocabSize = "vocab_size", tiedEmbeddings = "tied_embeddings", attention
        }

        public init(
            numLayers: Int, hiddenSize: Int, intermediateSize: Int,
            vocabSize: Int, tiedEmbeddings: Bool, attention: AttentionShape
        ) {
            self.numLayers = max(0, numLayers)
            self.hiddenSize = max(0, hiddenSize)
            self.intermediateSize = max(0, intermediateSize)
            self.vocabSize = max(0, vocabSize)
            self.tiedEmbeddings = tiedEmbeddings
            self.attention = attention
        }

        public var fullAttentionLayers: Int { max(0, numLayers - attention.slidingAttentionLayers) }

        public var layerLinearParameterCount: Int64 {
            let qDim = Double(attention.attentionHeads) * Double(attention.headDim)
            let kvDim = Double(attention.kvHeads) * Double(attention.headDim)
            let hidden = Double(hiddenSize)
            let perLayer = hidden * (3.0 * qDim + 2.0 * kvDim) + 3.0 * hidden * Double(intermediateSize)
            return GlimmerRooflineModel.safeInt64(Double(numLayers) * perLayer)
        }

        public var embeddingParameterCount: Int64 {
            GlimmerRooflineModel.safeInt64(Double(vocabSize) * Double(hiddenSize))
        }

        public var activeLinearParameterCount: Int64 {
            GlimmerRooflineModel.saturatingSum([layerLinearParameterCount, embeddingParameterCount])
        }

        public var normBytes: Int64 {
            GlimmerRooflineModel.safeInt64((4.0 * Double(numLayers) + 1.0) * Double(hiddenSize) * 4.0)
        }

        public var preScaleBytes: Int64 {
            let qDim = Double(attention.attentionHeads) * Double(attention.headDim)
            let perLayer = 6.0 * Double(hiddenSize) + qDim + Double(intermediateSize)
            return GlimmerRooflineModel.safeInt64(Double(numLayers) * perLayer * 2.0)
        }
    }
}

extension GlimmerRooflineModel {
    public struct Hardware: Sendable, Codable, Equatable {
        public static let m4Pro24GB = Hardware(
            name: "Apple M4 Pro (24 GB)", totalRAMBytes: 24 * GlimmerRooflineModel.bytesPerGiB,
            recommendedWorkingSetBytes: 18_180_000_000, pressureWarningRatio: 0.85,
            peakBandwidthGBps: 273.0, peakFP16TFLOPS: 18.4
        )
        public static let m4Max64GB = Hardware(
            name: "Apple M4 Max (64 GB)", totalRAMBytes: 64 * GlimmerRooflineModel.bytesPerGiB,
            peakBandwidthGBps: 546.0, peakFP16TFLOPS: 36.8
        )
        public static let m3Max48GB = Hardware(
            name: "Apple M3 Max (48 GB)", totalRAMBytes: 48 * GlimmerRooflineModel.bytesPerGiB,
            peakBandwidthGBps: 400.0, peakFP16TFLOPS: 32.8
        )

        public let name: String
        public let totalRAMBytes, recommendedWorkingSetBytes: Int64
        public let pressureWarningRatio, peakBandwidthGBps, peakFP16TFLOPS: Double

        enum CodingKeys: String, CodingKey {
            case name, totalRAMBytes = "total_ram_bytes"
            case recommendedWorkingSetBytes = "recommended_working_set_bytes"
            case pressureWarningRatio = "pressure_warning_ratio"
            case peakBandwidthGBps = "peak_bandwidth_gbps", peakFP16TFLOPS = "peak_fp16_tflops"
        }

        public init(
            name: String, totalRAMBytes: Int64, recommendedWorkingSetBytes: Int64? = nil,
            pressureWarningRatio: Double = 0.85, peakBandwidthGBps: Double, peakFP16TFLOPS: Double
        ) {
            let clampedRAM = max(0, totalRAMBytes)
            let defaultWS = (clampedRAM / 4) * 3
            self.name = name
            self.totalRAMBytes = clampedRAM
            self.recommendedWorkingSetBytes = recommendedWorkingSetBytes.map { min(clampedRAM, max(0, $0)) } ?? defaultWS
            self.pressureWarningRatio = pressureWarningRatio.isFinite ? min(1.0, max(0.0, pressureWarningRatio)) : 0.85
            self.peakBandwidthGBps = (peakBandwidthGBps.isFinite && peakBandwidthGBps > 0) ? peakBandwidthGBps : 0
            self.peakFP16TFLOPS = (peakFP16TFLOPS.isFinite && peakFP16TFLOPS > 0) ? peakFP16TFLOPS : 0
        }

        public var pressureWarningBytes: Int64 {
            GlimmerRooflineModel.safeInt64(Double(recommendedWorkingSetBytes) * pressureWarningRatio)
        }

        public static func fromChip(
            _ chipName: String, totalRAMGB: Int, gpuCores: Int? = nil,
            peakFP16TFLOPS: Double = 18.4, pressureWarningRatio: Double = 0.85
        ) -> Hardware? {
            guard totalRAMGB > 0, let chip = AppleSiliconChip(chipName),
                  let bandwidth = chip.memoryBandwidthGBs(gpuCores: gpuCores) else { return nil }
            let totalBytes = GlimmerRooflineModel.safeInt64(Double(totalRAMGB) * Double(GlimmerRooflineModel.bytesPerGiB))
            return Hardware(
                name: "\(chipName) (\(totalRAMGB) GB)", totalRAMBytes: totalBytes,
                pressureWarningRatio: pressureWarningRatio, peakBandwidthGBps: bandwidth,
                peakFP16TFLOPS: peakFP16TFLOPS
            )
        }
    }
}

extension GlimmerRooflineModel {
    public struct Quantization: Sendable, Codable, Equatable {
        public static let q4K = Quantization(name: "Q4_K", layerBitsPerWeight: 4.5, vocabBitsPerWeight: 4.5)
        public static let pvMacaq4Bit = Quantization(
            name: "PV-MACaQ 4-bit", layerBitsPerWeight: 4.25, vocabBitsPerWeight: 4.5, hasPreScales: true
        )
        public static let pvMacaq4BitAffine = Quantization(
            name: "PV-MACaQ 4-bit affine", layerBitsPerWeight: 4.5, vocabBitsPerWeight: 4.5, hasPreScales: true
        )
        public static let pvMacaq3Bit = Quantization(
            name: "PV-MACaQ 3-bit", layerBitsPerWeight: 3.5, vocabBitsPerWeight: 3.5, hasPreScales: true
        )

        public let name: String
        public let layerBitsPerWeight, vocabBitsPerWeight: Double
        public let hasPreScales: Bool
        public let measuredResidentWeightBytes, measuredActiveWeightBytes: Int64?

        enum CodingKeys: String, CodingKey {
            case name, layerBitsPerWeight = "layer_bits_per_weight", vocabBitsPerWeight = "vocab_bits_per_weight"
            case hasPreScales = "has_pre_scales", measuredResidentWeightBytes = "measured_resident_weight_bytes"
            case measuredActiveWeightBytes = "measured_active_weight_bytes"
        }

        public init(
            name: String, layerBitsPerWeight: Double, vocabBitsPerWeight: Double,
            hasPreScales: Bool = false, measuredResidentWeightBytes: Int64? = nil, measuredActiveWeightBytes: Int64? = nil
        ) {
            self.name = name
            self.layerBitsPerWeight = (layerBitsPerWeight.isFinite && layerBitsPerWeight > 0) ? layerBitsPerWeight : 0
            self.vocabBitsPerWeight = (vocabBitsPerWeight.isFinite && vocabBitsPerWeight > 0) ? vocabBitsPerWeight : 0
            self.hasPreScales = hasPreScales
            self.measuredResidentWeightBytes = measuredResidentWeightBytes
            self.measuredActiveWeightBytes = measuredActiveWeightBytes
        }

        public static func measured(name: String, residentBytes: Int64, activeBytes: Int64? = nil) -> Quantization {
            Quantization(
                name: name, layerBitsPerWeight: 0, vocabBitsPerWeight: 0, hasPreScales: false,
                measuredResidentWeightBytes: max(0, residentBytes), measuredActiveWeightBytes: activeBytes.map { max(0, $0) }
            )
        }
    }

    public struct WeightFootprint: Sendable, Codable, Equatable {
        public let residentBytes, activeDecodeBytes: Int64

        enum CodingKeys: String, CodingKey {
            case residentBytes = "resident_bytes", activeDecodeBytes = "active_decode_bytes"
        }

        public init(residentBytes: Int64, activeDecodeBytes: Int64) {
            self.residentBytes = max(0, residentBytes)
            self.activeDecodeBytes = max(0, activeDecodeBytes)
        }

        public var residentGB: Double { Double(residentBytes) / GlimmerRooflineModel.bytesPerGB }
        public var activeDecodeGB: Double { Double(activeDecodeBytes) / GlimmerRooflineModel.bytesPerGB }
    }
}

extension GlimmerRooflineModel {
    public struct MemoryHeadroom: Sendable, Codable, Equatable {
        public let draftWeightBytes, runtimeOverheadBytes, totalResidentBytes: Int64
        public let recommendedWorkingSetBytes, pressureWarningBytes: Int64
        public let fitsWithoutPressureWarning: Bool

        enum CodingKeys: String, CodingKey {
            case draftWeightBytes = "draft_weight_bytes", runtimeOverheadBytes = "runtime_overhead_bytes"
            case totalResidentBytes = "total_resident_bytes", recommendedWorkingSetBytes = "recommended_working_set_bytes"
            case pressureWarningBytes = "pressure_warning_bytes", fitsWithoutPressureWarning = "fits_without_pressure_warning"
        }

        public init(
            draftWeightBytes: Int64, runtimeOverheadBytes: Int64, totalResidentBytes: Int64,
            recommendedWorkingSetBytes: Int64, pressureWarningBytes: Int64, fitsWithoutPressureWarning: Bool
        ) {
            self.draftWeightBytes = draftWeightBytes
            self.runtimeOverheadBytes = runtimeOverheadBytes
            self.totalResidentBytes = totalResidentBytes
            self.recommendedWorkingSetBytes = recommendedWorkingSetBytes
            self.pressureWarningBytes = pressureWarningBytes
            self.fitsWithoutPressureWarning = fitsWithoutPressureWarning
        }

        public var fitsWithinWorkingSet: Bool { totalResidentBytes <= recommendedWorkingSetBytes }
        public var headroomToWorkingSetBytes: Int64 { Int64(clamping: Int128(recommendedWorkingSetBytes) - Int128(totalResidentBytes)) }
        public var headroomToPressureWarningBytes: Int64 { Int64(clamping: Int128(pressureWarningBytes) - Int128(totalResidentBytes)) }
    }

    public struct DecodeThroughput: Sendable, Codable, Equatable {
        public let activeBytesPerToken: Int64
        public let bandwidthLimitedMs, bandwidthLimitedTPS, computeLimitedMs, rooflineTPS: Double

        enum CodingKeys: String, CodingKey {
            case activeBytesPerToken = "active_bytes_per_token", bandwidthLimitedMs = "bandwidth_limited_ms"
            case bandwidthLimitedTPS = "bandwidth_limited_tps", computeLimitedMs = "compute_limited_ms"
            case rooflineTPS = "roofline_tps"
        }

        public init(
            activeBytesPerToken: Int64, bandwidthLimitedMs: Double, bandwidthLimitedTPS: Double,
            computeLimitedMs: Double, rooflineTPS: Double
        ) {
            self.activeBytesPerToken = activeBytesPerToken
            self.bandwidthLimitedMs = bandwidthLimitedMs
            self.bandwidthLimitedTPS = bandwidthLimitedTPS
            self.computeLimitedMs = computeLimitedMs
            self.rooflineTPS = rooflineTPS
        }
    }

    public struct RooflineEstimate: Sendable, Codable, Equatable {
        public let quantization: Quantization
        public let contextLength: Int
        public let weights: WeightFootprint
        public let kvBytes: Int64
        public let memory: MemoryHeadroom
        public let throughput: DecodeThroughput

        enum CodingKeys: String, CodingKey {
            case quantization, contextLength = "context_length", weights, kvBytes = "kv_bytes", memory, throughput
        }

        public init(
            quantization: Quantization, contextLength: Int, weights: WeightFootprint,
            kvBytes: Int64, memory: MemoryHeadroom, throughput: DecodeThroughput
        ) {
            self.quantization = quantization
            self.contextLength = contextLength
            self.weights = weights
            self.kvBytes = kvBytes
            self.memory = memory
            self.throughput = throughput
        }

        public var residentWeightBytes: Int64 { weights.residentBytes }
        public var activeWeightBytes: Int64 { weights.activeDecodeBytes }
        public var totalResidentBytes: Int64 { memory.totalResidentBytes }
        public var fitsWithinWorkingSet: Bool { memory.fitsWithinWorkingSet }
        public var fitsWithoutPressureWarning: Bool { memory.fitsWithoutPressureWarning }
        public var headroomToWorkingSetBytes: Int64 { memory.headroomToWorkingSetBytes }
        public var headroomToPressureWarningBytes: Int64 { memory.headroomToPressureWarningBytes }
        public var bandwidthLimitedDecodeMs: Double { throughput.bandwidthLimitedMs }
        public var bandwidthLimitedDecodeTPS: Double { throughput.bandwidthLimitedTPS }
        public var computeLimitedDecodeMs: Double { throughput.computeLimitedMs }
        public var rooflineDecodeTPS: Double { throughput.rooflineTPS }
    }
}

extension GlimmerRooflineModel {
    public struct LinearScalingFit: Sendable, Codable, Equatable {
        public let sampleCount: Int
        public let baselineM1Ms, interceptMs, marginalMsPerToken, rSquared: Double

        enum CodingKeys: String, CodingKey {
            case sampleCount = "sample_count", baselineM1Ms = "baseline_m1_ms"
            case interceptMs = "intercept_ms", marginalMsPerToken = "marginal_ms_per_token", rSquared = "r_squared"
        }

        public init(
            sampleCount: Int, baselineM1Ms: Double, interceptMs: Double,
            marginalMsPerToken: Double, rSquared: Double
        ) {
            self.sampleCount = sampleCount
            self.baselineM1Ms = baselineM1Ms
            self.interceptMs = interceptMs
            self.marginalMsPerToken = marginalMsPerToken
            self.rSquared = rSquared
        }
    }

    public struct WidthCostCalibration: Sendable, Codable, Equatable {
        public let fit: LinearScalingFit
        public let measuredWidthCost: Double
        public let proposedWidthCost: Double?
        public let unsafeUnderpricedWidthCost: Bool
        public let optimalWidth: Int
        public let optimalExpectedTPS: Double

        enum CodingKeys: String, CodingKey {
            case fit, measuredWidthCost = "measured_width_cost", proposedWidthCost = "proposed_width_cost"
            case unsafeUnderpricedWidthCost = "unsafe_underpriced_width_cost"
            case optimalWidth = "optimal_width", optimalExpectedTPS = "optimal_expected_tps"
        }

        public init(
            fit: LinearScalingFit, measuredWidthCost: Double, proposedWidthCost: Double?,
            unsafeUnderpricedWidthCost: Bool, optimalWidth: Int, optimalExpectedTPS: Double
        ) {
            self.fit = fit
            self.measuredWidthCost = measuredWidthCost
            self.proposedWidthCost = proposedWidthCost
            self.unsafeUnderpricedWidthCost = unsafeUnderpricedWidthCost
            self.optimalWidth = optimalWidth
            self.optimalExpectedTPS = optimalExpectedTPS
        }

        public var sampleCount: Int { fit.sampleCount }
        public var baselineM1Ms: Double { fit.baselineM1Ms }
        public var interceptMs: Double { fit.interceptMs }
        public var marginalMsPerToken: Double { fit.marginalMsPerToken }
        public var rSquared: Double { fit.rSquared }
        public var plainDecodeBaselineTPS: Double { fit.baselineM1Ms > 0 ? 1_000.0 / fit.baselineM1Ms : 0 }
        public var speculationBeatsPlainDecode: Bool { optimalWidth > 1 && optimalExpectedTPS > plainDecodeBaselineTPS }

        public func isUnsafeUnderpriced(proposedWidthCost: Double) -> Bool {
            guard proposedWidthCost.isFinite, measuredWidthCost > 0 else { return false }
            return proposedWidthCost < measuredWidthCost * 0.5
        }
    }
}

extension GlimmerRooflineModel {
    public static func expectedEmittedTokens(width: Int, acceptanceRate: Double) -> Double {
        guard width >= 1, acceptanceRate.isFinite, (0.0 ... 1.0).contains(acceptanceRate) else { return 0 }
        if width == 1 || acceptanceRate == 0 { return 1.0 }
        if acceptanceRate == 1.0 { return Double(width) }
        if width <= 128 {
            var total = 1.0
            var power = 1.0
            for _ in 1 ..< width {
                power *= acceptanceRate
                total += power
            }
            return total
        }
        return -Foundation.expm1(Double(width) * Foundation.log(acceptanceRate)) / (1.0 - acceptanceRate)
    }

    public static func expectedTokensPerSecond(
        width: Int,
        verifyMs: Double,
        draftMs: Double,
        acceptanceRate: Double
    ) -> Double? {
        guard width >= 1, verifyMs.isFinite, verifyMs > 0, draftMs.isFinite, draftMs >= 0,
              acceptanceRate.isFinite, (0.0 ... 1.0).contains(acceptanceRate) else { return nil }
        let roundMs = width == 1 ? verifyMs : verifyMs + draftMs
        guard roundMs.isFinite, roundMs > 0 else { return nil }
        let tps = (expectedEmittedTokens(width: width, acceptanceRate: acceptanceRate) * 1_000.0) / roundMs
        return tps.isFinite ? tps : nil
    }

    public static func calibrateWidthCost(
        timingsMsByWidth: [Int: Double],
        proposedWidthCost: Double? = nil,
        draftMs: Double = 0,
        acceptanceRate: Double = 0.60
    ) -> WidthCostCalibration? {
        guard timingsMsByWidth.count >= 2, draftMs.isFinite, draftMs >= 0,
              acceptanceRate.isFinite, (0.0 ... 1.0).contains(acceptanceRate) else { return nil }
        if let proposedWidthCost, !proposedWidthCost.isFinite { return nil }
        let sorted = timingsMsByWidth.sorted { $0.key < $1.key }
        guard sorted.allSatisfy({ $0.key >= 1 && $0.value.isFinite && $0.value > 0 }) else { return nil }
        guard let fit = fitLinearScaling(sorted, explicitM1Ms: timingsMsByWidth[1]),
              let best = selectOptimalWidth(sorted, draftMs: draftMs, acceptanceRate: acceptanceRate) else {
            return nil
        }
        let measuredCost = fit.baselineM1Ms > 0 ? fit.marginalMsPerToken / fit.baselineM1Ms : 0
        let unsafe = proposedWidthCost.map { measuredCost > 0 && $0 < measuredCost * 0.5 } ?? false
        return WidthCostCalibration(
            fit: fit, measuredWidthCost: measuredCost, proposedWidthCost: proposedWidthCost,
            unsafeUnderpricedWidthCost: unsafe, optimalWidth: best.width, optimalExpectedTPS: best.tps
        )
    }

    private static func fitLinearScaling(
        _ sorted: [(key: Int, value: Double)],
        explicitM1Ms: Double?
    ) -> LinearScalingFit? {
        let count = Double(sorted.count)
        let meanX = sorted.reduce(0.0) { $0 + Double($1.key) } / count
        let meanY = sorted.reduce(0.0) { $0 + $1.value } / count
        var sxx = 0.0, sxy = 0.0, syy = 0.0
        for sample in sorted {
            let dx = Double(sample.key) - meanX
            let dy = sample.value - meanY
            sxx += dx * dx
            sxy += dx * dy
            syy += dy * dy
        }
        guard sxx > 0 else { return nil }
        let rawSlope = sxy / sxx
        let intercept = meanY - rawSlope * meanX
        let ssRes = sorted.reduce(0.0) { acc, sample in
            let residual = sample.value - (intercept + rawSlope * Double(sample.key))
            return acc + residual * residual
        }
        let rSquared = syy > 0 ? min(1.0, max(0.0, 1.0 - ssRes / syy)) : 1.0
        let extrapolatedM1 = intercept + rawSlope
        let fallbackM1 = sorted[0].value / Double(sorted[0].key)
        let baselineM1 = explicitM1Ms ?? ((extrapolatedM1.isFinite && extrapolatedM1 > 0) ? extrapolatedM1 : fallbackM1)
        return LinearScalingFit(
            sampleCount: sorted.count, baselineM1Ms: baselineM1, interceptMs: intercept,
            marginalMsPerToken: max(0.0, rawSlope), rSquared: rSquared
        )
    }

    private static func selectOptimalWidth(
        _ sorted: [(key: Int, value: Double)],
        draftMs: Double,
        acceptanceRate: Double
    ) -> (width: Int, tps: Double)? {
        var bestWidth: Int?
        var bestTPS = -Double.infinity
        for sample in sorted {
            guard let tps = expectedTokensPerSecond(
                width: sample.key, verifyMs: sample.value, draftMs: draftMs, acceptanceRate: acceptanceRate
            ) else { return nil }
            if tps > bestTPS {
                bestTPS = tps
                bestWidth = sample.key
            }
        }
        guard let width = bestWidth, bestTPS.isFinite else { return nil }
        return (width, bestTPS)
    }
}
