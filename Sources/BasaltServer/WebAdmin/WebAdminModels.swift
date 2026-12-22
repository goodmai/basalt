import Darwin
import Foundation
import BasaltCore

public struct WebAdminGPUDescriptor: Sendable, Equatable {
    public let chipModel: String
    public let gpuName: String
    public let gpuArchitecture: String?
    public let neuralAccelerators: Bool

    public init(
        chipModel: String,
        gpuName: String,
        gpuArchitecture: String? = nil,
        neuralAccelerators: Bool = false
    ) {
        self.chipModel = chipModel
        self.gpuName = gpuName
        self.gpuArchitecture = gpuArchitecture
        self.neuralAccelerators = neuralAccelerators
    }
}

public struct WebAdminHardwareSnapshot: Sendable, Equatable {
    public let physicalMemoryBytes: Int64
    public let recommendedWorkingSetBytes: Int64
    public let availableMemoryBytes: Int64
    public let wiredLimitMB: Int
    public let gpu: WebAdminGPUDescriptor

    var benchmarkDevice: String? {
        guard physicalMemoryBytes > 0, [gpu.chipModel, gpu.gpuName].allSatisfy({
            let name = $0.trimmingCharacters(in: .whitespacesAndNewlines)
            return !name.isEmpty && name.lowercased() != "unknown"
        }) else { return nil }
        return "\(gpu.chipModel)/\(gpu.gpuName)/\(physicalMemoryBytes)"
    }

    public init(
        physicalMemoryBytes: Int64,
        recommendedWorkingSetBytes: Int64,
        availableMemoryBytes: Int64,
        wiredLimitMB: Int,
        gpu: WebAdminGPUDescriptor
    ) {
        self.physicalMemoryBytes = max(0, physicalMemoryBytes)
        self.recommendedWorkingSetBytes = max(0, recommendedWorkingSetBytes)
        self.availableMemoryBytes = max(0, availableMemoryBytes)
        self.wiredLimitMB = max(0, wiredLimitMB)
        self.gpu = gpu
    }
}

public enum WebAdminHardwareProbe {
    public static func live() -> WebAdminHardwareSnapshot {
        let profile = HardwareProfile.current()
        let wiredLimitMB = readIOGPUWiredLimitMB()
        let hasNAX = profile.gpuArchitecture?.lowercased().contains("apple10") ?? false
        return WebAdminHardwareSnapshot(
            physicalMemoryBytes: profile.physicalMemoryBytes,
            recommendedWorkingSetBytes: profile.recommendedWorkingSetBytes,
            availableMemoryBytes: profile.availableMemoryBytes,
            wiredLimitMB: wiredLimitMB,
            gpu: WebAdminGPUDescriptor(
                chipModel: profile.chipModel,
                gpuName: profile.gpuName,
                gpuArchitecture: profile.gpuArchitecture,
                neuralAccelerators: hasNAX
            )
        )
    }

    public static func readIOGPUWiredLimitMB() -> Int {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        let rc = sysctlbyname("iogpu.wired_limit_mb", &value, &size, nil, 0)
        guard rc == 0, value > 0 else { return 0 }
        return Int(value)
    }
}

public struct WebAdminUMATelemetry: Codable, Sendable, Equatable {
    public let physicalBytes: Int64
    public let recommendedWorkingSetBytes: Int64
    public let availableBytes: Int64
    public let usedGiB: Double
    public let ceilingGiB: Double
    public let physicalGiB: Double
    public let wiredLimitMB: Int
    public let wiredLimitCapped: Bool
    public let recommendedWiredLimitMB: Int
    public let wiredLimitFixCommand: String

    public init(hardware: WebAdminHardwareSnapshot, gpuActiveBytes: Int64, modelRAMMB: Int) {
        let gib = 1024.0 * 1024.0 * 1024.0
        let mib: Int64 = 1024 * 1024
        self.physicalBytes = hardware.physicalMemoryBytes
        self.recommendedWorkingSetBytes = hardware.recommendedWorkingSetBytes
        self.availableBytes = hardware.availableMemoryBytes
        let effectiveCeiling: Int64 = hardware.wiredLimitMB > 0
            ? Int64(hardware.wiredLimitMB) * mib
            : (hardware.recommendedWorkingSetBytes > 0 ? hardware.recommendedWorkingSetBytes : hardware.physicalMemoryBytes)
        let activeBytes = max(gpuActiveBytes, Int64(max(0, modelRAMMB)) * mib)
        self.usedGiB = ((Double(activeBytes) / gib) * 100.0).rounded() / 100.0
        self.ceilingGiB = ((Double(effectiveCeiling) / gib) * 100.0).rounded() / 100.0
        self.physicalGiB = ((Double(hardware.physicalMemoryBytes) / gib) * 100.0).rounded() / 100.0
        self.wiredLimitMB = hardware.wiredLimitMB
        let targetMB = max(4096, Int((Double(hardware.physicalMemoryBytes) * 0.85) / Double(mib)))
        self.recommendedWiredLimitMB = (targetMB / 1024) * 1024
        self.wiredLimitCapped = hardware.physicalMemoryBytes > 0
            && effectiveCeiling > 0
            && Double(effectiveCeiling) < Double(hardware.physicalMemoryBytes) * 0.80
        self.wiredLimitFixCommand = "sudo sysctl iogpu.wired_limit_mb=\(self.recommendedWiredLimitMB)"
    }

    enum CodingKeys: String, CodingKey {
        case physicalBytes = "physical_bytes"
        case recommendedWorkingSetBytes = "recommended_working_set_bytes"
        case availableBytes = "available_bytes"
        case usedGiB = "used_gib"
        case ceilingGiB = "ceiling_gib"
        case physicalGiB = "physical_gib"
        case wiredLimitMB = "wired_limit_mb"
        case wiredLimitCapped = "wired_limit_capped"
        case recommendedWiredLimitMB = "recommended_wired_limit_mb"
        case wiredLimitFixCommand = "wired_limit_fix_command"
    }
}

public struct WebAdminNativeKernelStatus: Codable, Sendable, Equatable {
    public let statusBadge: String
    public let fusedSDPAActive: Bool
    public let metalGPUName: String
    public let gpuArchitecture: String
    public let neuralAccelerators: Bool

    public init(hardware: WebAdminHardwareSnapshot, preferFusedKernels: Bool) {
        self.fusedSDPAActive = preferFusedKernels
        self.metalGPUName = hardware.gpu.gpuName
        self.gpuArchitecture = hardware.gpu.gpuArchitecture ?? "apple-metal"
        self.neuralAccelerators = hardware.gpu.neuralAccelerators
        if preferFusedKernels {
            self.statusBadge = hardware.gpu.neuralAccelerators ? "native-metal-nax" : "native-metal-fused"
        } else {
            self.statusBadge = "stock-mlx-graph"
        }
    }

    enum CodingKeys: String, CodingKey {
        case statusBadge = "status_badge"
        case fusedSDPAActive = "fused_sdpa_active"
        case metalGPUName = "metal_gpu_name"
        case gpuArchitecture = "gpu_architecture"
        case neuralAccelerators = "neural_accelerators"
    }
}

public struct WebAdminPrefillProgress: Codable, Sendable, Equatable {
    public let id: String
    public let model: String
    public let phase: String
    public let promptTokens: Int
    public let processedTokens: Int
    public let percent: Double
    public let tokensPerSecond: Double
    public let etaSeconds: Double

    public init(
        id: String,
        model: String,
        phase: String,
        promptTokens: Int,
        processedTokens: Int,
        tokensPerSecond: Double
    ) {
        self.id = id
        self.model = model
        self.phase = phase
        self.promptTokens = max(1, promptTokens)
        self.processedTokens = max(0, min(promptTokens, processedTokens))
        self.percent = ((Double(self.processedTokens) / Double(self.promptTokens)) * 1000.0).rounded() / 10.0
        self.tokensPerSecond = tokensPerSecond.isFinite ? max(0, tokensPerSecond) : 0
        let remaining = max(0, self.promptTokens - self.processedTokens)
        self.etaSeconds = self.tokensPerSecond > 0 ? ((Double(remaining) / self.tokensPerSecond) * 10.0).rounded() / 10.0 : 0
    }

    enum CodingKeys: String, CodingKey {
        case id, model, phase
        case promptTokens = "prompt_tokens"
        case processedTokens = "processed_tokens"
        case percent
        case tokensPerSecond = "tokens_per_second"
        case etaSeconds = "eta_seconds"
    }
}

public struct WebAdminCacheTierStatus: Codable, Sendable, Equatable {
    public let hotRAMLimitMB: Int
    public let hotRAMUsedMB: Double
    public let coldSSDLimitMB: Int
    public let coldSSDUsedMB: Double
    public let cachedTokens: Int
    public let cacheEfficiencyPercent: Double
    public let lastClearedTier: String?

    enum CodingKeys: String, CodingKey {
        case hotRAMLimitMB = "hot_ram_limit_mb"
        case hotRAMUsedMB = "hot_ram_used_mb"
        case coldSSDLimitMB = "cold_ssd_limit_mb"
        case coldSSDUsedMB = "cold_ssd_used_mb"
        case cachedTokens = "cached_tokens"
        case cacheEfficiencyPercent = "cache_efficiency_pct"
        case lastClearedTier = "last_cleared_tier"
    }
}

public enum WebAdminBenchmarkSuite: String, Codable, Sendable, CaseIterable, Equatable {
    case throughput
    case longContext = "long_context"
    case accuracy
}

public struct WebAdminBenchmarkRequest: Codable, Sendable, Equatable {
    public let suite: WebAdminBenchmarkSuite
    public let model: String?
    public let maxTokens: Int?
    public let contextLength: Int?
    public let iterations: Int?
    public var adapter: String?

    public func validate() -> [WebAdminFieldError] {
        var errors: [WebAdminFieldError] = []
        if let adapter, suite != .accuracy || BenchmarkAdmission.identifier(adapter) == nil || BenchmarkSecretGuard.looksLikeSecret(adapter) {
            errors.append(WebAdminFieldError(field: "adapter", message: "Use a single adapter name without path separators for the accuracy suite."))
        }
        if let maxTokens, (maxTokens < 1 || maxTokens > 4096) {
            errors.append(WebAdminFieldError(field: "max_tokens", message: "max_tokens must be in 1...4096"))
        }
        if let contextLength, (contextLength < 64 || contextLength > 131_072) {
            errors.append(WebAdminFieldError(field: "context_length", message: "context_length must be in 64...131072"))
        }
        if let iterations, (iterations < 1 || iterations > 10) {
            errors.append(WebAdminFieldError(field: "iterations", message: "iterations must be in 1...10"))
        }
        return errors
    }

    enum CodingKeys: String, CodingKey {
        case suite, model, iterations, adapter
        case maxTokens = "max_tokens"
        case contextLength = "context_length"
    }
}

public struct WebAdminBenchmarkSample: Codable, Sendable, Equatable {
    public let name: String
    public let promptTokens: Int
    public let completionTokens: Int
    public let ttftMs: Double
    public let decodeTPS: Double
    public let passed: Bool

    enum CodingKeys: String, CodingKey {
        case name
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case ttftMs = "ttft_ms"
        case decodeTPS = "decode_tps"
        case passed
    }
}

public struct WebAdminBenchmarkReport: Codable, Sendable, Equatable {
    public let id: String
    public let suite: WebAdminBenchmarkSuite
    public let model: String
    public let timestamp: Double
    public let prefillTPS: Double
    public let decodeTPS: Double
    public let ttftMs: Double
    public let prefixHitRatio: Double
    public let accuracyScore: Double?
    public let samples: [WebAdminBenchmarkSample]
    package var execution: BenchmarkExecution?
    package var measurement: BenchmarkEvidence?

    enum CodingKeys: String, CodingKey {
        case id, suite, model, timestamp, samples, execution, measurement
        case prefillTPS = "prefill_tps"
        case decodeTPS = "decode_tps"
        case ttftMs = "ttft_ms"
        case prefixHitRatio = "prefix_hit_ratio"
        case accuracyScore = "accuracy_score"
    }
}

public struct WebAdminClearCacheRequest: Codable, Sendable, Equatable {
    public let tier: String
}

public struct WebAdminOverviewResponse: Codable, Sendable, Equatable {
    public let version: String
    public let currentModelId: String
    public let modelLoaded: Bool
    public let tokensPerSecond: Double
    public let timeToFirstTokenMs: Double
    public let activeRequests: Int
    public let totalRequests: Int
    public let totalTokens: Int
    public let cachedTokens: Int
    public let cacheEfficiencyPercent: Double
    public let uma: WebAdminUMATelemetry
    public let nativeKernelStatus: WebAdminNativeKernelStatus
    public let activePrefills: [WebAdminPrefillProgress]
    public let cacheTiers: WebAdminCacheTierStatus
    public let settings: WebAdminSettings
    public let settingsRevision: UInt64

    enum CodingKeys: String, CodingKey {
        case version
        case currentModelId = "current_model_id"
        case modelLoaded = "model_loaded"
        case tokensPerSecond = "tokens_per_second"
        case timeToFirstTokenMs = "ttft_ms"
        case activeRequests = "active_requests"
        case totalRequests = "total_requests"
        case totalTokens = "total_tokens"
        case cachedTokens = "cached_tokens"
        case cacheEfficiencyPercent = "cache_efficiency_pct"
        case uma
        case nativeKernelStatus = "native_kernel_status"
        case activePrefills = "active_prefills"
        case cacheTiers = "cache_tiers"
        case settings
        case settingsRevision = "settings_revision"
    }
}

public enum WebAdminContrast {
    public struct PalettePair: Sendable, Equatable {
        public let name: String
        public let foreground: String
        public let background: String
        public let minimumRatio: Double
    }

    public static let verifiedPairs: [PalettePair] = [
        PalettePair(name: "light-body", foreground: "#171A21", background: "#F7F8FA", minimumRatio: 4.5),
        PalettePair(name: "light-muted", foreground: "#4A5264", background: "#FFFFFF", minimumRatio: 4.5),
        PalettePair(name: "light-accent", foreground: "#1849A9", background: "#FFFFFF", minimumRatio: 4.5),
        PalettePair(name: "light-danger", foreground: "#B42318", background: "#FEF3F2", minimumRatio: 4.5),
        PalettePair(name: "dark-body", foreground: "#F2F4F8", background: "#11141B", minimumRatio: 4.5),
        PalettePair(name: "dark-muted", foreground: "#B5BECE", background: "#181C26", minimumRatio: 4.5),
        PalettePair(name: "dark-accent", foreground: "#84B6FF", background: "#181C26", minimumRatio: 4.5),
        PalettePair(name: "dark-danger", foreground: "#FDA29B", background: "#2D1618", minimumRatio: 4.5),
    ]

    public static func contrastRatio(hexA: String, hexB: String) -> Double {
        guard let lumA = relativeLuminance(hex: hexA), let lumB = relativeLuminance(hex: hexB) else { return 0 }
        let lighter = max(lumA, lumB)
        let darker = min(lumA, lumB)
        return (lighter + 0.05) / (darker + 0.05)
    }

    private static func relativeLuminance(hex: String) -> Double? {
        let cleaned = hex.hasPrefix("#") ? String(hex.dropFirst()) : hex
        guard cleaned.count == 6, let value = UInt32(cleaned, radix: 16) else { return nil }
        let r = linearChannel(Double((value >> 16) & 0xFF) / 255.0)
        let g = linearChannel(Double((value >> 8) & 0xFF) / 255.0)
        let b = linearChannel(Double(value & 0xFF) / 255.0)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    private static func linearChannel(_ c: Double) -> Double {
        c <= 0.03928 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
    }
}
