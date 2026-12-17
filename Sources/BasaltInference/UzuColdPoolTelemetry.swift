import BasaltCore
import CoreFoundation
import Darwin
import Foundation
import Metal
import MLX

public struct UzuColdPoolPlan: Codable, Equatable, Sendable {
    public static let defaultWorkingSetBytes = 256 * 1024 * 1024

    public let workingSetBytes: Int
    public let bytesPerCopy: Int
    public let copyCount: Int
    public let totalBytes: Int

    public init(workingSetBytes: Int = defaultWorkingSetBytes, bytesPerCopy: Int) {
        let safeWS = max(1, workingSetBytes)
        let safeCopy = max(1, bytesPerCopy)
        let count = max(1, (safeWS + safeCopy - 1) / safeCopy)
        self.workingSetBytes = safeWS
        self.bytesPerCopy = safeCopy
        self.copyCount = count
        self.totalBytes = count * safeCopy
    }

    public var asColdL2Plan: ColdL2BufferPlan {
        ColdL2BufferPlan(
            minimumFlushBytes: workingSetBytes,
            workingSetBytes: bytesPerCopy,
            slotCount: copyCount,
            totalAllocatedBytes: totalBytes,
            defeatsL2Cache: totalBytes >= ColdL2BufferPlan.minimumProductionFlushBytes
        )
    }
}

public struct UzuColdPool<Element> {
    public let plan: UzuColdPoolPlan
    private let allocator: () -> Element
    private var copies: [Element] = []
    private var nextIndex: Int = 0

    public init(
        bytesPerCopy: Int,
        workingSetBytes: Int = UzuColdPoolPlan.defaultWorkingSetBytes,
        allocator: @escaping () -> Element
    ) {
        self.plan = UzuColdPoolPlan(workingSetBytes: workingSetBytes, bytesPerCopy: bytesPerCopy)
        self.allocator = allocator
    }

    public var allocatedCount: Int { copies.count }

    public mutating func next() -> Element {
        if copies.isEmpty {
            copies.reserveCapacity(plan.copyCount)
            for _ in 0 ..< plan.copyCount {
                copies.append(allocator())
            }
        }
        let idx = nextIndex
        nextIndex = (idx + 1) % copies.count
        return copies[idx]
    }
}

public struct UzuGPUClockAnchor: Sendable, Equatable {
    public let hostTimestampSeconds: Double
    public let gpuNanoseconds: UInt64
    public let timestampFrequency: UInt64
    public let bracketNanoseconds: UInt64

    public init(
        hostTimestampSeconds: Double,
        gpuNanoseconds: UInt64,
        timestampFrequency: UInt64,
        bracketNanoseconds: UInt64
    ) {
        self.hostTimestampSeconds = hostTimestampSeconds
        self.gpuNanoseconds = gpuNanoseconds
        self.timestampFrequency = max(1, timestampFrequency)
        self.bracketNanoseconds = bracketNanoseconds
    }

    public static func sample(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) -> UzuGPUClockAnchor? {
        guard let device else { return nil }
        let clock = ContinuousClock()
        var bestBracket = UInt64.max
        var bestGPU: UInt64 = 0
        var bestHost = 0.0
        for _ in 0 ..< 8 {
            let t0 = clock.now
            let stamps = device.sampleTimestamps()
            let t1 = clock.now
            let elapsed = t0.duration(to: t1)
            let bracketNs = UInt64(max(0, elapsed.components.seconds)) &* 1_000_000_000
                &+ UInt64(max(0, elapsed.components.attoseconds / 1_000_000_000))
            if bracketNs < bestBracket {
                bestBracket = bracketNs
                bestGPU = stamps.gpu
                bestHost = ProcessInfo.processInfo.systemUptime
            }
        }
        return UzuGPUClockAnchor(
            hostTimestampSeconds: bestHost,
            gpuNanoseconds: bestGPU,
            timestampFrequency: device.queryTimestampFrequency(),
            bracketNanoseconds: bestBracket
        )
    }

    public func seconds(forTick tick: UInt64) -> Double {
        let ns = (Double(tick) * 1_000_000_000.0) / Double(timestampFrequency)
        let deltaNs = ns - Double(gpuNanoseconds)
        return hostTimestampSeconds + (deltaNs / 1_000_000_000.0)
    }
}

public struct UzuGPUTimestampSpan: Codable, Sendable, Equatable {
    public let name: String
    public let gpuStartSeconds: Double
    public let gpuEndSeconds: Double

    public var durationSeconds: Double {
        max(0, gpuEndSeconds - gpuStartSeconds)
    }

    public init(name: String, gpuStartSeconds: Double, gpuEndSeconds: Double) {
        self.name = name
        self.gpuStartSeconds = gpuStartSeconds
        self.gpuEndSeconds = max(gpuStartSeconds, gpuEndSeconds)
    }
}

public actor UzuGPUTimestampRecorder {
    private let device: (any MTLDevice)?
    private var spans: [UzuGPUTimestampSpan] = []

    public init(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) {
        self.device = device
    }

    public var supportsMTL4CounterHeap: Bool {
        device?.supportsFamily(.metal4) ?? false
    }

    public func sampleClockAnchor() -> UzuGPUClockAnchor? {
        UzuGPUClockAnchor.sample(device: device)
    }

    public func recordSpan(name: String, startSeconds: Double, endSeconds: Double) {
        guard startSeconds.isFinite, endSeconds.isFinite, startSeconds >= 0 else { return }
        spans.append(UzuGPUTimestampSpan(
            name: name,
            gpuStartSeconds: startSeconds,
            gpuEndSeconds: endSeconds
        ))
    }

    public func recordCommandBuffer(name: String, gpuStartTime: CFTimeInterval, gpuEndTime: CFTimeInterval) {
        guard gpuEndTime >= gpuStartTime, gpuStartTime > 0 else { return }
        spans.append(UzuGPUTimestampSpan(
            name: name,
            gpuStartSeconds: gpuStartTime,
            gpuEndSeconds: gpuEndTime
        ))
    }

    public func snapshotSpans() -> [UzuGPUTimestampSpan] {
        spans
    }

    public func totalGPUSeconds() -> Double {
        spans.reduce(0.0) { $0 + $1.durationSeconds }
    }

    public func reset() {
        spans.removeAll(keepingCapacity: false)
    }
}

public actor UzuIOReportEnergySource {
    private typealias CopyChannelsFn = @convention(c) (CFString?, CFString?, UInt64, UInt64, UInt64) -> Unmanaged<CFMutableDictionary>?
    private typealias CreateSubFn = @convention(c) (UnsafeMutableRawPointer?, CFMutableDictionary, UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>?, UInt64, CFTypeRef?) -> OpaquePointer?
    private typealias CreateSamplesFn = @convention(c) (OpaquePointer, CFMutableDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias ChannelNameFn = @convention(c) (CFDictionary) -> Unmanaged<CFString>?
    private typealias ChannelUnitFn = @convention(c) (CFDictionary) -> UInt64
    private typealias SimpleIntFn = @convention(c) (CFDictionary, Int32) -> Int64

    private var initialized = false
    private var subscription: OpaquePointer?
    private var subscribedChannels: CFMutableDictionary?
    private var createSamplesFn: CreateSamplesFn?
    private var channelUnitFn: ChannelUnitFn?
    private var simpleIntFn: SimpleIntFn?

    public init() {}

    public func readGPUJoules() -> Double? {
        ensureSubscribed()
        guard let subscription,
              let subscribedChannels,
              let createSamplesFn,
              let channelUnitFn,
              let simpleIntFn,
              let samples = createSamplesFn(subscription, subscribedChannels, nil)?.takeRetainedValue()
        else { return nil }
        let key = "IOReportChannels" as CFString
        guard let rawChannels = CFDictionaryGetValue(samples, Unmanaged.passUnretained(key).toOpaque()) else {
            return nil
        }
        let channels = Unmanaged<CFArray>.fromOpaque(rawChannels).takeUnretainedValue()
        guard CFArrayGetCount(channels) == 1,
              let rawEntry = CFArrayGetValueAtIndex(channels, 0)
        else { return nil }
        let channel = Unmanaged<CFDictionary>.fromOpaque(rawEntry).takeUnretainedValue()
        let unit = channelUnitFn(channel)
        guard ((unit >> 56) & 0xFF) == 3 else { return nil }
        let exponent = Int((unit >> 32) & 0xFF) - 127
        let value = Double(simpleIntFn(channel, 0))
        let joules = value * Foundation.pow(10.0, Double(exponent))
        return joules.isFinite && joules >= 0 ? joules : nil
    }

    private func ensureSubscribed() {
        guard !initialized else { return }
        initialized = true
        guard let handle = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY) else { return }
        guard let copySym = dlsym(handle, "IOReportCopyChannelsInGroup"),
              let subSym = dlsym(handle, "IOReportCreateSubscription"),
              let sampSym = dlsym(handle, "IOReportCreateSamples"),
              let nameSym = dlsym(handle, "IOReportChannelGetChannelName"),
              let unitSym = dlsym(handle, "IOReportChannelGetUnit"),
              let intSym = dlsym(handle, "IOReportSimpleGetIntegerValue")
        else { return }
        let copyChannels = unsafeBitCast(copySym, to: CopyChannelsFn.self)
        let createSub = unsafeBitCast(subSym, to: CreateSubFn.self)
        let channelName = unsafeBitCast(nameSym, to: ChannelNameFn.self)
        self.createSamplesFn = unsafeBitCast(sampSym, to: CreateSamplesFn.self)
        self.channelUnitFn = unsafeBitCast(unitSym, to: ChannelUnitFn.self)
        self.simpleIntFn = unsafeBitCast(intSym, to: SimpleIntFn.self)
        guard let group = copyChannels("Energy Model" as CFString, nil, 0, 0, 0)?.takeRetainedValue() else { return }
        let channelsKey = "IOReportChannels" as CFString
        guard let rawChannels = CFDictionaryGetValue(group, Unmanaged.passUnretained(channelsKey).toOpaque()) else { return }
        let channels = Unmanaged<CFArray>.fromOpaque(rawChannels).takeUnretainedValue()
        var callbacks = kCFTypeArrayCallBacks
        let selected = CFArrayCreateMutable(nil, 1, &callbacks)
        for idx in 0 ..< CFArrayGetCount(channels) {
            guard let ptr = CFArrayGetValueAtIndex(channels, idx) else { continue }
            let ch = Unmanaged<CFDictionary>.fromOpaque(ptr).takeUnretainedValue()
            if let name = channelName(ch)?.takeUnretainedValue() as String?, name == "GPU Energy" {
                CFArrayAppendValue(selected, ptr)
            }
        }
        guard let selected, CFArrayGetCount(selected) == 1 else { return }
        CFDictionarySetValue(group, Unmanaged.passUnretained(channelsKey).toOpaque(), Unmanaged.passUnretained(selected).toOpaque())
        var outChannels: Unmanaged<CFMutableDictionary>?
        self.subscription = createSub(nil, group, &outChannels, 0, nil)
        self.subscribedChannels = outChannels?.takeRetainedValue()
    }
}

public struct UzuEnergyRunSummary: Codable, Sendable, Equatable {
    public let gpuActiveSeconds: Double
    public let prefillTokens: Int
    public let decodeTokens: Int
    public let totalJoules: Double?
    public let inputJoulesPerToken: Double?
    public let outputJoulesPerToken: Double?
    public let meanWatts: Double?

    public init(
        gpuActiveSeconds: Double,
        prefillTokens: Int,
        decodeTokens: Int,
        startJoules: Double?,
        endJoules: Double?
    ) {
        self.gpuActiveSeconds = max(0, gpuActiveSeconds)
        self.prefillTokens = max(0, prefillTokens)
        self.decodeTokens = max(0, decodeTokens)
        if let startJoules, let endJoules, endJoules >= startJoules {
            let delta = endJoules - startJoules
            self.totalJoules = delta
            let totalTok = self.prefillTokens + self.decodeTokens
            self.inputJoulesPerToken = totalTok > 0 ? delta / Double(totalTok) : nil
            self.outputJoulesPerToken = self.decodeTokens > 0 ? delta / Double(self.decodeTokens) : nil
            self.meanWatts = self.gpuActiveSeconds > 0 ? delta / self.gpuActiveSeconds : nil
        } else {
            self.totalJoules = nil
            self.inputJoulesPerToken = nil
            self.outputJoulesPerToken = nil
            self.meanWatts = nil
        }
    }

    public var asHardwareTelemetry: UzuHardwareEnergyTelemetry {
        UzuHardwareEnergyTelemetry(
            gpuActiveSeconds: gpuActiveSeconds,
            totalJoules: totalJoules,
            inputJoulesPerToken: inputJoulesPerToken,
            outputJoulesPerToken: outputJoulesPerToken,
            meanWatts: meanWatts
        )
    }
}

extension ServingSLORecord {
    public func withUzuHardwareRun(_ summary: UzuEnergyRunSummary) -> ServingSLORecord {
        withHardwareTelemetry(summary.asHardwareTelemetry)
    }
}
