import BasaltCore
import Darwin
import Foundation

public enum ExpertPrefetchIOMode: String, Sendable, Equatable, Codable {
    case pread
    case madviseWillNeed
    case madviseAndPread
}

public struct ContiguousExpertPrefetcherOptions: Sendable, Equatable {
    public var ioMode: ExpertPrefetchIOMode
    public var maxSingleReadBytes: Int
    public var maxCoalescedSpanBytes: UInt64

    public init(
        ioMode: ExpertPrefetchIOMode = .madviseAndPread,
        maxSingleReadBytes: Int = 64 * 1024 * 1024,
        maxCoalescedSpanBytes: UInt64 = 4_194_304
    ) {
        self.ioMode = ioMode
        self.maxSingleReadBytes = max(Int(ExpertPrefetchByteRange.pageAlignment), maxSingleReadBytes)
        self.maxCoalescedSpanBytes = max(ExpertPrefetchByteRange.pageAlignment, maxCoalescedSpanBytes)
    }
}

private struct ContiguousPackHandle: ~Copyable {
    private var fd: Int32
    private var baseAddress: UnsafeRawPointer?
    private var mappedBytes: Int
    let fileSize: UInt64

    init(url: URL, mapForMadvise: Bool) throws(BasaltError) {
        let path = url.path
        guard !path.isEmpty,
              !path.contains("\0"),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains("..")
        else {
            throw .invalidRequestStructure(details: "expert prefetcher: unsafe pack path '\(path)'")
        }
        let opened = Darwin.open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard opened >= 0 else {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "expert prefetcher: cannot open \(url.lastPathComponent): \(reason)")
        }
        var st = Darwin.stat()
        guard Darwin.fstat(opened, &st) == 0,
              (st.st_mode & S_IFMT) == S_IFREG,
              st.st_size >= 0
        else {
            _ = Darwin.close(opened)
            throw .invalidRequestStructure(details: "expert prefetcher: \(url.lastPathComponent) must be a regular file")
        }
        let size = UInt64(st.st_size)
        var (mappedPtr, mapLen): (UnsafeRawPointer?, Int) = (nil, 0)
        if mapForMadvise, size > 0 {
            guard let exactLen = Int(exactly: size) else {
                _ = Darwin.close(opened)
                throw .inferenceError("expert prefetcher: pack file exceeds addressable mapping size")
            }
            let mapped = Darwin.mmap(nil, exactLen, PROT_READ, MAP_PRIVATE, opened, 0)
            guard mapped != MAP_FAILED, let ptr = mapped else {
                let code = errno
                _ = Darwin.close(opened)
                throw .inferenceError("expert prefetcher: mmap failed (\(String(cString: strerror(code))))")
            }
            (mappedPtr, mapLen) = (UnsafeRawPointer(ptr), exactLen)
        }
        (self.fd, self.baseAddress, self.mappedBytes, self.fileSize) = (opened, mappedPtr, mapLen, size)
    }

    var descriptor: Int32 { fd }

    borrowing func adviseWillNeed(offset: UInt64, length: UInt64) -> Bool {
        guard let baseAddress,
              mappedBytes > 0,
              offset < UInt64(mappedBytes),
              length > 0,
              let start = Int(exactly: offset)
        else {
            return false
        }
        let clamped = min(length, UInt64(mappedBytes) - offset)
        guard let count = Int(exactly: clamped), count > 0 else { return false }
        let mutable = UnsafeMutableRawPointer(mutating: baseAddress.advanced(by: start))
        return Darwin.madvise(mutable, count, MADV_WILLNEED) == 0
    }

    consuming func close() {
        if let baseAddress {
            _ = Darwin.munmap(UnsafeMutableRawPointer(mutating: baseAddress), mappedBytes)
            self.baseAddress = nil
            self.mappedBytes = 0
        }
        if fd >= 0 {
            _ = Darwin.close(fd)
            fd = -1
        }
    }

    deinit {
        if let baseAddress {
            _ = Darwin.munmap(UnsafeMutableRawPointer(mutating: baseAddress), mappedBytes)
        }
        if fd >= 0 {
            _ = Darwin.close(fd)
        }
    }
}

private struct ContiguousPackSlot: ~Copyable {
    private var storage = UniqueArray<ContiguousPackHandle>()

    mutating func store(_ handle: consuming ContiguousPackHandle) {
        closeAll()
        storage.append(consume handle)
    }

    mutating func closeAll() {
        while !storage.isEmpty {
            storage.removeLast().close()
        }
    }

    var isOpen: Bool { storage.count == 1 }
    var descriptor: Int32 { storage.count == 1 ? storage[0].descriptor : -1 }
    var fileSize: UInt64 { storage.count == 1 ? storage[0].fileSize : 0 }

    borrowing func adviseWillNeed(offset: UInt64, length: UInt64) -> Bool {
        storage.count == 1 ? storage[0].adviseWillNeed(offset: offset, length: length) : false
    }
}

private struct ContiguousReadSpec: Sendable {
    let epoch: UInt64
    let descriptor: Int32
    let fileSize: UInt64
    let spans: [ExpertContiguousSpan]
    let maxReadBytes: Int
}

private enum ContiguousReadOutcome: Sendable {
    case completed(items: [ExpertPrefetchCompletionItem], payloads: [ExpertKey: [UInt8]])
    case cancelled(bytesAlreadyRead: ByteCount)
    case failed(bytesAlreadyRead: ByteCount)
}

public struct ContiguousPrefetchIOMetrics: Sendable, Equatable {
    public var routingDecisionsRecorded = 0
    public var coalescedSpanRequests = 0
    public var uncoalescedExpertRequests = 0
    public var coalescedBytesIssued: UInt64 = 0
    public var lastPlannedSpans: [ExpertContiguousSpan] = []
    public var ioRequestsSaved: Int { max(0, uncoalescedExpertRequests - coalescedSpanRequests) }
    public init() {}
}

public struct ContiguousPrefetchStepResult: Sendable, Equatable {
    public let epoch: UInt64
    public let resolution: ExpertPrefetchResolution
    public let plan: ExpertPrefetchPlan
    public let spans: [ExpertContiguousSpan]
}

private struct ReadTaskContext: Sendable {
    let taskID: UInt64
    let epoch: UInt64
    let generation: UInt64
    let trackInPlanner: Bool
}

public actor ContiguousExpertPrefetcher {
    public typealias PrefetchReadHook = @Sendable (UInt64, ExpertContiguousSpan) async -> Void

    public let options: ContiguousExpertPrefetcherOptions
    private var planner: ExpertPrefetchPlannerCore
    private var registeredRanges: [ExpertKey: ExpertPrefetchByteRange]
    private var handleSlot = ContiguousPackSlot()
    private let beforeReadHook: PrefetchReadHook?
    private var activeInFlightTaskID: UInt64?
    private var nextTaskID: UInt64 = 0
    private var lookaheadGeneration: UInt64 = 0
    private var inFlightTasks: [UInt64: Task<Void, Never>] = [:]
    private var stagedBytes: [ExpertKey: [UInt8]] = [:]
    private var lastRoutedLayer: (layer: Int, experts: [Int])?
    private var metrics = ContiguousPrefetchIOMetrics()
    private var isShutDown = false

    public init(
        fileURL: URL,
        config: ExpertPrefetchConfig,
        ranges: [ExpertKey: ExpertPrefetchByteRange] = [:],
        options: ContiguousExpertPrefetcherOptions = ContiguousExpertPrefetcherOptions(),
        beforeReadHook: PrefetchReadHook? = nil
    ) throws(BasaltError) {
        let needsMapping = options.ioMode == .madviseWillNeed || options.ioMode == .madviseAndPread
        let handle = try ContiguousPackHandle(url: fileURL, mapForMadvise: needsMapping)
        self.options = options
        self.planner = ExpertPrefetchPlannerCore(config: config)
        self.registeredRanges = ranges
        self.beforeReadHook = beforeReadHook
        self.handleSlot.store(handle)
    }

    public var epoch: UInt64 { planner.epoch }
    public var stats: ExpertPrefetchStats { planner.stats }
    public var config: ExpertPrefetchConfig { planner.config }
    public var ioMetrics: ContiguousPrefetchIOMetrics { metrics }
    public var fileSize: UInt64 { handleSlot.fileSize }
    public var isClosed: Bool { isShutDown || !handleSlot.isOpen }
    public var stagedKeys: [ExpertKey] { stagedBytes.keys.sorted() }

    public func registerRange(_ range: ExpertPrefetchByteRange) {
        registerRanges([range])
    }

    public func registerRanges(_ ranges: [ExpertPrefetchByteRange]) {
        guard !isShutDown else { return }
        var remapped = false
        for range in ranges {
            if let previous = registeredRanges.updateValue(range, forKey: range.key), previous != range { remapped = true }
        }
        if remapped { invalidateEpoch() }
    }

    public func observeTransition(fromLayer: Int, sourceExperts: [Int], nextLayerExperts: [Int]) {
        guard !isShutDown else { return }
        planner.observeTransition(fromLayer: fromLayer, sourceExperts: sourceExperts, nextLayerExperts: nextLayerExperts)
    }

    public func predictNextLayerCandidates(
        fromLayer: Int,
        activeExperts: [Int],
        topK: Int? = nil
    ) -> [ExpertPrefetchCandidate] {
        planner.predictNextLayerCandidates(fromLayer: fromLayer, activeExperts: activeExperts, topK: topK)
    }

    public func scheduleNextLayerPrefetch(_ request: ExpertPrefetchRequest) -> ExpertPrefetchPlan {
        schedulePlanWithSpans(request).plan
    }

    public func recordRoutingAndScheduleLookahead(
        layer: Int,
        selectedExperts: [Int],
        residentHotExperts: Set<ExpertKey> = [],
        predictedByLayer: [Int: [Int]] = [:],
        lookaheadDepth: Int = 1
    ) -> ContiguousPrefetchStepResult {
        guard !isShutDown, handleSlot.isOpen, layer >= 0, layer < planner.config.layerCount else {
            return ContiguousPrefetchStepResult(
                epoch: planner.epoch, resolution: ExpertPrefetchResolution(layer: layer, hits: [], misses: [], wasted: []),
                plan: ExpertPrefetchPlan.empty(epoch: planner.epoch, fromLayer: layer), spans: []
            )
        }
        let validSelected = validUniqueExperts(selectedExperts)
        metrics.routingDecisionsRecorded += 1
        if let prev = lastRoutedLayer, prev.layer + 1 == layer, !prev.experts.isEmpty, !validSelected.isEmpty {
            planner.observeTransition(fromLayer: prev.layer, sourceExperts: prev.experts, nextLayerExperts: validSelected)
        }
        let resolution = observeLayerRouting(layer: layer, routedExperts: validSelected, residentHotExperts: residentHotExperts)
        lastRoutedLayer = validSelected.isEmpty ? nil : (layer: layer, experts: validSelected)
        let scheduled = predictedByLayer.isEmpty
            ? schedulePlanWithSpans(ExpertPrefetchRequest(fromLayer: layer, activeExperts: validSelected, residentHotExperts: residentHotExperts))
            : scheduleExplicitLookahead(
                fromLayer: layer, activeExperts: validSelected, residentHotExperts: residentHotExperts,
                predictedByLayer: predictedByLayer, depth: max(1, min(4, lookaheadDepth))
            )
        return ContiguousPrefetchStepResult(epoch: scheduled.plan.epoch, resolution: resolution, plan: scheduled.plan, spans: scheduled.spans)
    }

    public func observeLayerRouting(layer: Int, routedExperts: [Int], residentHotExperts: Set<ExpertKey> = []) -> ExpertPrefetchResolution {
        let resolution = planner.observeLayerRouting(layer: layer, routedExperts: routedExperts, residentHotExperts: residentHotExperts)
        if planner.activePlanEpoch == nil { cancelActiveInFlight() }
        for wastedKey in resolution.wasted { stagedBytes.removeValue(forKey: wastedKey) }
        return resolution
    }

    public func takePrefetchedBytes(for key: ExpertKey) -> [UInt8]? {
        isShutDown ? nil : stagedBytes.removeValue(forKey: key)
    }

    public func invalidateEpoch(countCompletedAsWasted: Bool = true) {
        lookaheadGeneration &+= 1
        lastRoutedLayer = nil
        cancelActiveInFlight()
        planner.invalidateEpoch(countCompletedAsWasted: countCompletedAsWasted)
        stagedBytes.removeAll(keepingCapacity: true)
    }

    public func drainInFlight() async {
        while !inFlightTasks.isEmpty {
            let tasks = Array(inFlightTasks.values)
            for task in tasks { await task.value }
        }
    }

    public func shutdown() async {
        await withTaskCancellationShield {
            isShutDown = true
            lookaheadGeneration &+= 1
            lastRoutedLayer = nil
            activeInFlightTaskID = nil
            while !inFlightTasks.isEmpty {
                let pending = Array(inFlightTasks.values)
                for task in pending { task.cancel() }
                for task in pending { await task.value }
            }
            stagedBytes.removeAll()
            planner.invalidateEpoch(countCompletedAsWasted: false)
            handleSlot.closeAll()
        }
    }
}

extension ContiguousExpertPrefetcher {
    private func schedulePlanWithSpans(_ request: ExpertPrefetchRequest) -> (plan: ExpertPrefetchPlan, spans: [ExpertContiguousSpan]) {
        guard !isShutDown, handleSlot.isOpen else {
            return (ExpertPrefetchPlan.empty(epoch: planner.epoch, fromLayer: request.fromLayer), [])
        }
        lookaheadGeneration &+= 1
        cancelActiveInFlight()
        pruneStagedBytes(atOrBelowLayer: request.fromLayer)
        let plan = planner.planNextLayerPrefetch(request) { registeredRanges[$0] }
        let spans = dispatchEntries(plan.entries, epoch: plan.epoch, trackInPlanner: true)
        return (plan, spans)
    }

    private func scheduleExplicitLookahead(
        fromLayer: Int,
        activeExperts: [Int],
        residentHotExperts: Set<ExpertKey>,
        predictedByLayer: [Int: [Int]],
        depth: Int
    ) -> (plan: ExpertPrefetchPlan, spans: [ExpertContiguousSpan]) {
        lookaheadGeneration &+= 1
        cancelActiveInFlight()
        pruneStagedBytes(atOrBelowLayer: fromLayer)
        let (entries, summary) = buildExplicitEntries(
            fromLayer: fromLayer, activeExperts: activeExperts,
            residentHotExperts: residentHotExperts, predictedByLayer: predictedByLayer, depth: depth
        )
        let targetLayer = min(max(0, planner.config.layerCount - 1), fromLayer + 1)
        let plan = ExpertPrefetchPlan(epoch: planner.epoch, fromLayer: fromLayer, targetLayer: targetLayer, entries: entries, summary: summary)
        let spans = dispatchEntries(entries, epoch: plan.epoch, trackInPlanner: false)
        return (plan, spans)
    }

    private func dispatchEntries(_ entries: [ExpertPrefetchPlanEntry], epoch planEpoch: UInt64, trackInPlanner: Bool) -> [ExpertContiguousSpan] {
        guard !entries.isEmpty else { return [] }
        let spans = Self.validatedSpans(
            from: entries, fileSize: handleSlot.fileSize,
            maxSpanBytes: options.maxCoalescedSpanBytes, maxReadBytes: options.maxSingleReadBytes
        )
        guard !spans.isEmpty else {
            if trackInPlanner { planner.recordPrefetchCancelled(epoch: planEpoch) }
            return []
        }
        recordCoalescedSpans(spans)
        if options.ioMode == .madviseWillNeed || options.ioMode == .madviseAndPread {
            issueMadviseHints(for: spans)
        }
        if options.ioMode == .madviseWillNeed {
            if trackInPlanner {
                let items = spans.flatMap(\.entries).map { ExpertPrefetchCompletionItem(key: $0.key, bytesRead: .zero) }
                _ = planner.recordPrefetchCompletion(epoch: planEpoch, completed: items)
            }
            return spans
        }
        launchContiguousReadTask(epoch: planEpoch, generation: lookaheadGeneration, trackInPlanner: trackInPlanner, spans: spans)
        return spans
    }

    private func buildExplicitEntries(
        fromLayer: Int,
        activeExperts: [Int],
        residentHotExperts: Set<ExpertKey>,
        predictedByLayer: [Int: [Int]],
        depth: Int
    ) -> ([ExpertPrefetchPlanEntry], ExpertPrefetchPlan.BudgetSummary) {
        let budget = planner.config.budget
        let protectedCount = budget.protectCurrentLayerSlots ? activeExperts.count : 0
        let slotLimit = min(budget.maxSlots, max(0, budget.cacheSlotCapacity - protectedCount))
        var (entries, totalBytes, hotSkips, capSkips) = ([ExpertPrefetchPlanEntry](), Int64(0), 0, 0)
        for offset in 1 ... depth {
            let targetLayer = fromLayer + offset
            guard targetLayer < planner.config.layerCount, let predicted = predictedByLayer[targetLayer] else { continue }
            for expert in validUniqueExperts(predicted) {
                let key = ExpertKey(layer: targetLayer, expert: expert)
                if residentHotExperts.contains(key) || stagedBytes[key] != nil { hotSkips += 1; continue }
                let range = registeredRanges[key]
                let est = range.map { Int64(min($0.alignedLength, UInt64(Int64.max))) } ?? planner.config.defaultExpertBytes.rawValue
                let (nextBytes, ov) = totalBytes.addingReportingOverflow(est)
                guard entries.count < slotLimit, !ov, nextBytes <= budget.maxBytes.rawValue else { capSkips += 1; continue }
                totalBytes = nextBytes
                entries.append(ExpertPrefetchPlanEntry(key: key, score: 1, byteRange: range, estimatedBytes: ByteCount(est)))
            }
        }
        let summary = ExpertPrefetchPlan.BudgetSummary(
            totalBytes: ByteCount(totalBytes), deduplicatedHotCount: hotSkips,
            budgetCappedCount: capSkips, protectedSlotCount: protectedCount
        )
        return (entries, summary)
    }

    private func validUniqueExperts(_ experts: [Int]) -> [Int] {
        var (seen, unique) = (Set<Int>(), [Int]())
        unique.reserveCapacity(experts.count)
        let limit = planner.config.expertsPerLayer
        for expert in experts where expert >= 0 && (limit == 0 || expert < limit) {
            if seen.insert(expert).inserted { unique.append(expert) }
        }
        return unique
    }

    private func recordCoalescedSpans(_ spans: [ExpertContiguousSpan]) {
        metrics.coalescedSpanRequests += spans.count
        metrics.uncoalescedExpertRequests += spans.reduce(0) { $0 + $1.entries.count }
        metrics.coalescedBytesIssued &+= spans.reduce(UInt64(0)) { $0 &+ $1.alignedLength }
        metrics.lastPlannedSpans = spans
    }
}

extension ContiguousExpertPrefetcher {
    private func cancelActiveInFlight() {
        guard let active = activeInFlightTaskID else { return }
        inFlightTasks[active]?.cancel()
        activeInFlightTaskID = nil
    }

    private func pruneStagedBytes(atOrBelowLayer layer: Int) {
        for key in stagedBytes.keys.filter({ $0.layer <= layer }) { stagedBytes.removeValue(forKey: key) }
    }

    private func issueMadviseHints(for spans: [ExpertContiguousSpan]) {
        var issued = 0
        for span in spans where handleSlot.adviseWillNeed(offset: span.alignedOffset, length: span.alignedLength) { issued += 1 }
        planner.recordMadviseHints(issued)
    }

    private func launchContiguousReadTask(epoch planEpoch: UInt64, generation: UInt64, trackInPlanner: Bool, spans: [ExpertContiguousSpan]) {
        let fd = handleSlot.descriptor
        guard fd >= 0 else {
            if trackInPlanner { planner.recordPrefetchCancelled(epoch: planEpoch) }
            return
        }
        nextTaskID &+= 1
        let ctx = ReadTaskContext(taskID: nextTaskID, epoch: planEpoch, generation: generation, trackInPlanner: trackInPlanner)
        let spec = ContiguousReadSpec(epoch: planEpoch, descriptor: fd, fileSize: handleSlot.fileSize, spans: spans, maxReadBytes: options.maxSingleReadBytes)
        let hook = beforeReadHook
        activeInFlightTaskID = ctx.taskID
        inFlightTasks[ctx.taskID] = Task { @concurrent in
            let outcome = await Self.executeReads(spec, beforeReadHook: hook)
            await self.finishReadTask(ctx, outcome: outcome)
        }
    }

    private func finishReadTask(_ ctx: ReadTaskContext, outcome: ContiguousReadOutcome) {
        inFlightTasks.removeValue(forKey: ctx.taskID)
        if activeInFlightTaskID == ctx.taskID { activeInFlightTaskID = nil }
        guard !isShutDown else { return }
        switch outcome {
        case .cancelled(let alreadyRead), .failed(let alreadyRead):
            if ctx.trackInPlanner { planner.recordPrefetchCancelled(epoch: ctx.epoch, bytesAlreadyRead: alreadyRead) }
        case .completed(let items, let payloads):
            if ctx.trackInPlanner {
                if planner.recordPrefetchCompletion(epoch: ctx.epoch, completed: items) {
                    for (key, data) in payloads { stagedBytes[key] = data }
                }
            } else if ctx.generation == lookaheadGeneration, ctx.epoch == planner.epoch {
                for (key, data) in payloads { stagedBytes[key] = data }
            }
        }
    }
}

extension ContiguousExpertPrefetcher {
    public static func coalesceExpertSpans(
        entries: [ExpertPrefetchPlanEntry], fileSize: UInt64,
        maxSpanBytes: UInt64 = 4_194_304, maxReadBytes: Int = 64 * 1024 * 1024
    ) -> [ExpertContiguousSpan] {
        validatedSpans(from: entries, fileSize: fileSize, maxSpanBytes: maxSpanBytes, maxReadBytes: maxReadBytes)
    }
    private static func validatedSpans(
        from entries: [ExpertPrefetchPlanEntry],
        fileSize: UInt64,
        maxSpanBytes: UInt64,
        maxReadBytes: Int
    ) -> [ExpertContiguousSpan] {
        guard fileSize > 0, maxReadBytes > 0 else { return [] }
        let limit = min(maxSpanBytes, UInt64(maxReadBytes))
        var bounded: [ExpertPrefetchPlanEntry] = []
        bounded.reserveCapacity(entries.count)
        for entry in entries {
            guard let range = entry.byteRange, range.isPageAligned else { continue }
            let (payloadEnd, ov) = range.offset.addingReportingOverflow(range.length)
            guard !ov, payloadEnd <= fileSize, range.alignedOffset < fileSize else { continue }
            bounded.append(entry)
        }
        return ExpertPrefetchPlannerCore.coalesceContiguousSpans(bounded, maxSpanBytes: limit)
    }

    private nonisolated static func executeReads(
        _ spec: ContiguousReadSpec,
        beforeReadHook: PrefetchReadHook?
    ) async -> ContiguousReadOutcome {
        var (items, payloads, bytesSoFar) = ([ExpertPrefetchCompletionItem](), [ExpertKey: [UInt8]](), Int64(0))
        for span in spec.spans {
            if let beforeReadHook { await beforeReadHook(spec.epoch, span) }
            if Task.isCancelled { return .cancelled(bytesAlreadyRead: ByteCount(bytesSoFar)) }
            guard let buffer = readSpanBytes(spec: spec, span: span) else {
                return .failed(bytesAlreadyRead: ByteCount(bytesSoFar))
            }
            bytesSoFar = saturatingAddInt64(bytesSoFar, Int64(buffer.count))
            guard extractEntries(from: buffer, span: span, items: &items, payloads: &payloads) else {
                return .failed(bytesAlreadyRead: ByteCount(bytesSoFar))
            }
        }
        return Task.isCancelled
            ? .cancelled(bytesAlreadyRead: ByteCount(bytesSoFar))
            : .completed(items: items, payloads: payloads)
    }

    private nonisolated static func readSpanBytes(spec: ContiguousReadSpec, span: ExpertContiguousSpan) -> [UInt8]? {
        guard span.alignedOffset < spec.fileSize else { return nil }
        let clamped = min(span.alignedLength, spec.fileSize - span.alignedOffset)
        guard let byteCount = Int(exactly: clamped), byteCount > 0, byteCount <= spec.maxReadBytes else {
            return nil
        }
        var buffer = [UInt8](repeating: 0, count: byteCount)
        let ok = buffer.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return preadExact(descriptor: spec.descriptor, into: base, count: byteCount, at: span.alignedOffset)
        }
        return ok ? buffer : nil
    }

    private nonisolated static func preadExact(
        descriptor: Int32,
        into base: UnsafeMutableRawPointer,
        count: Int,
        at offset: UInt64
    ) -> Bool {
        var done = 0
        while done < count {
            guard let current = try? CheckedOffset64.add(offset, UInt64(done), context: "expert prefetch"),
                  let off = try? CheckedOffset64.toOffT(current, context: "expert prefetch")
            else {
                return false
            }
            let read = Darwin.pread(descriptor, base.advanced(by: done), count - done, off)
            if read < 0, errno == EINTR { continue }
            guard read > 0 else { return false }
            done += read
        }
        return true
    }

    private nonisolated static func extractEntries(
        from buffer: [UInt8],
        span: ExpertContiguousSpan,
        items: inout [ExpertPrefetchCompletionItem],
        payloads: inout [ExpertKey: [UInt8]]
    ) -> Bool {
        let count = span.entries.count
        guard count > 0 else { return true }
        var remaining = Int64(buffer.count)
        for (index, entry) in span.entries.enumerated() {
            guard let range = entry.byteRange,
                  range.offset >= span.alignedOffset,
                  let relStart = Int(exactly: range.offset - span.alignedOffset),
                  let length = Int(exactly: range.length),
                  relStart + length <= buffer.count
            else {
                return false
            }
            payloads[entry.key] = Array(buffer[relStart ..< (relStart + length)])
            let attributed = index == count - 1
                ? max(0, remaining)
                : max(0, min(remaining, Int64(clamping: range.alignedLength)))
            remaining = max(0, remaining - attributed)
            items.append(ExpertPrefetchCompletionItem(key: entry.key, bytesRead: ByteCount(attributed)))
        }
        return true
    }

    private nonisolated static func saturatingAddInt64(_ lhs: Int64, _ rhs: Int64) -> Int64 {
        let (sum, ov) = lhs.addingReportingOverflow(max(0, rhs))
        return ov ? Int64.max : sum
    }
}
