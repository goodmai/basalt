import BasaltCore
import Darwin
import Foundation
import MLX

struct PackFieldTarget: Sendable {
    let field: FixedRecordFieldDescriptor
    let module: Int
    let bufferIndex: Int
}

final class ContiguousExpertPack {
    enum PackFormat {
        case fixed(FixedRecordExpertPackHeader)
        case strx(StrxPackHeader)
    }

    let url: URL
    let handle: FileHandle
    let format: PackFormat
    let targetsByGroup: [Int: [PackFieldTarget]]

    var header: FixedRecordExpertPackHeader {
        switch format {
        case .fixed(let h):
            return h
        case .strx(let s):
            let stride = Int(s.layers.map(\.expertBytes).max() ?? 64)
            let aligned = FixedRecordExpertPackHeader.alignUp(stride, to: 64) ?? stride
            return FixedRecordExpertPackHeader(
                geometry: .init(layerCount: s.layerCount, expertsPerLayer: s.expertsPerLayer),
                layout: .init(headerBytes: s.headerBytes, recordStrideBytes: aligned, payloadBytesPerRecord: stride, fields: []),
                quantization: .init(bits: 4, groupSize: 32)
            )
        }
    }

    init?(directory: URL, groups: [LayerState], layouts: [ExpertLayout], sourceFiles: [FileHandle] = []) {
        let candidate = Self.locatePackFile(in: directory)
        guard let url = candidate,
              let size = (try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64),
              let handle = try? FileHandle(forReadingFrom: url) else {
            return nil
        }
        _ = Darwin.fcntl(handle.fileDescriptor, F_NOCACHE, 1)
        _ = Darwin.fcntl(handle.fileDescriptor, F_RDAHEAD, 0)
        let prefixLen = min(Int(size), 65_536)
        guard prefixLen >= FixedRecordExpertPackHeader.fixedPrefixBytes,
              let headData = try? handle.read(upToCount: prefixLen) else {
            try? handle.close()
            return nil
        }
        if let fixedHeader = try? FixedRecordExpertPackHeader.decodeHeader(from: headData, fileSize: size),
           let mapped = Self.buildFixedTargets(header: fixedHeader, groups: groups, layouts: layouts) {
            guard Self.spotCheckFixed(handle: handle, header: fixedHeader, groups: groups, layouts: layouts, sourceFiles: sourceFiles) else {
                try? handle.close()
                return nil
            }
            self.url = url
            self.handle = handle
            self.format = .fixed(fixedHeader)
            self.targetsByGroup = mapped
            return
        }
        if let strxHeader = try? StrxPackHeader.decode(from: headData, fileSize: size),
           Self.verifyStrxSourceSize(strxHeader, sourceFiles: sourceFiles),
           let mapped = Self.buildStrxTargets(header: strxHeader, groups: groups, layouts: layouts),
           Self.spotCheckStrx(handle: handle, header: strxHeader, groups: groups, layouts: layouts, sourceFiles: sourceFiles) {
            self.url = url
            self.handle = handle
            self.format = .strx(strxHeader)
            self.targetsByGroup = mapped
            return
        }
        try? handle.close()
        return nil
    }

    func payloadBytes(forGroup group: Int) -> Int {
        switch format {
        case .fixed(let h):
            return h.payloadBytesPerRecord
        case .strx(let s):
            guard group >= 0, group < s.layers.count else { return 0 }
            return Int(s.layers[group].expertBytes)
        }
    }

    func payloadRange(layer: Int, expert: Int) -> Range<Int64>? {
        switch format {
        case .fixed(let h):
            return h.payloadRange(layer: layer, expert: expert)
        case .strx(let s):
            return s.expertRange(layer: layer, expert: expert)
        }
    }
}

extension ContiguousExpertPack {
    private static func buildFixedTargets(
        header: FixedRecordExpertPackHeader,
        groups: [LayerState],
        layouts: [ExpertLayout]
    ) -> [Int: [PackFieldTarget]]? {
        guard header.layerCount == groups.count else { return nil }
        var mapped: [Int: [PackFieldTarget]] = [:]
        for (layerIdx, group) in groups.enumerated() {
            guard layouts[group.entry].numExperts == header.expertsPerLayer else { return nil }
            let items = ExpertPackWriter.fieldMapping(for: group, layouts: layouts)
            var targets: [PackFieldTarget] = []
            for item in items {
                guard let desc = header.field(for: item.kind),
                      let bufIdx = bufferIndex(for: item.kind, layout: layouts[item.module]),
                      desc.byteCount == item.tensor.expertBytes else {
                    return nil
                }
                targets.append(PackFieldTarget(field: desc, module: item.module, bufferIndex: bufIdx))
            }
            mapped[layerIdx] = targets
        }
        return mapped
    }

    private static func buildStrxTargets(
        header: StrxPackHeader,
        groups: [LayerState],
        layouts: [ExpertLayout]
    ) -> [Int: [PackFieldTarget]]? {
        guard header.layerCount == groups.count else { return nil }
        var mapped: [Int: [PackFieldTarget]] = [:]
        for (layerIdx, group) in groups.enumerated() {
            guard layouts[group.entry].numExperts == header.expertsPerLayer else { return nil }
            let sizes = ExpertPackWriter.layerSliceSizes(group: group, layouts: layouts)
            let entry = header.layers[layerIdx]
            guard entry.gateBytes == sizes.gate, entry.upBytes == sizes.up, entry.downBytes == sizes.down else {
                return nil
            }
            let items = ExpertPackWriter.fieldMapping(for: group, layouts: layouts)
            var targets: [PackFieldTarget] = []
            var offset = 0
            for item in items {
                guard let bufIdx = bufferIndex(for: item.kind, layout: layouts[item.module]) else { return nil }
                let desc = FixedRecordFieldDescriptor(kind: item.kind, byteOffset: offset, byteCount: item.tensor.expertBytes)
                targets.append(PackFieldTarget(field: desc, module: item.module, bufferIndex: bufIdx))
                offset += item.tensor.expertBytes
            }
            mapped[layerIdx] = targets
        }
        return mapped
    }

    private static func verifyStrxSourceSize(_ header: StrxPackHeader, sourceFiles: [FileHandle]) -> Bool {
        guard !sourceFiles.isEmpty, header.sourceTotalBytes > 0 else { return true }
        var total: UInt64 = 0
        for file in sourceFiles {
            var st = Darwin.stat()
            guard Darwin.fstat(file.fileDescriptor, &st) == 0 else { return false }
            total += UInt64(max(0, st.st_size))
        }
        return total == header.sourceTotalBytes
    }

    private static func spotCheckFixed(
        handle: FileHandle,
        header: FixedRecordExpertPackHeader,
        groups: [LayerState],
        layouts: [ExpertLayout],
        sourceFiles: [FileHandle]
    ) -> Bool {
        guard !sourceFiles.isEmpty, !groups.isEmpty, header.expertsPerLayer > 0 else { return true }
        let checkPairs = [(0, 0), (groups.count - 1, header.expertsPerLayer - 1)]
        for (layerIdx, expertIdx) in checkPairs {
            guard let range = header.payloadRange(layer: layerIdx, expert: expertIdx) else { return false }
            let count = Int(range.upperBound - range.lowerBound)
            var packBuf = [UInt8](repeating: 0, count: count)
            let readPack = packBuf.withUnsafeMutableBytes { ExpertReader.pread(handle.fileDescriptor, into: $0, at: range.lowerBound) }
            guard readPack == count else { return false }
            let items = ExpertPackWriter.fieldMapping(for: groups[layerIdx], layouts: layouts)
            for item in items {
                guard let desc = header.field(for: item.kind) else { return false }
                let loc = item.tensor.location(expert: expertIdx)
                guard loc.file >= 0, loc.file < sourceFiles.count else { return false }
                var srcBuf = [UInt8](repeating: 0, count: desc.byteCount)
                let readSrc = srcBuf.withUnsafeMutableBytes { ExpertReader.pread(sourceFiles[loc.file].fileDescriptor, into: $0, at: loc.offset) }
                guard readSrc == desc.byteCount else { return false }
                let slice = Array(packBuf[desc.byteOffset ..< desc.byteOffset + desc.byteCount])
                if slice != srcBuf { return false }
            }
        }
        return true
    }

    private static func spotCheckStrx(
        handle: FileHandle,
        header: StrxPackHeader,
        groups: [LayerState],
        layouts: [ExpertLayout],
        sourceFiles: [FileHandle]
    ) -> Bool {
        guard !sourceFiles.isEmpty, !groups.isEmpty, header.expertsPerLayer > 0 else { return true }
        let checkPairs = [(0, 0), (groups.count - 1, header.expertsPerLayer - 1)]
        for (layerIdx, expertIdx) in checkPairs {
            guard let range = header.expertRange(layer: layerIdx, expert: expertIdx) else { return false }
            let count = Int(range.upperBound - range.lowerBound)
            var packBuf = [UInt8](repeating: 0, count: count)
            let readPack = packBuf.withUnsafeMutableBytes { ExpertReader.pread(handle.fileDescriptor, into: $0, at: range.lowerBound) }
            guard readPack == count else { return false }
            let items = ExpertPackWriter.fieldMapping(for: groups[layerIdx], layouts: layouts)
            var cursor = 0
            for item in items {
                let bytes = item.tensor.expertBytes
                let loc = item.tensor.location(expert: expertIdx)
                guard loc.file >= 0, loc.file < sourceFiles.count else { return false }
                var srcBuf = [UInt8](repeating: 0, count: bytes)
                let readSrc = srcBuf.withUnsafeMutableBytes { ExpertReader.pread(sourceFiles[loc.file].fileDescriptor, into: $0, at: loc.offset) }
                guard readSrc == bytes else { return false }
                if Array(packBuf[cursor ..< cursor + bytes]) != srcBuf { return false }
                cursor += bytes
            }
        }
        return true
    }

    private static func bufferIndex(for kind: FixedRecordFieldDescriptor.Kind, layout: ExpertLayout) -> Int? {
        switch kind {
        case .gateWeight, .upWeight, .downWeight:
            return 0
        case .gateScales, .upScales, .downScales:
            return layout.scales != nil ? 1 : nil
        case .gateBiases, .upBiases, .downBiases:
            guard layout.biases != nil else { return nil }
            return layout.scales != nil ? 2 : 1
        }
    }
}

extension ContiguousExpertPack {
    private static func locatePackFile(in directory: URL) -> URL? {
        let preferred = directory.appending(component: ExpertPackWriter.defaultFilename)
        if FileManager.default.fileExists(atPath: preferred.path) { return preferred }
        let items = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "experts" }.sorted { $0.lastPathComponent < $1.lastPathComponent }.first
    }
}

struct DirectPackBatchSpec {
    let group: Int
    let experts: [Int]
    let slotsByModule: [Int: [Int]]
    let targets: [PackFieldTarget]
}

final class PackPrefetchFlight {
    let group: Int
    let payloadBytes: Int
    let experts: [Int]
    let slotsByModule: [Int: [Int]]
    private let buffer: UnsafeMutableRawPointer?
    private var inFlight: ExpertReader.InFlight?
    private let targets: [PackFieldTarget]
    private let validRecords: [Bool]
    private var directMetalFlight: MetalIOBatchFlight?

    init(
        pack: ContiguousExpertPack,
        group: Int,
        experts: [Int],
        slotsByModule: [Int: [Int]],
        targets: [PackFieldTarget]
    ) {
        self.group = group
        self.payloadBytes = pack.payloadBytes(forGroup: group)
        self.experts = experts
        self.slotsByModule = slotsByModule
        self.targets = targets
        let total = max(1, experts.count * payloadBytes)
        let aligned = SlotBuffer.padded(total)
        let ptr = UnsafeMutableRawPointer.allocate(byteCount: aligned, alignment: SlotBuffer.page)
        self.buffer = ptr
        var reqs: [ExpertReader.Request] = []
        reqs.reserveCapacity(experts.count)
        var valid = [Bool](repeating: false, count: experts.count)
        let fd = pack.handle.fileDescriptor
        for (idx, expert) in experts.enumerated() {
            let needsSlot = targets.contains { target in
                guard let slotList = slotsByModule[target.module], idx < slotList.count else { return false }
                return slotList[idx] >= 0
            }
            guard needsSlot, let range = pack.payloadRange(layer: group, expert: expert) else { continue }
            valid[idx] = true
            reqs.append(ExpertReader.Request(
                descriptor: fd,
                offset: range.lowerBound,
                destination: ptr + idx * payloadBytes,
                count: payloadBytes,
                fileURL: pack.url
            ))
        }
        self.validRecords = valid
        self.directMetalFlight = nil
        self.inFlight = reqs.isEmpty ? nil : ExpertReader.InFlight(reqs)
    }

    init(
        pack: ContiguousExpertPack,
        spec: DirectPackBatchSpec,
        directModules: borrowing UniqueArray<ModuleSlots>,
        batchMode: MetalIOBatchMode
    ) {
        self.group = spec.group
        self.payloadBytes = pack.payloadBytes(forGroup: spec.group)
        self.experts = spec.experts
        self.slotsByModule = spec.slotsByModule
        self.targets = spec.targets
        var directReqs: [ExpertReader.Request] = []
        let fd = pack.handle.fileDescriptor
        for (idx, expert) in spec.experts.enumerated() {
            guard let range = pack.payloadRange(layer: spec.group, expert: expert) else { continue }
            for target in spec.targets {
                guard let slotList = spec.slotsByModule[target.module], idx < slotList.count else { continue }
                let slot = slotList[idx]
                guard slot >= 0, target.bufferIndex < directModules[target.module].buffers.count else { continue }
                let dst = directModules[target.module].buffers[target.bufferIndex].destination(slot: slot)
                directReqs.append(ExpertReader.Request(
                    descriptor: fd,
                    offset: range.lowerBound + Int64(target.field.byteOffset),
                    destination: dst,
                    count: target.field.byteCount,
                    fileURL: pack.url
                ))
            }
        }
        if let flight = MetalIOBatchQueue.shared.submitAsync(directReqs, mode: batchMode) {
            self.buffer = nil
            self.validRecords = []
            self.inFlight = nil
            self.directMetalFlight = flight
            return
        }
        self.buffer = nil
        self.validRecords = []
        self.directMetalFlight = nil
        self.inFlight = directReqs.isEmpty ? nil : ExpertReader.InFlight(directReqs)
    }

    func finish(into modules: inout UniqueArray<ModuleSlots>, layouts: [ExpertLayout]) -> ByteCount {
        if let directMetalFlight {
            self.directMetalFlight = nil
            do {
                try directMetalFlight.waitAndVerify()
            } catch {
                preconditionFailure("pack prefetch Metal IO failed: \(error.localizedDescription)")
            }
            for target in targets {
                guard let slotList = slotsByModule[target.module],
                      let expertScales = modules[target.module].expertGlobalScales
                else { continue }
                for (idx, expert) in experts.enumerated() where idx < slotList.count {
                    let slot = slotList[idx]
                    if slot >= 0, slot < modules[target.module].slotGlobalScales.count {
                        modules[target.module].slotGlobalScales[slot] = expertScales[expert]
                    }
                }
            }
            return ByteCount(directMetalFlight.byteCount)
        }
        guard let active = inFlight.take() else { return .zero }
        active.finish()
        guard let buffer else { return .zero }
        var copied: Int64 = 0
        for (idx, expert) in experts.enumerated() {
            guard validRecords[idx] else { continue }
            let recordBase = buffer + idx * payloadBytes
            for target in targets {
                guard let slotList = slotsByModule[target.module],
                      idx < slotList.count else { continue }
                let slot = slotList[idx]
                guard slot >= 0 else { continue }
                let src = UnsafeRawPointer(recordBase + target.field.byteOffset)
                modules[target.module].copyFromPack(
                    bufferIndex: target.bufferIndex,
                    slot: slot,
                    expert: expert,
                    source: src,
                    byteCount: target.field.byteCount
                )
                copied += Int64(target.field.byteCount)
            }
        }
        return ByteCount(copied)
    }

    deinit {
        directMetalFlight?.cancel()
        inFlight.take()?.finish()
        buffer?.deallocate()
    }
}

extension ModuleSlots {
    mutating func wireSlots(budgetBytes: Int) -> Int {
        var remaining = max(0, budgetBytes)
        var lockedTotal = 0
        for index in 0 ..< buffers.count {
            guard remaining > 0 else { break }
            let locked = buffers[index].lockMemory(bytes: remaining)
            lockedTotal += locked
            remaining -= locked
        }
        return lockedTotal
    }

    mutating func copyFromPack(
        bufferIndex: Int,
        slot: Int,
        expert: Int,
        source: UnsafeRawPointer,
        byteCount: Int
    ) {
        guard slot >= 0 else { return }
        if let expertGlobalScales, slot < slotGlobalScales.count {
            slotGlobalScales[slot] = expertGlobalScales[expert]
        }
        guard bufferIndex < buffers.count else { return }
        buffers[bufferIndex].destination(slot: slot).copyMemory(from: source, byteCount: byteCount)
    }
}

extension ExpertStore {
    func attachExpertPack(in directory: URL) -> Bool {
        guard let pack = ContiguousExpertPack(directory: directory, groups: groups, layouts: layouts, sourceFiles: files) else {
            return false
        }
        packSource = pack
        return true
    }

    func applyWiredArenaIfEligible(host: ExpertArenaHost, wireArena: Bool) {
        guard wireArena, host.totalRAMBytes >= ExpertArenaPlanner.tier64GB,
              let perSlot = groupSlotBytes(), perSlot > .zero else {
            wiredBytes = .zero
            return
        }
        let nonArena = budgetPlan?.footprint.fixedFootprintBytes ?? .zero
        let rlimit = Self.currentMemlockLimit()
        let arena = WiredArenaPlan.Arena(
            arenaBytes: slotBytes,
            nonArenaBytes: nonArena,
            bytesPerExpertSlot: perSlot
        )
        let planHost = WiredArenaPlan.Host(arenaHost: host, rlimitMemlockBytes: rlimit)
        guard let plan = try? WiredArenaPlan.evaluateWiring(host: planHost, arena: arena),
              plan.status == .enabled || plan.status == .capped,
              plan.wiredBytes > .zero else {
            wiredBytes = .zero
            return
        }
        var remaining = Int(min(Int64(Int.max), plan.wiredBytes.rawValue))
        var totalLocked = 0
        for index in 0 ..< modules.count {
            guard remaining > 0 else { break }
            let locked = modules[index].wireSlots(budgetBytes: remaining)
            totalLocked += locked
            remaining -= locked
        }
        wiredBytes = ByteCount(Int64(totalLocked))
    }

    private func groupSlotBytes() -> ByteCount? {
        let perExpert = layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes }
        return perExpert > .zero ? perExpert : nil
    }

    private static func currentMemlockLimit() -> ByteCount? {
        var lim = rlimit()
        guard Darwin.getrlimit(RLIMIT_MEMLOCK, &lim) == 0 else { return nil }
        if lim.rlim_cur == rlim_t.max { return nil }
        return ByteCount(Int64(min(lim.rlim_cur, UInt64(Int64.max))))
    }

    func loadDemandFromPack(group: Int, loadsByModule: [(module: Int, loads: [ExpertSlotTable.Load])]) -> Bool {
        guard let pack = packSource, let targets = pack.targetsByGroup[group] else { return false }
        var orderedExperts: [Int] = []
        var seen: Set<Int> = []
        var slotMap: [Int: [Int: Int]] = [:]
        for entry in loadsByModule {
            for load in entry.loads {
                if seen.insert(load.expert).inserted { orderedExperts.append(load.expert) }
                slotMap[entry.module, default: [:]][load.expert] = load.slot
            }
        }
        guard !orderedExperts.isEmpty else { return true }
        var perModuleSlots: [Int: [Int]] = [:]
        for entry in loadsByModule {
            perModuleSlots[entry.module] = orderedExperts.map { slotMap[entry.module]?[$0] ?? -1 }
        }
        let flight = PackPrefetchFlight(
            pack: pack,
            group: group,
            experts: orderedExperts,
            slotsByModule: perModuleSlots,
            targets: targets
        )
        issuedPackRequests += orderedExperts.count
        let readBytes = flight.finish(into: &modules, layouts: layouts)
        stats.bytesRead += readBytes
        stats.reqBytesExposed += readBytes
        return true
    }

    func startPackPrefetch(group: Int, experts: [Int], aheadByModule: [(module: Int, loads: [ExpertSlotTable.Load])]) -> Bool {
        guard let pack = packSource, let targets = pack.targetsByGroup[group] else { return false }
        var slotMap: [Int: [Int: Int]] = [:]
        var uniqueExperts: [Int] = []
        var seen: Set<Int> = []
        for entry in aheadByModule {
            for load in entry.loads {
                if seen.insert(load.expert).inserted { uniqueExperts.append(load.expert) }
                slotMap[entry.module, default: [:]][load.expert] = load.slot
            }
        }
        guard !uniqueExperts.isEmpty else { return true }
        var perModuleSlots: [Int: [Int]] = [:]
        for entry in aheadByModule {
            perModuleSlots[entry.module] = uniqueExperts.map { slotMap[entry.module]?[$0] ?? -1 }
        }
        issuedPackRequests += uniqueExperts.count
        groups[group].packFlight = PackPrefetchFlight(
            pack: pack,
            group: group,
            experts: uniqueExperts,
            slotsByModule: perModuleSlots,
            targets: targets
        )
        return true
    }
}
