import Foundation

public enum TensorLeanError: Error, Sendable, Equatable {
    case emptyOrInvalidShape
    case invalidElementByteSize
    case incompatibleReshape(fromElements: Int64, toElements: Int64)
    case nonContiguousZeroCopyReshape
    case axisOutOfBounds(Int)
    case sliceOutOfBounds
    case byteOffsetOverflow
    case invalidLifetimeInterval
}

public struct TensorViewDescriptor: Sendable, Equatable {
    public let shape: [Int]
    public let strides: [Int64]
    public let byteOffset: Int64
    public let elementByteSize: Int64

    public init(
        shape: [Int],
        strides: [Int64],
        byteOffset: Int64 = 0,
        elementByteSize: Int64 = 4
    ) throws(TensorLeanError) {
        guard !shape.isEmpty, shape.count == strides.count, shape.allSatisfy({ $0 > 0 }) else {
            throw .emptyOrInvalidShape
        }
        guard elementByteSize > 0 else { throw .invalidElementByteSize }
        guard byteOffset >= 0 else { throw .byteOffsetOverflow }
        self.shape = shape
        self.strides = strides
        self.byteOffset = byteOffset
        self.elementByteSize = elementByteSize
    }

    public static func contiguous(
        shape: [Int],
        elementByteSize: Int64 = 4,
        byteOffset: Int64 = 0
    ) throws(TensorLeanError) -> TensorViewDescriptor {
        guard !shape.isEmpty, shape.allSatisfy({ $0 > 0 }) else { throw .emptyOrInvalidShape }
        guard elementByteSize > 0 else { throw .invalidElementByteSize }
        var strides = Array(repeating: Int64(1), count: shape.count)
        var running: Int64 = 1
        for index in stride(from: shape.count - 1, through: 0, by: -1) {
            strides[index] = running
            let (next, overflow) = running.multipliedReportingOverflow(by: Int64(shape[index]))
            if overflow { throw .byteOffsetOverflow }
            running = next
        }
        return try TensorViewDescriptor(
            shape: shape,
            strides: strides,
            byteOffset: byteOffset,
            elementByteSize: elementByteSize
        )
    }

    public var isContiguous: Bool {
        var expected: Int64 = 1
        for index in stride(from: shape.count - 1, through: 0, by: -1) {
            if shape[index] > 1, strides[index] != expected {
                return false
            }
            let (next, overflow) = expected.multipliedReportingOverflow(by: Int64(shape[index]))
            if overflow { return false }
            expected = next
        }
        return true
    }

    public var elementCount: Int64 {
        var count: Int64 = 1
        for dim in shape {
            let (next, overflow) = count.multipliedReportingOverflow(by: Int64(dim))
            if overflow { return Int64.max }
            count = next
        }
        return count
    }

    public func transposed(_ axisA: Int, _ axisB: Int) throws(TensorLeanError) -> TensorViewDescriptor {
        guard axisA >= 0, axisA < shape.count else { throw .axisOutOfBounds(axisA) }
        guard axisB >= 0, axisB < shape.count else { throw .axisOutOfBounds(axisB) }
        var newShape = shape
        var newStrides = strides
        newShape.swapAt(axisA, axisB)
        newStrides.swapAt(axisA, axisB)
        return try TensorViewDescriptor(
            shape: newShape,
            strides: newStrides,
            byteOffset: byteOffset,
            elementByteSize: elementByteSize
        )
    }

    public func sliced(axis: Int, range: Range<Int>) throws(TensorLeanError) -> TensorViewDescriptor {
        guard axis >= 0, axis < shape.count else { throw .axisOutOfBounds(axis) }
        guard range.lowerBound >= 0, range.upperBound <= shape[axis], !range.isEmpty else {
            throw .sliceOutOfBounds
        }
        let (elemDelta, ov1) = Int64(range.lowerBound).multipliedReportingOverflow(by: strides[axis])
        if ov1 { throw .byteOffsetOverflow }
        let (byteDelta, ov2) = elemDelta.multipliedReportingOverflow(by: elementByteSize)
        if ov2 { throw .byteOffsetOverflow }
        let (newOffset, ov3) = byteOffset.addingReportingOverflow(byteDelta)
        if ov3 || newOffset < 0 { throw .byteOffsetOverflow }
        var newShape = shape
        newShape[axis] = range.count
        return try TensorViewDescriptor(
            shape: newShape,
            strides: strides,
            byteOffset: newOffset,
            elementByteSize: elementByteSize
        )
    }

    public func zeroCopyReshaped(to newShape: [Int]) throws(TensorLeanError) -> TensorViewDescriptor {
        guard !newShape.isEmpty, newShape.allSatisfy({ $0 > 0 }) else { throw .emptyOrInvalidShape }
        guard isContiguous else { throw .nonContiguousZeroCopyReshape }
        var targetCount: Int64 = 1
        for dim in newShape {
            let (next, overflow) = targetCount.multipliedReportingOverflow(by: Int64(dim))
            if overflow { throw .byteOffsetOverflow }
            targetCount = next
        }
        let currentCount = elementCount
        guard currentCount == targetCount else {
            throw .incompatibleReshape(fromElements: currentCount, toElements: targetCount)
        }
        return try TensorViewDescriptor.contiguous(
            shape: newShape,
            elementByteSize: elementByteSize,
            byteOffset: byteOffset
        )
    }
}

public struct TensorAllocationSpec: Sendable, Equatable {
    public let id: String
    public let byteSize: Int64
    public let startStep: Int
    public let endStep: Int

    public init(id: String, byteSize: Int64, startStep: Int, endStep: Int) throws(TensorLeanError) {
        guard byteSize > 0 else { throw .invalidElementByteSize }
        guard startStep >= 0, endStep >= startStep else { throw .invalidLifetimeInterval }
        self.id = id
        self.byteSize = byteSize
        self.startStep = startStep
        self.endStep = endStep
    }
}

public struct TensorArenaPlan: Sendable, Equatable {
    public let offsetsByID: [String: Int64]
    public let peakBytes: Int64
    public let naiveTotalBytes: Int64

    public init(offsetsByID: [String: Int64], peakBytes: Int64, naiveTotalBytes: Int64) {
        self.offsetsByID = offsetsByID
        self.peakBytes = peakBytes
        self.naiveTotalBytes = naiveTotalBytes
    }
}

public struct TensorKernelContract: Sendable, Equatable {
    public let totalElements: Int64
    public let uses64BitByteOffsets: Bool
    public let hasBarrierAfterSharedWrite: Bool
    public let guardsAllNegInfSoftmaxRow: Bool

    public init(
        totalElements: Int64,
        uses64BitByteOffsets: Bool,
        hasBarrierAfterSharedWrite: Bool,
        guardsAllNegInfSoftmaxRow: Bool
    ) {
        self.totalElements = totalElements
        self.uses64BitByteOffsets = uses64BitByteOffsets
        self.hasBarrierAfterSharedWrite = hasBarrierAfterSharedWrite
        self.guardsAllNegInfSoftmaxRow = guardsAllNegInfSoftmaxRow
    }
}

public enum TensorKernelViolation: Sendable, Equatable {
    case nonPositiveElementCount
    case index32BitOverflowRisk
    case missingSharedMemoryBarrier
    case unguardedNegInfLogSoftmax
}

public enum TensorLeanMemoryPlanner {
    public static func planArena(
        allocations: [TensorAllocationSpec],
        alignment: Int64 = 256
    ) -> TensorArenaPlan {
        let align = max(1, alignment)
        let sorted = allocations.sorted { lhs, rhs in
            if lhs.startStep != rhs.startStep { return lhs.startStep < rhs.startStep }
            if lhs.byteSize != rhs.byteSize { return lhs.byteSize > rhs.byteSize }
            return lhs.id < rhs.id
        }
        var active: [(endStep: Int, offset: Int64, size: Int64)] = []
        var offsets: [String: Int64] = [:]
        var peak: Int64 = 0
        var naiveTotal: Int64 = 0
        for alloc in sorted {
            let alignedSize = ((alloc.byteSize + align - 1) / align) * align
            naiveTotal += alignedSize
            active.removeAll { $0.endStep < alloc.startStep }
            let offset = firstFitOffset(active: active, size: alignedSize, align: align)
            offsets[alloc.id] = offset
            active.append((alloc.endStep, offset, alignedSize))
            peak = max(peak, offset + alignedSize)
        }
        return TensorArenaPlan(offsetsByID: offsets, peakBytes: peak, naiveTotalBytes: naiveTotal)
    }

    public static func auditKernelContract(_ contract: TensorKernelContract) -> [TensorKernelViolation] {
        var violations: [TensorKernelViolation] = []
        if contract.totalElements <= 0 {
            violations.append(.nonPositiveElementCount)
        }
        if contract.totalElements > Int64(Int32.max), !contract.uses64BitByteOffsets {
            violations.append(.index32BitOverflowRisk)
        }
        if !contract.hasBarrierAfterSharedWrite {
            violations.append(.missingSharedMemoryBarrier)
        }
        if !contract.guardsAllNegInfSoftmaxRow {
            violations.append(.unguardedNegInfLogSoftmax)
        }
        return violations
    }

    private static func firstFitOffset(
        active: [(endStep: Int, offset: Int64, size: Int64)],
        size: Int64,
        align: Int64
    ) -> Int64 {
        let ordered = active.sorted { $0.offset < $1.offset }
        var candidate: Int64 = 0
        for slot in ordered {
            if candidate + size <= slot.offset {
                return candidate
            }
            let end = slot.offset + slot.size
            if end > candidate {
                candidate = ((end + align - 1) / align) * align
            }
        }
        return candidate
    }
}
