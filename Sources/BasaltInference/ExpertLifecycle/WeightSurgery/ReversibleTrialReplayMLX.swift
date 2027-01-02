import BasaltCore
import Foundation
import MLX
import MLXNN

public enum ReversibleTrialReplayError: Error, Sendable, Equatable {
    case emptyTargetPaths
    case duplicateParameterPath(path: String)
    case missingParameter(path: String)
    case shapeMismatch(path: String, expected: [Int], actual: [Int])
    case invalidSnapshot(path: String)
    case nonFiniteWeight(path: String)
    case projectionFailed(path: String, details: String)
    case updateFailed(details: String)
    case restorationDriftDetected(path: String, maxAbsDelta: Double, bitwiseEqual: Bool)
}

public struct TensorBaselineEntry: Sendable, Equatable {
    public let path: String
    public let shape: [Int]
    public let dtype: DType
    public let bytes: Data

    public init(path: String, shape: [Int], dtype: DType, bytes: Data) throws(ReversibleTrialReplayError) {
        var count = dtype.size
        for axis in shape {
            guard axis >= 0, axis <= Int32.max else { throw .invalidSnapshot(path: path) }
            let (next, overflow) = count.multipliedReportingOverflow(by: max(1, axis))
            guard !overflow else { throw .invalidSnapshot(path: path) }
            count = next
        }
        let expected = shape.contains(0) ? 0 : count
        guard expected == bytes.count else { throw .invalidSnapshot(path: path) }
        self.path = path
        self.shape = shape
        self.dtype = dtype
        self.bytes = bytes
    }

    public func materializeArray() -> MLXArray {
        if dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                let arr = bytes.isEmpty ? MLXArray.zeros(shape, dtype: .float64) : MLXArray(bytes, shape, dtype: .float64)
                eval(arr)
                return MLX.stopGradient(arr)
            }
        }
        if bytes.isEmpty {
            return MLX.stopGradient(MLXArray.zeros(shape, dtype: dtype))
        }
        return MLX.stopGradient(MLXArray(bytes, shape, dtype: dtype))
    }
}

public struct BaselineWeightSnapshot: Sendable, Equatable {
    public let entries: [TensorBaselineEntry]

    public init(entries: [TensorBaselineEntry]) {
        self.entries = entries
    }

    public var paths: [String] {
        entries.map(\.path)
    }

    public var totalBytes: Int {
        Int(clamping: entries.reduce(Int128.zero) { $0 + Int128($1.bytes.count) })
    }

    public func entry(for path: String) -> TensorBaselineEntry? {
        entries.first { $0.path == path }
    }
}

public struct TensorRestoreCheck: Sendable, Equatable {
    public let path: String
    public let maxAbsDelta: Double
    public let bitwiseEqual: Bool
    public let shapeMatches: Bool
    public let dtypeMatches: Bool

    public var isExact: Bool {
        shapeMatches && dtypeMatches && bitwiseEqual && maxAbsDelta == 0.0
    }
}

public struct BaselineRestoreVerification: Sendable, Equatable {
    public let checks: [TensorRestoreCheck]
    public let maxAbsDelta: Double
    public let allExact: Bool
}

public enum TrialWeightMutation {
    case additiveDelta(MLXArray)
    case replacement(MLXArray)
    case multiRankProjection(
        basis: MLXArray,
        alpha: Float = 1.0,
        side: AblationSide = .write,
        preserveRowNorms: Bool = true
    )
}

public struct TrialWeightPatch {
    public let path: String
    public let mutation: TrialWeightMutation

    public init(path: String, mutation: TrialWeightMutation) {
        self.path = path
        self.mutation = mutation
    }
}

public struct ReversibleTrialOutcome<Output> {
    public let trialIndex: Int
    public let result: Result<Output, any Error>
    public let baselineBeforeTrial: BaselineRestoreVerification
    public let baselineAfterTrial: BaselineRestoreVerification
}

public struct ReversibleTrialBatchReport<Output> {
    public let snapshot: BaselineWeightSnapshot
    public let outcomes: [ReversibleTrialOutcome<Output>]
    public let finalVerification: BaselineRestoreVerification
}

public enum ReversibleTrialReplayMLX {
    public static func captureSnapshot(
        of module: Module,
        paths: [String]
    ) throws(ReversibleTrialReplayError) -> BaselineWeightSnapshot {
        try validatePaths(paths)
        let flat = Dictionary(module.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var entries: [TensorBaselineEntry] = []
        entries.reserveCapacity(paths.count)
        for path in paths {
            guard let array = flat[path] else {
                throw .missingParameter(path: path)
            }
            eval(array)
            entries.append(
                try TensorBaselineEntry(
                    path: path,
                    shape: array.shape,
                    dtype: array.dtype,
                    bytes: array.asData(access: .copy).data
                )
            )
        }
        return BaselineWeightSnapshot(entries: entries)
    }

    public static func restore(
        snapshot: BaselineWeightSnapshot,
        into module: Module
    ) throws(ReversibleTrialReplayError) {
        try validatePaths(snapshot.paths)
        let flat = Dictionary(module.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        for entry in snapshot.entries {
            guard let target = flat[entry.path] else { throw .missingParameter(path: entry.path) }
            guard target.shape == entry.shape else {
                throw .shapeMismatch(path: entry.path, expected: target.shape, actual: entry.shape)
            }
            guard target.dtype == entry.dtype else { throw .invalidSnapshot(path: entry.path) }
        }
        let pairs = snapshot.entries.map { ($0.path, $0.materializeArray()) }
        eval(pairs.map(\.1))
        try applyUpdates(pairs, to: module)
    }

    public static func verifyExactBaselineRestored(
        of module: Module,
        against snapshot: BaselineWeightSnapshot
    ) throws(ReversibleTrialReplayError) -> BaselineRestoreVerification {
        try validatePaths(snapshot.paths)
        let flat = Dictionary(module.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var checks: [TensorRestoreCheck] = []
        checks.reserveCapacity(snapshot.entries.count)
        var maxDelta = 0.0
        var allExact = true
        for entry in snapshot.entries {
            guard let current = flat[entry.path] else {
                throw .missingParameter(path: entry.path)
            }
            let check = verifySingleEntry(current: current, entry: entry)
            checks.append(check)
            if check.maxAbsDelta.isNaN || check.maxAbsDelta > maxDelta {
                maxDelta = check.maxAbsDelta
            }
            if !check.isExact { allExact = false }
        }
        return BaselineRestoreVerification(checks: checks, maxAbsDelta: maxDelta, allExact: allExact)
    }

    @discardableResult
    public static func assertExactBaselineRestored(
        of module: Module,
        against snapshot: BaselineWeightSnapshot
    ) throws(ReversibleTrialReplayError) -> BaselineRestoreVerification {
        let verification = try verifyExactBaselineRestored(of: module, against: snapshot)
        for check in verification.checks where !check.isExact {
            throw .restorationDriftDetected(
                path: check.path,
                maxAbsDelta: check.maxAbsDelta,
                bitwiseEqual: check.bitwiseEqual
            )
        }
        return verification
    }
}

extension ReversibleTrialReplayMLX {
    public static func runTrial<Output>(
        on module: Module,
        patches: [TrialWeightPatch],
        snapshot: BaselineWeightSnapshot? = nil,
        evaluate: (Module) throws -> Output
    ) throws -> Output {
        try validatePaths(patches.map(\.path))
        let baseline = try resolveBaselineSnapshot(for: module, patches: patches, existing: snapshot)
        let candidates = try materializeCandidates(patches: patches, baseline: baseline)
        var restoreFailure: ReversibleTrialReplayError?
        let outcome: Result<Output, any Error>
        do {
            defer {
                do {
                    try restore(snapshot: baseline, into: module)
                    _ = try assertExactBaselineRestored(of: module, against: baseline)
                } catch {
                    restoreFailure = error
                }
            }
            try applyUpdates(candidates, to: module)
            outcome = .success(try evaluate(module))
        } catch {
            outcome = .failure(error)
        }
        if let restoreFailure {
            throw restoreFailure
        }
        switch outcome {
        case .success(let value):
            return value
        case .failure(let error):
            throw error
        }
    }

    public static func runTrials<Output>(
        on module: Module,
        trials: [[TrialWeightPatch]],
        evaluate: (Int, Module) throws -> Output
    ) throws(ReversibleTrialReplayError) -> ReversibleTrialBatchReport<Output> {
        let allPaths = try collectOrderedTargetPaths(from: trials)
        let snapshot = try captureSnapshot(of: module, paths: allPaths)
        var outcomes: [ReversibleTrialOutcome<Output>] = []
        outcomes.reserveCapacity(trials.count)
        for (index, patches) in trials.enumerated() {
            let before = try assertExactBaselineRestored(of: module, against: snapshot)
            let trialResult: Result<Output, any Error>
            do {
                let value = try runTrial(on: module, patches: patches, snapshot: snapshot) { mod in
                    try evaluate(index, mod)
                }
                trialResult = .success(value)
            } catch let replayError as ReversibleTrialReplayError where isFatalRestoreError(replayError) {
                throw replayError
            } catch {
                trialResult = .failure(error)
            }
            let after = try assertExactBaselineRestored(of: module, against: snapshot)
            outcomes.append(
                ReversibleTrialOutcome(
                    trialIndex: index,
                    result: trialResult,
                    baselineBeforeTrial: before,
                    baselineAfterTrial: after
                )
            )
        }
        let finalCheck = try assertExactBaselineRestored(of: module, against: snapshot)
        return ReversibleTrialBatchReport(snapshot: snapshot, outcomes: outcomes, finalVerification: finalCheck)
    }

    private static func resolveBaselineSnapshot(
        for module: Module,
        patches: [TrialWeightPatch],
        existing: BaselineWeightSnapshot?
    ) throws(ReversibleTrialReplayError) -> BaselineWeightSnapshot {
        guard let existing else {
            return try captureSnapshot(of: module, paths: patches.map(\.path))
        }
        for patch in patches where existing.entry(for: patch.path) == nil {
            throw .missingParameter(path: patch.path)
        }
        _ = try assertExactBaselineRestored(of: module, against: existing)
        return existing
    }
}

extension ReversibleTrialReplayMLX {
    private static func validatePaths(_ paths: [String]) throws(ReversibleTrialReplayError) {
        guard !paths.isEmpty else { throw .emptyTargetPaths }
        var seen = Set<String>()
        for path in paths {
            guard seen.insert(path).inserted else {
                throw .duplicateParameterPath(path: path)
            }
        }
    }

    private static func collectOrderedTargetPaths(
        from trials: [[TrialWeightPatch]]
    ) throws(ReversibleTrialReplayError) -> [String] {
        var ordered: [String] = []
        var seen = Set<String>()
        for patches in trials {
            try validatePaths(patches.map(\.path))
            for patch in patches where seen.insert(patch.path).inserted {
                ordered.append(patch.path)
            }
        }
        guard !ordered.isEmpty else { throw .emptyTargetPaths }
        return ordered
    }

    private static func materializeCandidates(
        patches: [TrialWeightPatch],
        baseline: BaselineWeightSnapshot
    ) throws(ReversibleTrialReplayError) -> [(String, MLXArray)] {
        var candidates: [(String, MLXArray)] = []
        candidates.reserveCapacity(patches.count)
        for patch in patches {
            guard let entry = baseline.entry(for: patch.path) else {
                throw .missingParameter(path: patch.path)
            }
            let updated = try computeCandidateWeight(base: entry.materializeArray(), entry: entry, patch: patch)
            guard updated.shape == entry.shape else {
                throw .shapeMismatch(path: patch.path, expected: entry.shape, actual: updated.shape)
            }
            let cast: MLXArray
            if updated.dtype == entry.dtype {
                cast = MLX.stopGradient(updated)
            } else if updated.dtype == .float64 || entry.dtype == .float64 {
                cast = Device.withDefaultDevice(.cpu) {
                    let converted = updated.asType(entry.dtype)
                    eval(converted)
                    return MLX.stopGradient(converted)
                }
            } else {
                cast = MLX.stopGradient(updated.asType(entry.dtype))
            }
            try validateFiniteIfFloat(cast, path: patch.path)
            candidates.append((patch.path, cast))
        }
        let nonFloat64 = candidates.map(\.1).filter { $0.dtype != .float64 }
        if !nonFloat64.isEmpty { eval(nonFloat64) }
        return candidates
    }

    private static func computeCandidateWeight(
        base: MLXArray,
        entry: TensorBaselineEntry,
        patch: TrialWeightPatch
    ) throws(ReversibleTrialReplayError) -> MLXArray {
        switch patch.mutation {
        case .additiveDelta(let delta):
            guard delta.shape == entry.shape else {
                throw .shapeMismatch(path: patch.path, expected: entry.shape, actual: delta.shape)
            }
            try validateFiniteIfFloat(delta, path: patch.path)
            if base.dtype == .float64 || delta.dtype == .float64 {
                return Device.withDefaultDevice(.cpu) {
                    let sum = base.asType(.float64) + delta.asType(.float64)
                    eval(sum)
                    return sum
                }
            }
            return base.asType(.float32) + delta.asType(.float32)
        case .replacement(let replacement):
            guard replacement.shape == entry.shape else {
                throw .shapeMismatch(path: patch.path, expected: entry.shape, actual: replacement.shape)
            }
            try validateFiniteIfFloat(replacement, path: patch.path)
            return replacement
        case .multiRankProjection(let basis, let alpha, let side, let preserveRowNorms):
            do {
                return try CoTResidualProbeMLX.projectWeight(
                    weight: base,
                    basis: basis,
                    alpha: alpha,
                    side: side,
                    preserveRowNorms: preserveRowNorms
                )
            } catch {
                throw .projectionFailed(path: patch.path, details: "\(error)")
            }
        }
    }
}

extension ReversibleTrialReplayMLX {
    private static func applyUpdates(
        _ pairs: [(String, MLXArray)],
        to module: Module
    ) throws(ReversibleTrialReplayError) {
        defer {
            QATAdapterApplicator.invalidateInferenceCache(in: module)
            BasaltCompiledTraceSeam.invalidateCompiledTraces(in: module)
        }
        do {
            try module.update(
                parameters: ModuleParameters.unflattened(pairs),
                verify: [.noUnusedKeys, .shapeMismatch]
            )
        } catch {
            throw .updateFailed(details: "\(error)")
        }
        let flat = Dictionary(module.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var updatedArrays: [MLXArray] = []
        updatedArrays.reserveCapacity(pairs.count)
        for (path, _) in pairs {
            if let current = flat[path] {
                updatedArrays.append(current)
            }
        }
        if !updatedArrays.isEmpty {
            eval(updatedArrays)
        }
    }

    private static func verifySingleEntry(
        current: MLXArray,
        entry: TensorBaselineEntry
    ) -> TensorRestoreCheck {
        eval(current)
        let shapeMatches = current.shape == entry.shape
        let dtypeMatches = current.dtype == entry.dtype
        let currentBytes = current.asData(access: .copy).data
        let bitwiseEqual = shapeMatches && dtypeMatches && currentBytes == entry.bytes
        let delta = computeMaxAbsDelta(current: current, entry: entry, bitwiseEqual: bitwiseEqual)
        return TensorRestoreCheck(
            path: entry.path,
            maxAbsDelta: delta,
            bitwiseEqual: bitwiseEqual,
            shapeMatches: shapeMatches,
            dtypeMatches: dtypeMatches
        )
    }

    private static func validateFiniteIfFloat(
        _ array: MLXArray,
        path: String
    ) throws(ReversibleTrialReplayError) {
        switch array.dtype {
        case .float16, .bfloat16, .float32:
            let ok = MLX.all(MLX.isFinite(array))
            eval(ok)
            guard ok.item(Bool.self) else { throw .nonFiniteWeight(path: path) }
        case .float64:
            let ok = Device.withDefaultDevice(.cpu) {
                let flag = MLX.all(MLX.isFinite(array))
                eval(flag)
                return flag.item(Bool.self)
            }
            guard ok else { throw .nonFiniteWeight(path: path) }
        default:
            return
        }
    }

    private static func computeMaxAbsDelta(
        current: MLXArray,
        entry: TensorBaselineEntry,
        bitwiseEqual: Bool
    ) -> Double {
        guard current.shape == entry.shape else { return Double.infinity }
        guard !entry.bytes.isEmpty else { return 0.0 }
        let reference = entry.materializeArray()
        if current.dtype == .bool || entry.dtype == .bool {
            let mismatch = (current .!= reference).any()
            eval(mismatch)
            return mismatch.item(Bool.self) ? 1.0 : 0.0
        }
        if current.dtype == .float64 || entry.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                let delta = MLX.max(MLX.abs(current.asType(.float64) - reference.asType(.float64)))
                eval(delta)
                return delta.item(Double.self)
            }
        }
        let diff = MLX.max(MLX.abs(current.asType(.float32) - reference.asType(.float32)))
        eval(diff)
        let numericDelta = Double(diff.item(Float.self))
        if !bitwiseEqual, numericDelta == 0.0 {
            return Double.leastNonzeroMagnitude
        }
        return numericDelta
    }

    private static func isFatalRestoreError(_ error: ReversibleTrialReplayError) -> Bool {
        if case .restorationDriftDetected = error { return true }
        return false
    }
}
