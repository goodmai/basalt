import BasaltCore
import Foundation

public enum SpeculativeContextBucket: Int, Sendable, CaseIterable, Codable {
    case short = 0
    case medium = 1
    case long = 2

    public init(position: Int) {
        if position < 6_000 {
            self = .short
        } else if position < 24_000 {
            self = .medium
        } else {
            self = .long
        }
    }

    public var label: String {
        switch self {
        case .short: "ctx<6K"
        case .medium: "ctx<24K"
        case .long: "ctx>=24K"
        }
    }
}

public struct SpeculativeCostLearner: Sendable, Equatable {
    public static let maxT = 16
    public static let ctxBuckets = 3
    public static let keepCap = 4096
    public static let freshSeconds = 6.0
    public static let idleSeconds = 0.5
    public static let stateTol = 0.02
    public static let fallbackFactor = 3
    public static let fallbackShare = 5
    public static let weakN = 5
    public static let weakMax = 1.5
    public static let trimFraction = 0.1
    public static let driftMax = 0.15
    public static let spikeMax = 0.05
    public static let orderSlack = 0.10

    public static let priorShape: [Double] = [
        0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
        4.0, 4.4, 4.8, 5.2, 5.6, 6.0, 6.4, 6.8,
    ]

    public struct Verdict: Sendable, Equatable {
        public var ready = false
        public var disturbed = false
        public var reason = ""
    }

    private var freshSamples: [[[Float]]]
    private var lateSamples: [[[Float]]]
    public private(set) var rounds: Int64 = 0
    public private(set) var lateRounds: Int64 = 0

    public init() {
        let emptyBucket = Array(repeating: [Float](), count: Self.maxT + 1)
        self.freshSamples = Array(repeating: emptyBucket, count: Self.ctxBuckets)
        self.lateSamples = Array(repeating: emptyBucket, count: Self.ctxBuckets)
    }

    public static func startsBusyRun(seenRequest: Bool, gapSeconds: Double, learningStretch: Bool) -> Bool {
        !seenRequest || learningStretch || gapSeconds >= idleSeconds
    }

    public mutating func add(bucket: Int, width: Int, ms: Double, busyAgeSeconds: Double = -1.0) {
        guard ms > 0.0, ms.isFinite else { return }
        let b = min(max(bucket, 0), Self.ctxBuckets - 1)
        let t = min(max(width, 1), Self.maxT)
        let isLate = busyAgeSeconds > Self.freshSeconds
        if isLate {
            lateRounds += 1
            if lateSamples[b][t].count < Self.keepCap {
                lateSamples[b][t].append(Float(ms))
            }
        } else {
            rounds += 1
            if freshSamples[b][t].count < Self.keepCap {
                freshSamples[b][t].append(Float(ms))
            }
        }
    }

    public mutating func reset() {
        let emptyBucket = Array(repeating: [Float](), count: Self.maxT + 1)
        freshSamples = Array(repeating: emptyBucket, count: Self.ctxBuckets)
        lateSamples = Array(repeating: emptyBucket, count: Self.ctxBuckets)
        rounds = 0
        lateRounds = 0
    }

    public func samples(bucket: Int, width: Int) -> Int {
        guard (0 ..< Self.ctxBuckets).contains(bucket), (1 ... Self.maxT).contains(width) else { return 0 }
        return freshSamples[bucket][width].count
    }

    public func stateEffect(bucket: Int, minN: Int) -> Bool {
        guard (0 ..< Self.ctxBuckets).contains(bucket) else { return false }
        let need = max(1, minN)
        for t in 1 ... Self.maxT {
            let f = freshSamples[bucket][t]
            let l = lateSamples[bucket][t]
            guard f.count >= need, l.count >= need else { continue }
            let tf = Self.trimmedMean(f)
            let tl = Self.trimmedMean(l)
            if tf > 0.0, abs(tl - tf) / tf > Self.stateTol { return true }
        }
        return false
    }

    public func stateKnown(bucket: Int, minN: Int) -> Bool {
        guard (0 ..< Self.ctxBuckets).contains(bucket) else { return false }
        let need = max(1, minN)
        for t in 1 ... Self.maxT {
            if freshSamples[bucket][t].count >= need && lateSamples[bucket][t].count >= need {
                return true
            }
        }
        return false
    }

    public func usable(bucket: Int, width: Int, minN: Int) -> Int {
        guard (0 ..< Self.ctxBuckets).contains(bucket), (1 ... Self.maxT).contains(width) else { return 0 }
        var n = freshSamples[bucket][width].count
        if !stateEffect(bucket: bucket, minN: minN) {
            n += lateSamples[bucket][width].count
        }
        return n
    }

    public func table(bucket: Int, minN: Int, upto: Int = 0) -> [Double] {
        guard (0 ..< Self.ctxBuckets).contains(bucket) else { return [] }
        let pooled = !stateEffect(bucket: bucket, minN: minN)
        let sets = sampleSets(bucket: bucket, pooled: pooled)
        var top = 0
        var got = Array(repeating: 0.0, count: Self.maxT + 1)
        var seen: [Int] = []
        let need = max(1, minN)
        for t in 1 ... Self.maxT {
            if !sets[t].isEmpty { top = t }
            if sets[t].count >= need {
                got[t] = Self.trimmedMean(sets[t])
                seen.append(t)
            }
        }
        guard top > 0, !seen.isEmpty else { return [] }
        top = max(top, min(upto, Self.maxT))
        return buildMonotonicTable(top: top, sets: sets, got: &got, seen: &seen)
    }

    public func check(minRounds: Int64, minN: Int) -> Verdict {
        var verdict = Verdict()
        var anyMeasured = false
        var everyBucketOK = true
        var hasEffect = false
        for bucket in 0 ..< Self.ctxBuckets {
            let outcome = checkBucket(bucket, minN: minN, verdict: &verdict)
            hasEffect = hasEffect || outcome.effect
            anyMeasured = anyMeasured || outcome.measured
            if outcome.hasAny && !outcome.measured { everyBucketOK = false }
        }
        let enough = hasEffect
            ? (rounds >= minRounds || (rounds + lateRounds >= Int64(Self.fallbackFactor) * minRounds && rounds * Int64(Self.fallbackShare) >= minRounds))
            : (rounds + lateRounds >= minRounds)
        verdict.ready = enough && anyMeasured && everyBucketOK
        return verdict
    }
}

extension SpeculativeCostLearner {
    private func sampleSets(bucket: Int, pooled: Bool) -> [[Float]] {
        var out = Array(repeating: [Float](), count: Self.maxT + 1)
        for t in 1 ... Self.maxT {
            out[t] = freshSamples[bucket][t]
            if pooled {
                out[t].append(contentsOf: lateSamples[bucket][t])
            }
        }
        return out
    }

    private func buildMonotonicTable(
        top: Int,
        sets: [[Float]],
        got: inout [Double],
        seen: inout [Int]
    ) -> [Double] {
        var out: [Double] = []
        out.reserveCapacity(top)
        for t in 1 ... top {
            if got[t] > 0.0 {
                out.append(got[t])
                continue
            }
            var val = interpolateCost(for: t, got: got, seen: seen)
            let count = sets[t].count
            if count >= Self.weakN {
                let med = Self.median(sets[t])
                if med >= val && med <= Self.weakMax * val {
                    val = med
                    got[t] = med
                    let insertIdx = seen.firstIndex { $0 > t } ?? seen.endIndex
                    seen.insert(t, at: insertIdx)
                }
            }
            out.append(val)
        }
        for i in 1 ..< out.count {
            out[i] = max(out[i], out[i - 1])
        }
        return out
    }

    private func interpolateCost(for t: Int, got: [Double], seen: [Int]) -> Double {
        var lo = 0
        var hi = 0
        for u in seen {
            if u < t { lo = u }
            if u > t && hi == 0 { hi = u }
        }
        if lo > 0 && hi > 0 {
            return got[lo] + (got[hi] - got[lo]) * Double(t - lo) / Double(hi - lo)
        }
        if hi > 0 {
            return got[hi] * Self.priorShape[t] / Self.priorShape[hi]
        }
        if seen.count < 2 {
            return got[lo] * Self.priorShape[t] / Self.priorShape[lo]
        }
        let u2 = seen[seen.count - 1]
        let u1 = seen[seen.count - 2]
        let u0 = seen[0]
        let slope = max(0.0, (got[u2] - got[u1]) / Double(u2 - u1), (got[u2] - got[u0]) / Double(u2 - u0))
        return got[u2] + slope * Double(t - u2)
    }

    private func checkBucket(
        _ bucket: Int,
        minN: Int,
        verdict: inout Verdict
    ) -> (hasAny: Bool, measured: Bool, effect: Bool) {
        let need = max(1, minN)
        let eff = stateEffect(bucket: bucket, minN: need)
        let sets = sampleSets(bucket: bucket, pooled: !eff)
        var hasAny = false
        var measured = false
        var prevMs = 0.0
        var prevT = 0
        for t in 1 ... Self.maxT {
            let s = sets[t]
            if !s.isEmpty { hasAny = true }
            guard s.count >= need else { continue }
            measured = true
            let tm = Self.trimmedMean(s)
            if prevT > 0, tm < prevMs * (1.0 - Self.orderSlack), verdict.reason.isEmpty {
                verdict.disturbed = true
                verdict.reason = String(format: "bucket %d: T%d %.2f ms below T%d %.2f ms", bucket, t, tm, prevT, prevMs)
            }
            prevMs = tm
            prevT = t
            guard s.count >= 2 * need else { continue }
            let half = s.count / 2
            let firstHalf = Self.trimmedMean(Array(s[..<half]))
            let secondHalf = Self.trimmedMean(Array(s[half...]))
            if firstHalf > 0.0, abs(secondHalf - firstHalf) / firstHalf > Self.driftMax, verdict.reason.isEmpty {
                verdict.disturbed = true
                verdict.reason = String(format: "bucket %d: T%d first half %.2f ms, second half %.2f ms", bucket, t, firstHalf, secondHalf)
            }
            let med = Self.median(s)
            let spikes = s.filter { Double($0) > 2.0 * med }.count
            if Double(spikes) > Self.spikeMax * Double(s.count), verdict.reason.isEmpty {
                verdict.disturbed = true
                verdict.reason = "bucket \(bucket): T\(t) \(spikes) of \(s.count) rounds above twice the median"
            }
        }
        return (hasAny, measured, eff)
    }

    static func trimmedMean(_ values: [Float]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        let sorted = values.sorted()
        let k = Int(Double(sorted.count) * trimFraction)
        var sum = 0.0
        var count = 0
        if k < sorted.count - k {
            for idx in k ..< (sorted.count - k) {
                sum += Double(sorted[idx])
                count += 1
            }
        }
        if count == 0 {
            for val in sorted { sum += Double(val) }
            count = sorted.count
        }
        return count > 0 ? sum / Double(count) : 0.0
    }

    static func median(_ values: [Float]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 1 { return Double(sorted[mid]) }
        return 0.5 * (Double(sorted[mid - 1]) + Double(sorted[mid]))
    }
}

public struct SpeculativeCalibrationAccumulator: Sendable, Equatable {
    public static let maxStoredValues = 16

    public var count: Int = 0
    public var sum: Double = 0.0
    public var values: [Double] = []

    public init(count: Int = 0, sum: Double = 0.0, values: [Double] = []) {
        self.count = count
        self.sum = sum
        self.values = values
    }

    public mutating func add(_ sample: Double) {
        sum += sample
        if values.count == count && count < Self.maxStoredValues {
            values.append(sample)
        }
        count += 1
    }

    public func resolvedMedianOrMean() -> Double {
        guard count > 0 else { return 0.0 }
        guard values.count == count else { return sum / Double(count) }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 1 { return sorted[mid] }
        return 0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

public struct SpeculativeCostFile: Sendable, Equatable {
    public static let header = "strata-draft-costs 2"

    public var key: String
    public var tables: [[Double]] = Array(repeating: [], count: SpeculativeCostLearner.ctxBuckets)
    public var cpuShare: Double = -1.0
    public var pcieFraction: Double = -1.0
    public var requests: Int
    public var fresh: Bool = false
    public var stateEffect: Bool = false
    public var realMask: [UInt32] = Array(repeating: 0, count: SpeculativeCostLearner.ctxBuckets)
    public var cal: [[SpeculativeCalibrationAccumulator]] = Array(
        repeating: Array(repeating: SpeculativeCalibrationAccumulator(), count: SpeculativeCostLearner.maxT + 1),
        count: SpeculativeCostLearner.ctxBuckets
    )
    public var realCost: [[Double]] = Array(
        repeating: Array(repeating: 0.0, count: SpeculativeCostLearner.maxT + 1),
        count: SpeculativeCostLearner.ctxBuckets
    )

    public init(key: String = "", requests: Int = 0) {
        self.key = key
        self.requests = requests
    }

    public static func defaultDirectory(home: URL = FileManager.default.homeDirectoryForCurrentUser) -> URL {
        home.appending(path: ".cache/basalt/draft-costs")
    }

    public mutating func markLearnedReal() {
        for bucket in 0 ..< SpeculativeCostLearner.ctxBuckets {
            for idx in tables[bucket].indices {
                let rounded = (tables[bucket][idx] * 1000.0).rounded() / 1000.0
                guard rounded > 0.0 else { continue }
                tables[bucket][idx] = rounded
                realMask[bucket] |= (UInt32(1) << idx)
                realCost[bucket][idx + 1] = rounded
            }
        }
    }

    public func write(to url: URL) throws(BasaltError) {
        let dir = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        } catch {
            throw .inferenceError("draft costs: cannot create directory \(dir.path): \(error.localizedDescription)")
        }
        let body = serializedText()
        let tmp = url.appendingPathExtension("tmp")
        do {
            try Data(body.utf8).write(to: tmp, options: .atomic)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: tmp.path)
            if FileManager.default.fileExists(atPath: url.path) {
                try FileManager.default.removeItem(at: url)
            }
            try FileManager.default.moveItem(at: tmp, to: url)
        } catch {
            try? FileManager.default.removeItem(at: tmp)
            throw .inferenceError("draft costs: cannot write \(url.lastPathComponent): \(error.localizedDescription)")
        }
    }

    public static func read(from url: URL, key expectedKey: String) throws(BasaltError) -> SpeculativeCostFile {
        let raw: String
        do {
            raw = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw .inferenceError("draft costs: cannot read \(url.lastPathComponent): \(error.localizedDescription)")
        }
        let lines = raw.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        guard lines.count >= 3, lines[0] == header else {
            throw .inferenceError("draft costs: invalid header in \(url.lastPathComponent)")
        }
        guard lines[1].hasPrefix("key "), String(lines[1].dropFirst(4)) == sanitizeLine(expectedKey) else {
            throw .inferenceError("draft costs: key mismatch in \(url.lastPathComponent)")
        }
        var out = SpeculativeCostFile(key: expectedKey)
        var ended = false
        var hasBucket = false
        for line in lines.dropFirst(2) {
            if line == "end" { ended = true; break }
            if line.isEmpty { continue }
            let bucketAdded = try parseLine(line, into: &out)
            if bucketAdded { hasBucket = true }
        }
        guard ended, (hasBucket != out.fresh) else {
            throw .inferenceError("draft costs: truncated or inconsistent table in \(url.lastPathComponent)")
        }
        return out
    }
}

extension SpeculativeCostFile {
    private static func sanitizeLine(_ text: String) -> String {
        text.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "\r", with: " ")
    }

    private func serializedText() -> String {
        var lines = [Self.header, "key \(Self.sanitizeLine(key))"]
        for bucket in 0 ..< SpeculativeCostLearner.ctxBuckets where !tables[bucket].isEmpty {
            let formatted = tables[bucket].map { String(format: "%.3f", $0) }.joined(separator: ",")
            lines.append("bucket \(bucket) \(formatted)")
        }
        if stateEffect { lines.append("state 1") }
        if requests > 0 { lines.append("reqs \(requests)") }
        if fresh { lines.append("fresh 1") }
        for bucket in 0 ..< SpeculativeCostLearner.ctxBuckets {
            if realMask[bucket] != 0 { lines.append("real \(bucket) \(realMask[bucket])") }
            for t in 1 ... SpeculativeCostLearner.maxT {
                if ((realMask[bucket] >> (t - 1)) & 1) != 0, realCost[bucket][t] > 0.0 {
                    lines.append(String(format: "rc %d %d %.4f", bucket, t, realCost[bucket][t]))
                }
                let acc = cal[bucket][t]
                if acc.count > 0 && ((realMask[bucket] >> (t - 1)) & 1) == 0 {
                    var row = String(format: "cal %d %d %d %.4f", bucket, t, acc.count, acc.sum)
                    if acc.values.count == acc.count {
                        row += " " + acc.values.map { String(format: "%.4f", $0) }.joined(separator: " ")
                    }
                    lines.append(row)
                }
            }
        }
        if cpuShare >= 0.0 { lines.append(String(format: "share %.3f", min(cpuShare, 1.0))) }
        if pcieFraction >= 0.0 { lines.append(String(format: "pcie %.3f", min(pcieFraction, 1.0))) }
        lines.append("end")
        return lines.joined(separator: "\n") + "\n"
    }

    private static func parseLine(_ line: String, into out: inout SpeculativeCostFile) throws(BasaltError) -> Bool {
        if line == "state 0" || line == "state 1" {
            out.stateEffect = (line == "state 1")
            return false
        }
        if line == "fresh 1" { out.fresh = true; return false }
        if line.hasPrefix("share "), let val = Double(line.dropFirst(6)), (0.0 ... 1.0).contains(val) {
            out.cpuShare = val; return false
        }
        if line.hasPrefix("pcie "), let val = Double(line.dropFirst(5)), (0.0 ... 1.0).contains(val) {
            out.pcieFraction = val; return false
        }
        if line.hasPrefix("reqs "), let val = Int(line.dropFirst(5)), (0 ... 1_000_000).contains(val) {
            out.requests = val; return false
        }
        if line.hasPrefix("real ") { return try parseRealLine(line, into: &out) }
        if line.hasPrefix("rc ") { return try parseRealCostLine(line, into: &out) }
        if line.hasPrefix("cal ") { return try parseCalLine(line, into: &out) }
        if line.hasPrefix("bucket ") { return try parseBucketLine(line, into: &out) }
        throw .inferenceError("draft costs: malformed line '\(line)'")
    }

    private static func parseRealLine(_ line: String, into out: inout SpeculativeCostFile) throws(BasaltError) -> Bool {
        let parts = line.split(separator: " ")
        guard parts.count == 3, let b = Int(parts[1]), (0 ..< SpeculativeCostLearner.ctxBuckets).contains(b),
              let mask = UInt32(parts[2]) else {
            throw .inferenceError("draft costs: malformed real line")
        }
        out.realMask[b] = mask
        return false
    }

    private static func parseRealCostLine(_ line: String, into out: inout SpeculativeCostFile) throws(BasaltError) -> Bool {
        let parts = line.split(separator: " ")
        guard parts.count == 4, let b = Int(parts[1]), (0 ..< SpeculativeCostLearner.ctxBuckets).contains(b),
              let t = Int(parts[2]), (1 ... SpeculativeCostLearner.maxT).contains(t),
              let val = Double(parts[3]), val > 0.0, val < 1e5 else {
            throw .inferenceError("draft costs: malformed rc line")
        }
        out.realCost[b][t] = val
        return false
    }

    private static func parseCalLine(_ line: String, into out: inout SpeculativeCostFile) throws(BasaltError) -> Bool {
        let parts = line.split(separator: " ")
        guard parts.count >= 5,
              let b = Int(parts[1]), (0 ..< SpeculativeCostLearner.ctxBuckets).contains(b),
              let t = Int(parts[2]), (1 ... SpeculativeCostLearner.maxT).contains(t),
              let n = Int(parts[3]), (0 ... 100_000).contains(n),
              let sum = Double(parts[4]), sum >= 0.0, sum < 1e9 else {
            throw .inferenceError("draft costs: malformed cal line")
        }
        var vals: [Double] = []
        for raw in parts.dropFirst(5) {
            guard let v = Double(raw), v > 0.0, v < 1e6 else {
                throw .inferenceError("draft costs: malformed cal value")
            }
            vals.append(v)
        }
        let validVals = (vals.count == n && n <= SpeculativeCalibrationAccumulator.maxStoredValues) ? vals : []
        out.cal[b][t] = SpeculativeCalibrationAccumulator(count: n, sum: sum, values: validVals)
        return false
    }

    private static func parseBucketLine(_ line: String, into out: inout SpeculativeCostFile) throws(BasaltError) -> Bool {
        let parts = line.split(separator: " ", maxSplits: 2)
        guard parts.count == 3, let b = Int(parts[1]), (0 ..< SpeculativeCostLearner.ctxBuckets).contains(b) else {
            throw .inferenceError("draft costs: malformed bucket line")
        }
        let rawVals = parts[2].split(separator: ",")
        guard !rawVals.isEmpty, rawVals.count <= SpeculativeCostLearner.maxT else {
            throw .inferenceError("draft costs: invalid bucket table length")
        }
        var parsed: [Double] = []
        parsed.reserveCapacity(rawVals.count)
        for token in rawVals {
            guard let v = Double(token), v > 0.0, v < 1e5 else {
                throw .inferenceError("draft costs: malformed bucket cost")
            }
            parsed.append(v)
        }
        out.tables[b] = parsed
        return true
    }
}

extension SpeculativeCostLearner {
    public func toCostFile(key: String = "default", minN: Int = 3) -> SpeculativeCostFile? {
        var file = SpeculativeCostFile(key: key)
        var any = false
        for b in 0 ..< Self.ctxBuckets {
            let row = table(bucket: b, minN: minN)
            if !row.isEmpty {
                file.tables[b] = row
                file.stateEffect = file.stateEffect || stateEffect(bucket: b, minN: minN)
                any = true
            }
        }
        return any ? file : nil
    }
}
