import BasaltCore
import Foundation

struct StudioPlan: Sendable {
    let inspection: StudioInspection
    let train: [SpecializerRecord]
    let validation: [SpecializerRecord]
    let rowDigest: String
    let request: CorpusTrainRequest
}

extension StudioCorpus {
    private struct Sample {
        let record: SpecializerRecord
        let encoded: DistillRow
    }

    private struct Split {
        var seen: [[Int]: String] = [:]
        var duplicates = 0
        var tokenCount = 0
        var promptTokens = 0
        var train: [[Sample]] = []
        var validation: [Sample] = []

        mutating func add(
            _ records: [SpecializerRecord], maxLength: Int, vocabulary: Int,
            encode: (SpecializerRecord) throws(BasaltError) -> DistillRow
        ) throws(BasaltError) {
            var rows: [Sample] = []
            var automatic = 0
            for record in records {
                guard !Task.isCancelled else { throw .cancelled }
                let row = try encode(record)
                guard try admit(record, row: row, maxLength: maxLength) else { continue }
                guard row.tokens.allSatisfy((0..<vocabulary).contains) else {
                    throw .invalidRequestStructure(details: "studio_token_range")
                }
                tokenCount += row.tokens.count
                guard tokenCount <= 2_000_000 else { throw .invalidRequestStructure(details: "studio_token_limit") }
                rows.append(Sample(record: record, encoded: row))
                if record.preassignedSplit == nil { automatic += 1 }
            }
            assign(rows, automatic: automatic)
        }

        private mutating func admit(
            _ record: SpecializerRecord, row: DistillRow, maxLength: Int
        ) throws(BasaltError) -> Bool {
            let partition = record.preassignedSplit ?? "automatic"
            let sealed = partition == "test"
            guard row.promptCount > 0, row.promptCount <= row.tokens.count, row.promptCount < maxLength,
                  sealed || (row.promptCount < row.tokens.count && row.tokens.count <= maxLength) else { return false }
            let key = Array(row.tokens.prefix(row.promptCount))
            if let prior = seen[key] {
                guard partition == prior else { throw .invalidRequestStructure(details: "studio_split_overlap") }
                if !sealed { duplicates += 1 }
                return false
            }
            promptTokens += key.count
            guard promptTokens <= 2_000_000 else { throw .invalidRequestStructure(details: "studio_token_limit") }
            seen[key] = partition
            return !sealed
        }

        private mutating func assign(_ rows: [Sample], automatic: Int) {
            var remaining = automatic
            let holdout = automatic > 1 ? max(1, automatic / 10) : 0
            var training: [Sample] = []
            for row in rows {
                let split = row.record.preassignedSplit
                if split == "val" || (split == nil && remaining <= holdout) {
                    validation.append(row)
                } else {
                    training.append(row)
                }
                if split == nil { remaining -= 1 }
            }
            train.append(training)
        }

        func weighted(_ entries: [CorpusSourceEntry]) throws(BasaltError) -> [Sample] {
            guard !entries.isEmpty, entries.count == train.count else {
                throw .invalidRequestStructure(details: "studio_missing_source")
            }
            var capacity = Double(train.reduce(0) { $0 + $1.count })
            for index in entries.indices {
                capacity = min(capacity, Double(train[index].count) / entries[index].weight)
            }
            let size = Int(capacity)
            let shares = entries.map { Double(size) * $0.weight }
            var quotas = shares.map { Int($0.rounded(.down)) }
            let fractions = shares.indices.map { shares[$0] - Double(quotas[$0]) }
            let order = shares.indices.sorted {
                fractions[$0] == fractions[$1] ? $0 < $1 : fractions[$0] > fractions[$1]
            }
            let extra = size - quotas.reduce(0, +)
            guard (0...entries.count).contains(extra) else { throw .invalidRequestStructure(details: "studio_invalid_mix") }
            for i in order.prefix(extra) { quotas[i] += 1 }
            var schedule: [(index: Int, row: Int)] = []
            schedule.reserveCapacity(size)
            for i in quotas.indices {
                guard quotas[i] > 0, quotas[i] <= train[i].count else {
                    throw .invalidRequestStructure(details: "studio_impossible_mix")
                }
                for j in 0..<quotas[i] { schedule.append((i, j)) }
            }
            schedule.sort {
                let lhs = (2 * $0.row + 1) * quotas[$1.index]
                let rhs = (2 * $1.row + 1) * quotas[$0.index]
                return lhs == rhs ? $0.index < $1.index : lhs < rhs
            }
            return schedule.map { train[$0.index][$0.row] }
        }
    }

    func plan(
        session: String, serverSessionID: String, tokenizer: String, vocabulary: Int,
        encode: (SpecializerRecord) throws(BasaltError) -> DistillRow
    ) throws(BasaltError) -> StudioPlan {
        var split = Split()
        for source in sources {
            try split.add(source, maxLength: request.maxSeqLen, vocabulary: vocabulary, encode: encode)
        }
        let training = try split.weighted(recipe.corpus.entries)
        let validation = split.validation
        guard training.count >= request.batchSize else {
            throw .invalidRequestStructure(details: "studio_insufficient_rows")
        }
        let admitted = training + validation
        let rowDigest = AdapterProgress.digest(admitted.map(\.encoded))
        let fingerprint = try CanonicalManifestDigest.sha256Hex(of: [
            session, tokenizer, try CanonicalManifestDigest.sha256Hex(of: recipe),
            try CanonicalManifestDigest.sha256Hex(of: digests), rowDigest, String(training.count),
            try CanonicalManifestDigest.sha256Hex(of: admitted.map { $0.record.rowIndex })
        ])
        var bins = [0, 0, 0, 0]
        for sample in admitted {
            let count = sample.encoded.tokens.count
            let bin = count <= 128 ? 0 : count <= 512 ? 1 : count <= 2048 ? 2 : 3
            bins[bin] += 1
        }
        let inspection = StudioInspection(
            recipe: recipe, sessionID: serverSessionID, fingerprint: fingerprint, tokenizerRevision: tokenizer,
            counts: StudioCorpusCounts(
                accepted: admitted.count, malformed: malformed, duplicates: split.duplicates,
                filtered: lineCount - malformed - split.duplicates - admitted.count,
                trainCount: training.count, validationCount: validation.count
            ),
            histogram: bins
        )
        var config = request
        config.corpus = CorpusSourceSpec(source: "studio:\(fingerprint)", maxRows: admitted.count)
        config.heldOutFraction = Float(validation.count) / Float(admitted.count)
        return StudioPlan(
            inspection: inspection, train: training.map(\.record), validation: validation.map(\.record),
            rowDigest: rowDigest, request: config
        )
    }
}
