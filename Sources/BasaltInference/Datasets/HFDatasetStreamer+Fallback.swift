import CryptoKit
import Foundation
import BasaltCore

extension HFDatasetStreamer {
    enum ServerOutcome {
        case rows(jsonl: String, count: Int, config: String, split: String)
        case fallbackNeeded
    }

    static let maxRetries = 3
    static let baseBackoffMillis: Int64 = 500
    static let maxBackoffSeconds: Double = 60.0
    static let fallbackStatuses: Set<Int> = [404, 422, 501, 503]

    static func fetchFromDatasetsServer(_ ctx: RemoteFetchContext) async throws(BasaltError) -> ServerOutcome {
        let resolved = try await resolveConfigAndSplit(ctx)
        guard let (config, split) = resolved else { return .fallbackNeeded }
        guard let (jsonl, count) = try await streamRowsJSONL(ctx, config: config, split: split) else {
            return .fallbackNeeded
        }
        return .rows(jsonl: jsonl, count: count, config: config, split: split)
    }

    static func matchesExpectedRevision(_ response: CorpusHTTPResponse, expectedSHA: String) -> Bool {
        guard let actual = response.headerValue("X-Revision")?.trimmingCharacters(in: .whitespacesAndNewlines),
              !actual.isEmpty else {
            return false
        }
        return actual.lowercased() == expectedSHA.lowercased()
    }

    private static func resolveConfigAndSplit(_ ctx: RemoteFetchContext) async throws(BasaltError) -> (config: String, split: String)? {
        let preferredSubset = ctx.spec.resolvedSubset
        let preferredSplit = ctx.spec.resolvedSplit
        if let preferredSubset, let preferredSplit {
            return (preferredSubset, preferredSplit)
        }
        var items = [URLQueryItem(name: "dataset", value: ctx.repo)]
        if let revision = ctx.resolvedRevisionSHA ?? ctx.spec.resolvedRevision {
            items.append(URLQueryItem(name: "revision", value: revision))
        }
        var comps = URLComponents(string: "\(serverBase)/splits")
        comps?.queryItems = items
        guard let url = comps?.url else {
            throw .invalidRequestStructure(details: "train: invalid dataset identifier \(ctx.repo)")
        }
        let response = try await sendWithRetry(url: url, ctx: ctx, maxBytes: ctx.limits.maxRowsPageBytes)
        if fallbackStatuses.contains(response.statusCode) { return nil }
        guard response.statusCode == 200 else {
            throw httpError(status: response.statusCode, repo: ctx.repo, data: response.data)
        }
        if let expectedSHA = ctx.resolvedRevisionSHA, !matchesExpectedRevision(response, expectedSHA: expectedSHA) {
            return nil
        }
        guard let root = (try? JSONSerialization.jsonObject(with: response.data)) as? [String: Any],
              let splits = root["splits"] as? [[String: Any]], !splits.isEmpty else {
            return (preferredSubset ?? "default", preferredSplit ?? "train")
        }
        return try selectDatasetSplit(splits, subset: preferredSubset, split: preferredSplit, repo: ctx.repo)
    }

    static func selectDatasetSplit(
        _ splits: [[String: Any]],
        subset: String?,
        split: String?,
        repo: String
    ) throws(BasaltError) -> (config: String, split: String) {
        var candidates = splits
        if let subset {
            candidates = candidates.filter { ($0["config"] as? String) == subset }
            guard !candidates.isEmpty else {
                throw .invalidRequestStructure(details: "train: subset '\(subset)' not found in \(repo)")
            }
        }
        if let split {
            candidates = candidates.filter { ($0["split"] as? String) == split }
            guard !candidates.isEmpty else {
                throw .invalidRequestStructure(details: "train: split '\(split)' not found for \(repo)")
            }
        } else {
            let trainOnly = candidates.filter { ($0["split"] as? String) == "train" }
            guard !trainOnly.isEmpty else {
                throw .invalidRequestStructure(details: "train: dataset \(repo) has non-train splits only; pass --split explicitly")
            }
            candidates = trainOnly
        }
        let distinctConfigs = Set(candidates.compactMap { $0["config"] as? String })
        if subset == nil && distinctConfigs.count > 1 {
            let names = distinctConfigs.sorted().joined(separator: ", ")
            throw .invalidRequestStructure(details: "train: dataset \(repo) has multiple configs (\(names)); pass --subset explicitly")
        }
        let chosen = candidates[0]
        let cfg = subset ?? (chosen["config"] as? String) ?? "default"
        let sp = split ?? (chosen["split"] as? String) ?? "train"
        return (cfg, sp)
    }
}

extension HFDatasetStreamer {
    private static func streamRowsJSONL(
        _ ctx: RemoteFetchContext,
        config: String,
        split: String
    ) async throws(BasaltError) -> (String, Int)? {
        var buffer = Data()
        var count = 0
        var currentOffset = ctx.spec.offset
        while count < ctx.targetFetch {
            do { try Task.checkCancellation() } catch { throw .cancelled }
            let length = min(pageSize, ctx.targetFetch - count)
            guard let url = rowsPageURL(ctx: ctx, config: config, split: split, offset: currentOffset, length: length) else {
                break
            }
            let response = try await sendWithRetry(url: url, ctx: ctx, maxBytes: ctx.limits.maxRowsPageBytes)
            if fallbackStatuses.contains(response.statusCode) && count == 0 { return nil }
            guard response.statusCode == 200 else {
                throw httpError(status: response.statusCode, repo: ctx.repo, data: response.data)
            }
            if let expectedSHA = ctx.resolvedRevisionSHA, !matchesExpectedRevision(response, expectedSHA: expectedSHA) {
                if count == 0 { return nil }
                throw .inferenceError("train: Hugging Face datasets-server X-Revision missing or mismatched for \(ctx.repo)@\(expectedSHA) at offset \(currentOffset)")
            }
            let page = try decodeRowsPage(response.data, ctx: ctx, config: config, split: split, offset: currentOffset)
            if page.isEmpty { break }
            count += appendRows(page, to: &buffer)
            ctx.onProgress(count, ctx.targetFetch)
            currentOffset += page.count
            if page.count < length { break }
        }
        guard count > 0 else {
            throw .invalidRequestStructure(details: "train: dataset \(ctx.repo) (\(config)/\(split)) returned 0 rows")
        }
        return (String(decoding: buffer, as: UTF8.self), count)
    }

    private static func rowsPageURL(
        ctx: RemoteFetchContext,
        config: String,
        split: String,
        offset: Int,
        length: Int
    ) -> URL? {
        var items = [
            URLQueryItem(name: "dataset", value: ctx.repo),
            URLQueryItem(name: "config", value: config),
            URLQueryItem(name: "split", value: split),
            URLQueryItem(name: "offset", value: String(offset)),
            URLQueryItem(name: "length", value: String(length)),
        ]
        if let revision = ctx.resolvedRevisionSHA ?? ctx.spec.resolvedRevision {
            items.append(URLQueryItem(name: "revision", value: revision))
        }
        var comps = URLComponents(string: "\(serverBase)/rows")
        comps?.queryItems = items
        return comps?.url
    }

    private static func decodeRowsPage(
        _ data: Data,
        ctx: RemoteFetchContext,
        config: String,
        split: String,
        offset: Int
    ) throws(BasaltError) -> [[String: Any]] {
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let page = root["rows"] as? [[String: Any]] else {
            throw .inferenceError("train: malformed JSON or missing 'rows' in Hugging Face datasets-server response for \(ctx.repo) (\(config)/\(split)) at offset \(offset)")
        }
        return page
    }

    private static func appendRows(_ page: [[String: Any]], to buffer: inout Data) -> Int {
        var added = 0
        for item in page {
            let rowObj = (item["row"] as? [String: Any]) ?? item
            if let encoded = try? JSONSerialization.data(withJSONObject: rowObj, options: [.sortedKeys]) {
                buffer.append(encoded)
                buffer.append(0x0A)
                added += 1
            }
        }
        return added
    }
}

extension HFDatasetStreamer {
    static func sendWithRetry(url: URL, ctx: RemoteFetchContext, maxBytes: Int) async throws(BasaltError) -> CorpusHTTPResponse {
        var attempt = 0
        while true {
            let request = makeAuthorizedRequest(url: url, authToken: ctx.authToken)
            let response: CorpusHTTPResponse
            do {
                response = try await ctx.transport.fetchResponse(request, maxBytes: maxBytes)
            } catch let limitError as CorpusTransferLimitError {
                throw mapTransferLimitError(limitError, repo: ctx.repo)
            } catch is CancellationError {
                throw .cancelled
            } catch {
                throw .inferenceError("train: failed fetching Hugging Face dataset \(ctx.repo): \(error.localizedDescription)")
            }
            if !(try await waitIfRetryable(response: response, attempt: attempt, ctx: ctx)) {
                return response
            }
            attempt += 1
        }
    }

    static func makeAuthorizedRequest(url: URL, authToken: String?) -> URLRequest {
        var request = URLRequest(url: url)
        request.timeoutInterval = 60
        if let authToken, !authToken.isEmpty {
            request.setValue("Bearer \(authToken)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    static func waitIfRetryable(
        response: CorpusHTTPResponse,
        attempt: Int,
        ctx: RemoteFetchContext
    ) async throws(BasaltError) -> Bool {
        let shouldRetry = (response.statusCode == 429 || ((500 ... 599).contains(response.statusCode) && response.statusCode != 501))
            && attempt < maxRetries
        guard shouldRetry else { return false }
        let delay = retryDelay(for: response, attempt: attempt)
        do {
            try Task.checkCancellation()
            try await ctx.sleeper(delay)
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("train: retry wait failed for \(ctx.repo): \(error.localizedDescription)")
        }
        return true
    }

    static func mapTransferLimitError(_ error: CorpusTransferLimitError, repo: String) -> BasaltError {
        switch error {
        case .responseTooLarge(let limit):
            return .invalidRequestStructure(details: "train: remote response for \(repo) exceeded byte limit (\(limit) bytes)")
        }
    }

    static func retryDelay(for response: CorpusHTTPResponse, attempt: Int) -> Duration {
        if let raw = response.headerValue("Retry-After")?.trimmingCharacters(in: .whitespacesAndNewlines),
           !raw.isEmpty {
            if let seconds = Double(raw), seconds.isFinite, seconds >= 0 {
                return .seconds(min(seconds, maxBackoffSeconds))
            }
            if let date = parseHTTPDate(raw) {
                let delta = max(0, date.timeIntervalSinceNow)
                return .seconds(min(delta, maxBackoffSeconds))
            }
        }
        let millis = Double(baseBackoffMillis) * pow(2.0, Double(attempt))
        return .seconds(min(millis / 1000.0, maxBackoffSeconds))
    }

    private static func parseHTTPDate(_ raw: String) -> Date? {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "EEE, dd MMM yyyy HH:mm:ss zzz"
        return formatter.date(from: raw)
    }

    static func httpError(status: Int, repo: String, data: Data) -> BasaltError {
        if status == 401 || status == 403 {
            return .invalidRequestStructure(
                details: "train: Hugging Face returned HTTP \(status) for \(repo); accept the dataset license on huggingface.co/datasets/\(repo) and set HF_TOKEN"
            )
        }
        let preview = String(decoding: data.prefix(200), as: UTF8.self)
        return .inferenceError("train: Hugging Face datasets-server returned HTTP \(status) for \(repo): \(preview)")
    }

    static func resolveHFToken(home: URL, environment: [String: String]) -> String? {
        for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
            if let value = environment[name]?.trimmingCharacters(in: .whitespacesAndNewlines), !value.isEmpty {
                return value
            }
        }
        let tokenFile = home.appending(path: ".cache/huggingface/token")
        if let raw = try? String(contentsOf: tokenFile, encoding: .utf8) {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { return trimmed }
        }
        return nil
    }

    static func cachePath(_ ctx: RemoteFetchContext, home: URL) -> URL {
        let revKey = ctx.resolvedRevisionSHA ?? ctx.spec.resolvedRevision
        let config = ctx.spec.resolvedSubset ?? "*"
        let split = ctx.spec.resolvedSplit ?? "*"
        let offset = ctx.spec.offset
        let key = (revKey == nil && offset == 0)
            ? "\(ctx.repo)|\(config)|\(split)|\(ctx.targetFetch)"
            : "\(ctx.repo)|\(revKey ?? "default")|\(config)|\(split)|\(offset)|\(ctx.targetFetch)"
        let digest = SHA256.hash(data: Data(key.utf8)).map { String(format: "%02x", $0) }.joined()
        return home.appending(path: ".basalt/datasets").appending(component: "\(digest.prefix(24)).jsonl")
    }

    static func persistCache(_ jsonl: String, meta: CacheMeta, to url: URL) throws(BasaltError) {
        let dir = url.deletingLastPathComponent()
        let staging = dir.appending(component: "\(url.lastPathComponent).tmp-\(UUID().uuidString)")
        let metaURL = url.appendingPathExtension("meta.json")
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try Data(jsonl.utf8).write(to: staging, options: .atomic)
            _ = try? FileManager.default.removeItem(at: url)
            try FileManager.default.moveItem(at: staging, to: url)
            if let metaData = try? JSONEncoder().encode(meta) {
                try? metaData.write(to: metaURL, options: .atomic)
            }
        } catch {
            _ = try? FileManager.default.removeItem(at: staging)
            throw .inferenceError("train: could not cache dataset shard at \(url.path): \(error.localizedDescription)")
        }
    }
}
