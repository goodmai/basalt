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
    private static let excludedJSONNames: Set<String> = [
        "dataset_infos.json", "dataset_info.json", "config.json",
        "tokenizer.json", "tokenizer_config.json", "meta.json",
    ]

    static func fetchFromDatasetsServer(_ ctx: RemoteFetchContext) async throws(BasaltError) -> ServerOutcome {
        let resolved = try await resolveConfigAndSplit(ctx)
        guard let (config, split) = resolved else { return .fallbackNeeded }
        guard let (jsonl, count) = try await streamRowsJSONL(ctx, config: config, split: split) else {
            return .fallbackNeeded
        }
        return .rows(jsonl: jsonl, count: count, config: config, split: split)
    }

    private static func resolveConfigAndSplit(_ ctx: RemoteFetchContext) async throws(BasaltError) -> (config: String, split: String)? {
        let preferredSubset = ctx.spec.resolvedSubset
        let preferredSplit = ctx.spec.resolvedSplit
        if let preferredSubset, let preferredSplit {
            return (preferredSubset, preferredSplit)
        }
        var items = [URLQueryItem(name: "dataset", value: ctx.repo)]
        if let revision = ctx.spec.resolvedRevision {
            items.append(URLQueryItem(name: "revision", value: revision))
        }
        var comps = URLComponents(string: "\(serverBase)/splits")
        comps?.queryItems = items
        guard let url = comps?.url else {
            throw .invalidRequestStructure(details: "train: invalid dataset identifier \(ctx.repo)")
        }
        let response = try await sendWithRetry(url: url, ctx: ctx)
        if fallbackStatuses.contains(response.statusCode) { return nil }
        guard response.statusCode == 200 else {
            throw httpError(status: response.statusCode, repo: ctx.repo, data: response.data)
        }
        guard let root = (try? JSONSerialization.jsonObject(with: response.data)) as? [String: Any],
              let splits = root["splits"] as? [[String: Any]], !splits.isEmpty else {
            return (preferredSubset ?? "default", preferredSplit ?? "train")
        }
        let matched = splits.first { entry in
            let cfg = entry["config"] as? String
            let sp = entry["split"] as? String
            return (preferredSubset == nil || cfg == preferredSubset) && (preferredSplit == nil || sp == preferredSplit)
        } ?? splits[0]
        return (preferredSubset ?? (matched["config"] as? String) ?? "default", preferredSplit ?? (matched["split"] as? String) ?? "train")
    }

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
            var items = [
                URLQueryItem(name: "dataset", value: ctx.repo),
                URLQueryItem(name: "config", value: config),
                URLQueryItem(name: "split", value: split),
                URLQueryItem(name: "offset", value: String(currentOffset)),
                URLQueryItem(name: "length", value: String(length)),
            ]
            if let revision = ctx.spec.resolvedRevision {
                items.append(URLQueryItem(name: "revision", value: revision))
            }
            var comps = URLComponents(string: "\(serverBase)/rows")
            comps?.queryItems = items
            guard let url = comps?.url else { break }
            let response = try await sendWithRetry(url: url, ctx: ctx)
            if fallbackStatuses.contains(response.statusCode) && count == 0 { return nil }
            guard response.statusCode == 200 else {
                throw httpError(status: response.statusCode, repo: ctx.repo, data: response.data)
            }
            guard let root = (try? JSONSerialization.jsonObject(with: response.data)) as? [String: Any],
                  let page = root["rows"] as? [[String: Any]], !page.isEmpty else {
                break
            }
            for item in page {
                let rowObj = (item["row"] as? [String: Any]) ?? item
                if let encoded = try? JSONSerialization.data(withJSONObject: rowObj, options: [.sortedKeys]) {
                    buffer.append(encoded)
                    buffer.append(0x0A)
                    count += 1
                }
            }
            ctx.onProgress(count, ctx.targetFetch)
            currentOffset += page.count
            if page.count < length { break }
        }
        guard count > 0 else {
            throw .invalidRequestStructure(details: "train: dataset \(ctx.repo) (\(config)/\(split)) returned 0 rows")
        }
        return (String(decoding: buffer, as: UTF8.self), count)
    }
}

extension HFDatasetStreamer {
    static func fetchFromHubFallback(_ ctx: RemoteFetchContext) async throws(BasaltError) -> (jsonl: String, count: Int) {
        let revision = ctx.spec.resolvedRevision ?? "main"
        guard let encodedRev = encodeHubPath(revision) else {
            throw .invalidRequestStructure(details: "train: invalid dataset revision \(revision)")
        }
        guard let treeURL = URL(string: "\(hubBase)/api/datasets/\(ctx.repo)/tree/\(encodedRev)") else {
            throw .invalidRequestStructure(details: "train: invalid Hub tree URL for \(ctx.repo)")
        }
        let treeResp = try await sendWithRetry(url: treeURL, ctx: ctx)
        guard treeResp.statusCode == 200 else {
            throw httpError(status: treeResp.statusCode, repo: ctx.repo, data: treeResp.data)
        }
        guard let entries = (try? JSONSerialization.jsonObject(with: treeResp.data)) as? [[String: Any]] else {
            throw .inferenceError("train: invalid Hugging Face Hub tree listing for \(ctx.repo)@\(revision)")
        }
        let files = selectHubShards(extractDataFiles(from: entries), subset: ctx.spec.resolvedSubset, split: ctx.spec.resolvedSplit)
        guard !files.isEmpty else {
            throw .invalidRequestStructure(details: "train: Hugging Face dataset \(ctx.repo)@\(revision) has no .jsonl or .json files for direct Hub fallback")
        }
        return try await downloadHubShards(files, encodedRev: encodedRev, revision: revision, ctx: ctx)
    }

    private static func downloadHubShards(
        _ files: [String],
        encodedRev: String,
        revision: String,
        ctx: RemoteFetchContext
    ) async throws(BasaltError) -> (jsonl: String, count: Int) {
        var buffer = Data()
        var seen = 0
        var kept = 0
        for file in files {
            do { try Task.checkCancellation() } catch { throw .cancelled }
            guard let encodedFile = encodeHubPath(file),
                  let url = URL(string: "\(hubBase)/datasets/\(ctx.repo)/resolve/\(encodedRev)/\(encodedFile)") else {
                continue
            }
            let resp = try await sendWithRetry(url: url, ctx: ctx)
            guard resp.statusCode == 200 else {
                throw httpError(status: resp.statusCode, repo: ctx.repo, data: resp.data)
            }
            let rows = try parseHubShard(resp.data, fileName: file, repo: ctx.repo)
            for row in rows {
                if seen < ctx.spec.offset {
                    seen += 1
                    continue
                }
                if kept >= ctx.targetFetch { break }
                if let encoded = try? JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]) {
                    buffer.append(encoded)
                    buffer.append(0x0A)
                    kept += 1
                }
                seen += 1
            }
            ctx.onProgress(kept, ctx.targetFetch)
            if kept >= ctx.targetFetch { break }
        }
        guard kept > 0 else {
            throw .invalidRequestStructure(details: "train: Hub fallback for \(ctx.repo)@\(revision) returned 0 usable rows")
        }
        return (String(decoding: buffer, as: UTF8.self), kept)
    }

    private static func extractDataFiles(from entries: [[String: Any]]) -> [String] {
        var files: [String] = []
        for entry in entries {
            if let type = entry["type"] as? String, type != "file" { continue }
            guard let path = entry["path"] as? String, !path.isEmpty, isSafeRelativePath(path) else { continue }
            let lower = path.lowercased()
            let base = URL(fileURLWithPath: lower).lastPathComponent
            guard lower.hasSuffix(".jsonl") || (lower.hasSuffix(".json") && !excludedJSONNames.contains(base)) else {
                continue
            }
            files.append(path)
        }
        return files.sorted()
    }

    static func selectHubShards(_ paths: [String], subset: String?, split: String?) -> [String] {
        let subToken = subset?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let splitToken = split?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let hasSub = subToken.map { !$0.isEmpty } ?? false
        let hasSplit = splitToken.map { !$0.isEmpty } ?? false
        if hasSub, hasSplit, let sub = subToken, let sp = splitToken {
            let both = paths.filter { shardMatches($0, token: sub) && shardMatches($0, token: sp) }
            if !both.isEmpty { return both }
        }
        if hasSplit, let sp = splitToken {
            let matched = paths.filter { shardMatches($0, token: sp) }
            if !matched.isEmpty { return matched }
        }
        if hasSub, let sub = subToken {
            let matched = paths.filter { shardMatches($0, token: sub) }
            if !matched.isEmpty { return matched }
        }
        return paths
    }

    private static func shardMatches(_ path: String, token: String) -> Bool {
        let lower = path.lowercased()
        let parts = lower.split(whereSeparator: { !$0.isLetter && !$0.isNumber })
        if parts.contains(where: { $0 == token || $0.hasPrefix(token) }) { return true }
        return false
    }

    private static func parseHubShard(_ data: Data, fileName: String, repo: String) throws(BasaltError) -> [[String: Any]] {
        let lower = fileName.lowercased()
        if lower.hasSuffix(".jsonl") {
            return try NemotronRowMapper.parseJSONLines(String(decoding: data, as: UTF8.self))
        }
        guard let obj = try? JSONSerialization.jsonObject(with: data) else {
            throw .invalidRequestStructure(details: "train: Hub shard \(fileName) in \(repo) is not valid JSON")
        }
        if let array = obj as? [[String: Any]] { return array }
        if let dict = obj as? [String: Any] {
            if let rows = dict["rows"] as? [[String: Any]] {
                return rows.map { ($0["row"] as? [String: Any]) ?? $0 }
            }
            if let rows = dict["data"] as? [[String: Any]] { return rows }
            return [dict]
        }
        throw .invalidRequestStructure(details: "train: Hub shard \(fileName) in \(repo) must be a JSON array or object")
    }
}

extension HFDatasetStreamer {
    static func sendWithRetry(url: URL, ctx: RemoteFetchContext) async throws(BasaltError) -> CorpusHTTPResponse {
        var attempt = 0
        while true {
            var request = URLRequest(url: url)
            request.timeoutInterval = 60
            if let authToken = ctx.authToken, !authToken.isEmpty {
                request.setValue("Bearer \(authToken)", forHTTPHeaderField: "Authorization")
            }
            let response: CorpusHTTPResponse
            do {
                response = try await ctx.transport.fetchResponse(request)
            } catch is CancellationError {
                throw .cancelled
            } catch {
                throw .inferenceError("train: failed fetching Hugging Face dataset \(ctx.repo): \(error.localizedDescription)")
            }
            let shouldRetry = (response.statusCode == 429 || ((500 ... 599).contains(response.statusCode) && response.statusCode != 501))
                && attempt < maxRetries
            guard shouldRetry else { return response }
            let delay = retryDelay(for: response, attempt: attempt)
            do {
                try Task.checkCancellation()
                try await ctx.sleeper(delay)
            } catch is CancellationError {
                throw .cancelled
            } catch {
                throw .inferenceError("train: retry wait failed for \(ctx.repo): \(error.localizedDescription)")
            }
            attempt += 1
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

    private static func isSafeRelativePath(_ path: String) -> Bool {
        if path.hasPrefix("/") { return false }
        return !path.split(separator: "/").contains("..")
    }

    private static func encodeHubPath(_ raw: String) -> String? {
        guard isSafeRelativePath(raw), !raw.isEmpty else { return nil }
        var allowed = CharacterSet.urlPathAllowed
        allowed.remove(charactersIn: "?#%")
        return raw.addingPercentEncoding(withAllowedCharacters: allowed)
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
        let revision = ctx.spec.resolvedRevision
        let config = ctx.spec.resolvedSubset ?? "*"
        let split = ctx.spec.resolvedSplit ?? "*"
        let offset = ctx.spec.offset
        let key = (revision == nil && offset == 0)
            ? "\(ctx.repo)|\(config)|\(split)|\(ctx.targetFetch)"
            : "\(ctx.repo)|\(revision ?? "default")|\(config)|\(split)|\(offset)|\(ctx.targetFetch)"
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
