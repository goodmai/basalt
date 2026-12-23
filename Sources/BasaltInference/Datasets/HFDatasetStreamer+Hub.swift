import Foundation
import BasaltCore

extension HFDatasetStreamer {
    struct HubShardSelection: Sendable, Equatable {
        let files: [String]
        let config: String
        let split: String
    }

    struct HubFallbackResult: Sendable, Equatable {
        let jsonl: String
        let count: Int
        let config: String
        let split: String
    }

    private static let excludedJSONNames: Set<String> = [
        "dataset_infos.json", "dataset_info.json", "config.json",
        "tokenizer.json", "tokenizer_config.json", "meta.json",
    ]
    private static let knownSplitTokens: Set<String> = [
        "train", "validation", "val", "valid", "dev", "test", "eval",
    ]

    static func resolveHubRevisionSHA(_ revision: String, ctx: RemoteFetchContext) async throws(BasaltError) -> String {
        guard let encodedRev = encodeHubPath(revision) else {
            throw .invalidRequestStructure(details: "train: invalid dataset revision \(revision)")
        }
        guard let url = URL(string: "\(hubBase)/api/datasets/\(ctx.repo)/revision/\(encodedRev)") else {
            throw .invalidRequestStructure(details: "train: invalid Hub revision URL for \(ctx.repo)")
        }
        let response = try await sendWithRetry(url: url, ctx: ctx, maxBytes: ctx.limits.maxTreeBytes)
        guard response.statusCode == 200 else {
            throw httpError(status: response.statusCode, repo: ctx.repo, data: response.data)
        }
        guard let root = (try? JSONSerialization.jsonObject(with: response.data)) as? [String: Any],
              let sha = (root["sha"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !sha.isEmpty else {
            throw .inferenceError("train: Hugging Face Hub revision lookup returned no commit SHA for \(ctx.repo)@\(revision)")
        }
        return sha
    }

    static func fetchFromHubFallback(_ ctx: RemoteFetchContext) async throws(BasaltError) -> HubFallbackResult {
        let revision = ctx.resolvedRevisionSHA ?? ctx.spec.resolvedRevision ?? "main"
        guard let encodedRev = encodeHubPath(revision) else {
            throw .invalidRequestStructure(details: "train: invalid dataset revision \(revision)")
        }
        let entries = try await fetchHubTreeEntries(encodedRev: encodedRev, ctx: ctx)
        let dataFiles = extractDataFiles(from: entries)
        let selection = try selectHubShards(
            dataFiles,
            subset: ctx.spec.resolvedSubset,
            split: ctx.spec.resolvedSplit,
            repo: ctx.repo
        )
        let downloaded = try await downloadHubShards(selection.files, encodedRev: encodedRev, revision: revision, ctx: ctx)
        return HubFallbackResult(jsonl: downloaded.jsonl, count: downloaded.count, config: selection.config, split: selection.split)
    }

    private static func fetchHubTreeEntries(encodedRev: String, ctx: RemoteFetchContext) async throws(BasaltError) -> [[String: Any]] {
        var comps = URLComponents(string: "\(hubBase)/api/datasets/\(ctx.repo)/tree/\(encodedRev)")
        comps?.queryItems = [URLQueryItem(name: "recursive", value: "true")]
        guard let initialURL = comps?.url else {
            throw .invalidRequestStructure(details: "train: invalid Hub tree URL for \(ctx.repo)")
        }
        var currentURL: URL? = initialURL
        var visited: Set<String> = []
        var allEntries: [[String: Any]] = []
        var pages = 0
        while let url = currentURL {
            do { try Task.checkCancellation() } catch { throw .cancelled }
            guard pages < ctx.limits.maxTreePages else {
                throw .invalidRequestStructure(details: "train: Hugging Face Hub tree pagination exceeded \(ctx.limits.maxTreePages) pages for \(ctx.repo)")
            }
            guard visited.insert(url.absoluteString).inserted else { break }
            let resp = try await sendWithRetry(url: url, ctx: ctx, maxBytes: ctx.limits.maxTreeBytes)
            guard resp.statusCode == 200 else {
                throw httpError(status: resp.statusCode, repo: ctx.repo, data: resp.data)
            }
            guard let page = (try? JSONSerialization.jsonObject(with: resp.data)) as? [[String: Any]] else {
                throw .inferenceError("train: invalid Hugging Face Hub tree listing for \(ctx.repo)")
            }
            allEntries.append(contentsOf: page)
            pages += 1
            currentURL = try nextTrustedTreeURL(from: resp)
        }
        return allEntries
    }

    static func nextTrustedTreeURL(from response: CorpusHTTPResponse) throws(BasaltError) -> URL? {
        guard let linkHeader = response.headerValue("Link"), !linkHeader.isEmpty else { return nil }
        for part in linkHeader.split(separator: ",") {
            let segments = part.split(separator: ";").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            guard segments.count >= 2 else { continue }
            let isNext = segments.dropFirst().contains { seg in
                let lower = seg.lowercased()
                return lower == "rel=\"next\"" || lower == "rel=next"
            }
            guard isNext else { continue }
            var raw = segments[0]
            guard raw.hasPrefix("<"), raw.hasSuffix(">") else {
                throw .inferenceError("train: malformed Hugging Face tree pagination link")
            }
            raw.removeFirst()
            raw.removeLast()
            guard let url = URL(string: raw),
                  url.scheme?.lowercased() == "https",
                  url.host?.lowercased() == "huggingface.co",
                  url.path.hasPrefix("/api/datasets/") else {
                throw .inferenceError("train: untrusted Hugging Face tree pagination link")
            }
            return url
        }
        return nil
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
}

extension HFDatasetStreamer {
    static func selectHubShards(
        _ paths: [String],
        subset: String?,
        split: String?,
        repo: String = ""
    ) throws(BasaltError) -> HubShardSelection {
        guard !paths.isEmpty else {
            throw .invalidRequestStructure(details: "train: Hugging Face dataset \(repo) has no .jsonl or .json files for direct Hub fallback")
        }
        let subToken = subset?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let splitToken = split?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        var candidates = paths
        let resolvedConfig: String
        if let sub = subToken, !sub.isEmpty {
            let matched = candidates.filter { pathTokens(of: $0).contains(sub) }
            if !matched.isEmpty {
                candidates = matched
            } else if sub != "default" {
                throw .invalidRequestStructure(details: "train: no Hub shards match subset '\(sub)' in \(repo)")
            }
            resolvedConfig = sub
        } else {
            resolvedConfig = "default"
        }
        if let sp = splitToken, !sp.isEmpty {
            let matched = candidates.filter { pathTokens(of: $0).contains(sp) }
            guard !matched.isEmpty else {
                throw .invalidRequestStructure(details: "train: no Hub shards match subset '\(resolvedConfig)' and split '\(sp)' in \(repo)")
            }
            try ensureUnambiguousImplicitSubset(matched, subset: subToken, split: sp, matchedExplicitSubset: matched.count < paths.count && subToken != nil && subToken != "default", repo: repo)
            return HubShardSelection(files: matched, config: resolvedConfig, split: sp)
        }
        let trainFiles = candidates.filter { pathTokens(of: $0).contains("train") }
        if !trainFiles.isEmpty {
            try ensureUnambiguousImplicitSubset(trainFiles, subset: subToken, split: "train", matchedExplicitSubset: candidates.count < paths.count && subToken != nil && subToken != "default", repo: repo)
            return HubShardSelection(files: trainFiles, config: resolvedConfig, split: "train")
        }
        let hasOtherSplit = candidates.contains { pathTokens(of: $0).contains(where: isRecognizedSplitToken) }
        if hasOtherSplit {
            throw .invalidRequestStructure(details: "train: Hub fallback for \(repo) found non-train splits only; pass --split explicitly")
        }
        try ensureUnambiguousImplicitSubset(candidates, subset: subToken, split: nil, matchedExplicitSubset: candidates.count < paths.count && subToken != nil && subToken != "default", repo: repo)
        return HubShardSelection(files: candidates, config: resolvedConfig, split: "default")
    }

    private static func ensureUnambiguousImplicitSubset(
        _ files: [String],
        subset: String?,
        split: String?,
        matchedExplicitSubset: Bool,
        repo: String
    ) throws(BasaltError) {
        if matchedExplicitSubset { return }
        if let subset, !subset.isEmpty, subset != "default" { return }
        if subset == "default" && files.allSatisfy({ pathTokens(of: $0).contains("default") }) { return }
        let groups = Set(files.map { implicitSubsetGroup(for: $0, activeSplit: split) })
        if groups.count > 1 {
            let names = groups.sorted().joined(separator: ", ")
            throw .invalidRequestStructure(details: "train: ambiguous Hub shard groups (\(names)) in \(repo); pass --subset explicitly")
        }
    }

    private static func implicitSubsetGroup(for path: String, activeSplit: String?) -> String {
        let lower = path.lowercased()
        let parts = lower.split(separator: "/")
        let rawDir = parts.count >= 2 ? parts.dropLast().joined(separator: "/") : ""
        let dir = ["data", "datasets", "shards"].contains(rawDir) ? "" : rawDir
        var base = String(parts.last ?? "")
        if base.hasSuffix(".jsonl") {
            base.removeLast(6)
        } else if base.hasSuffix(".json") {
            base.removeLast(5)
        }
        let prefix = base
            .split(whereSeparator: { $0 == "-" || $0 == "." || $0 == " " })
            .map(String.init)
            .filter { token in
                let normalized = numericSuffixPrefix(token).flatMap { $0 == "split" ? nil : $0 } ?? token
                if let activeSplit, normalized == activeSplit { return false }
                if token == "of" || token == "part" || token.allSatisfy({ $0.isNumber }) { return false }
                return true
            }
            .joined(separator: "-")
        return "\(dir)|\(prefix)"
    }

    static func pathTokens(of path: String) -> Set<String> {
        var lower = path.lowercased()
        if lower.hasSuffix(".jsonl") {
            lower.removeLast(6)
        } else if lower.hasSuffix(".json") {
            lower.removeLast(5)
        }
        var tokens: Set<String> = []
        for segment in lower.split(separator: "/") {
            let seg = String(segment)
            tokens.insert(seg)
            for piece in seg.split(whereSeparator: { $0 == "-" || $0 == "." || $0 == " " }) {
                let p = String(piece)
                tokens.insert(p)
                if let prefix = numericSuffixPrefix(p), prefix != "split" {
                    tokens.insert(prefix)
                }
            }
        }
        return tokens
    }

    private static func numericSuffixPrefix(_ token: String) -> String? {
        guard let idx = token.lastIndex(of: "_") else { return nil }
        let suffix = token[token.index(after: idx)...]
        let prefix = token[..<idx]
        guard !prefix.isEmpty, !suffix.isEmpty, suffix.allSatisfy({ $0.isNumber }) else { return nil }
        return String(prefix)
    }

    private static func isRecognizedSplitToken(_ token: String) -> Bool {
        if knownSplitTokens.contains(token) { return true }
        return numericSuffixPrefix(token) == "split"
    }
}

extension HFDatasetStreamer {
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
            if file.lowercased().hasSuffix(".jsonl") {
                try await streamJSONLShard(url: url, file: file, ctx: ctx, buffer: &buffer, seen: &seen, kept: &kept)
            } else {
                try await fetchJSONShard(url: url, file: file, ctx: ctx, buffer: &buffer, seen: &seen, kept: &kept)
            }
            ctx.onProgress(kept, ctx.targetFetch)
            if kept >= ctx.targetFetch { break }
        }
        guard kept > 0 else {
            throw .invalidRequestStructure(details: "train: Hub fallback for \(ctx.repo)@\(revision) returned 0 usable rows")
        }
        return (String(decoding: buffer, as: UTF8.self), kept)
    }

    private static func streamJSONLShard(
        url: URL,
        file: String,
        ctx: RemoteFetchContext,
        buffer: inout Data,
        seen: inout Int,
        kept: inout Int
    ) async throws(BasaltError) {
        var attempt = 0
        while true {
            let request = makeAuthorizedRequest(url: url, authToken: ctx.authToken)
            let response: CorpusHTTPResponse
            do {
                response = try await ctx.transport.streamLines(
                    request,
                    maxBytes: ctx.limits.maxJSONLStreamBytes,
                    maxLineBytes: ctx.limits.maxLineBytes
                ) { rawLine in
                    try appendStreamedLine(rawLine, file: file, ctx: ctx, buffer: &buffer, seen: &seen, kept: &kept)
                }
            } catch let basaltError as BasaltError {
                throw basaltError
            } catch let limitError as CorpusTransferLimitError {
                throw mapTransferLimitError(limitError, repo: ctx.repo)
            } catch is CancellationError {
                throw .cancelled
            } catch {
                throw .inferenceError("train: failed streaming Hugging Face shard \(file) from \(ctx.repo): \(error.localizedDescription)")
            }
            if response.statusCode == 200 { return }
            if !(try await waitIfRetryable(response: response, attempt: attempt, ctx: ctx)) {
                throw httpError(status: response.statusCode, repo: ctx.repo, data: response.data)
            }
            attempt += 1
        }
    }

    private static func appendStreamedLine(
        _ rawLine: String,
        file: String,
        ctx: RemoteFetchContext,
        buffer: inout Data,
        seen: inout Int,
        kept: inout Int
    ) throws -> Bool {
        let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return true }
        guard let obj = (try? JSONSerialization.jsonObject(with: Data(trimmed.utf8))) as? [String: Any] else {
            throw BasaltError.invalidRequestStructure(details: "train: Hub shard \(file) in \(ctx.repo) contains invalid JSONL line")
        }
        if seen < ctx.spec.offset {
            seen += 1
            return true
        }
        if kept >= ctx.targetFetch { return false }
        if let encoded = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) {
            buffer.append(encoded)
            buffer.append(0x0A)
            kept += 1
        }
        seen += 1
        return kept < ctx.targetFetch
    }

    private static func fetchJSONShard(
        url: URL,
        file: String,
        ctx: RemoteFetchContext,
        buffer: inout Data,
        seen: inout Int,
        kept: inout Int
    ) async throws(BasaltError) {
        let resp = try await sendWithRetry(url: url, ctx: ctx, maxBytes: ctx.limits.maxJSONShardBytes)
        guard resp.statusCode == 200 else {
            throw httpError(status: resp.statusCode, repo: ctx.repo, data: resp.data)
        }
        let rows = try parseJSONShard(resp.data, fileName: file, repo: ctx.repo)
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
    }

    private static func parseJSONShard(_ data: Data, fileName: String, repo: String) throws(BasaltError) -> [[String: Any]] {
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
}
