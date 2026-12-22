import Foundation

public enum PostizPayloadBuilder {
    public static let defaultMaxUploadBytes = 45 * 1024 * 1024
    public static let hardPostizUploadLimitBytes = 50 * 1024 * 1024
    public static let maxCadenceMinutes = 525_600
    public static let allowedMediaMimeTypes: Set<String> = [
        "image/jpeg", "image/png", "image/gif", "image/webp",
        "image/avif", "image/bmp", "image/tiff", "video/mp4",
    ]

    public static func sanitizeReasoningAndControlTokens(_ raw: String) -> String {
        var result = stripBlock(raw, openTag: "<think>", closeTag: "</think>", nested: true)
        result = stripBlock(result, openTag: "<thought>", closeTag: "</thought>", nested: true)
        let hasPipeClose = result.range(of: "<|/thought|>", options: .caseInsensitive) != nil
        result = stripBlock(result, openTag: "<|thought|>", closeTag: hasPipeClose ? "<|/thought|>" : "<|thought|>", nested: hasPipeClose)
        result = stripBlock(result, openTag: "<|channel>thought", closeTag: "<channel|>", nested: true)
        return stripControlTokens(stripUnmatchedClosers(result)).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func validateArtifactID(_ raw: String) throws(PostizError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              !trimmed.contains("/"),
              !trimmed.contains("\\"),
              !trimmed.contains(".."),
              let uuid = UUID(uuidString: trimmed) else {
            throw .invalidRequest(reason: "artifactID must be a valid UUID")
        }
        return uuid.uuidString.lowercased()
    }

    public static func normalizeMimeType(_ raw: String) -> String {
        raw.split(separator: ";").first?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
    }

    public static func splitThread(_ text: String, maxLength: Int) -> [String] {
        guard maxLength > 0 else { return [] }
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return [] }
        guard cleaned.count > maxLength else { return [cleaned] }
        var segments: [String] = []
        var current = ""
        var pendingPrefix = ""
        for (lineIndex, rawLine) in cleaned.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).enumerated() {
            if lineIndex > 0 && !current.isEmpty { pendingPrefix.append("\n") }
            appendLineWords(rawLine, maxLength: maxLength, segments: &segments, current: &current, pendingPrefix: &pendingPrefix)
        }
        if !current.isEmpty { segments.append(current) }
        return segments
    }

    public static func validateISO8601(_ value: String) throws(PostizError) -> Date {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw .invalidRequest(reason: "scheduledAtISO8601 must not be empty") }
        let withFractional = ISO8601DateFormatter()
        withFractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let parsed = withFractional.date(from: trimmed) { return parsed }
        let standard = ISO8601DateFormatter()
        standard.formatOptions = [.withInternetDateTime]
        if let parsed = standard.date(from: trimmed) { return parsed }
        throw .invalidRequest(reason: "scheduledAtISO8601 must be valid ISO-8601 timestamp")
    }

    public static func validateCadence(mode: PostizPublishMode, minCadenceMinutes: Int?, lastScheduledAtISO8601: String?) throws(PostizError) {
        guard case .schedule(let target) = mode,
              let minMinutes = minCadenceMinutes, minMinutes > 0 else { return }
        let (seconds, overflow) = minMinutes.multipliedReportingOverflow(by: 60)
        guard !overflow, minMinutes <= maxCadenceMinutes else {
            throw .invalidRequest(reason: "minCadenceMinutes exceeds maximum supported range")
        }
        guard let previous = lastScheduledAtISO8601, !previous.isEmpty else { return }
        let targetDate = try validateISO8601(target)
        let previousDate = try validateISO8601(previous)
        guard abs(targetDate.timeIntervalSince(previousDate)) >= Double(seconds) else {
            throw .cadenceViolation(minMinutes: minMinutes)
        }
    }

    public static func validateMediaPreUpload(byteCount: Int, mimeType: String, filename: String, maxBytes: Int = defaultMaxUploadBytes) throws(PostizError) {
        let limit = min(maxBytes, hardPostizUploadLimitBytes)
        guard byteCount > 0 else { throw .invalidRequest(reason: "media payload must not be empty") }
        guard byteCount <= limit else { throw .mediaTooLarge(bytes: byteCount, limitBytes: limit) }
        let normalizedMime = normalizeMimeType(mimeType)
        guard allowedMediaMimeTypes.contains(normalizedMime) else {
            throw .unsupportedMediaType(normalizedMime)
        }
        guard !filename.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequest(reason: "media filename must not be empty")
        }
    }

    public static func normalizedIntegrationIDs(_ ids: [String]) throws(PostizError) -> [String] {
        var seen: Set<String> = []
        var unique: [String] = []
        for raw in ids {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            if seen.insert(trimmed).inserted { unique.append(trimmed) }
        }
        guard !unique.isEmpty else { throw .invalidRequest(reason: "at least one integrationID is required") }
        return unique.sorted()
    }

    private static func appendLineWords(_ line: Substring, maxLength: Int, segments: inout [String], current: inout String, pendingPrefix: inout String) {
        for word in line.split(whereSeparator: \.isWhitespace) {
            let sep = current.isEmpty ? "" : (pendingPrefix.isEmpty ? " " : pendingPrefix)
            pendingPrefix = ""
            if word.count > maxLength {
                if !current.isEmpty { segments.append(current); current = "" }
                var start = word.startIndex
                while start < word.endIndex {
                    let end = word.index(start, offsetBy: maxLength, limitedBy: word.endIndex) ?? word.endIndex
                    if end < word.endIndex { segments.append(String(word[start ..< end])) } else { current = String(word[start ..< end]) }
                    start = end
                }
            } else if current.isEmpty {
                current = String(word)
            } else if current.count + sep.count + word.count <= maxLength {
                current += sep + word
            } else {
                segments.append(current)
                current = String(word)
            }
        }
    }

    private static func stripBlock(_ input: String, openTag: String, closeTag: String, nested: Bool) -> String {
        var result = ""
        var cursor = input.startIndex
        while cursor < input.endIndex {
            guard let openRange = input.range(of: openTag, options: .caseInsensitive, range: cursor ..< input.endIndex) else {
                result.append(contentsOf: input[cursor...])
                break
            }
            result.append(contentsOf: input[cursor ..< openRange.lowerBound])
            cursor = skipBlockEnd(input, from: openRange.upperBound, openTag: openTag, closeTag: closeTag, nested: nested)
        }
        return result
    }

    private static func skipBlockEnd(_ input: String, from start: String.Index, openTag: String, closeTag: String, nested: Bool) -> String.Index {
        guard nested else {
            return input.range(of: closeTag, options: .caseInsensitive, range: start ..< input.endIndex)?.upperBound ?? input.endIndex
        }
        var depth = 1
        var scan = start
        while depth > 0 && scan < input.endIndex {
            let nextOpen = input.range(of: openTag, options: .caseInsensitive, range: scan ..< input.endIndex)
            let nextClose = input.range(of: closeTag, options: .caseInsensitive, range: scan ..< input.endIndex)
            switch (nextOpen, nextClose) {
            case (let open?, let close?) where open.lowerBound < close.lowerBound:
                depth += 1
                scan = open.upperBound
            case (_, let close?):
                depth -= 1
                scan = close.upperBound
            default:
                return input.endIndex
            }
        }
        return scan
    }

    private static func stripUnmatchedClosers(_ input: String) -> String {
        let closers = ["</think>", "</thought>", "<|/thought|>", "<channel|>"]
        let latestEnd = closers.compactMap { input.range(of: $0, options: [.caseInsensitive, .backwards])?.upperBound }.max()
        return latestEnd.map { String(input[$0...]) } ?? input
    }

    private static func stripControlTokens(_ input: String) -> String {
        var result = ""
        var cursor = input.startIndex
        while cursor < input.endIndex {
            guard let start = input.range(of: "<|", range: cursor ..< input.endIndex) else {
                result.append(contentsOf: input[cursor...])
                break
            }
            result.append(contentsOf: input[cursor ..< start.lowerBound])
            if let pipeEnd = input.range(of: "|>", range: start.upperBound ..< input.endIndex) {
                cursor = pipeEnd.upperBound
            } else if let angleEnd = input.range(of: ">", range: start.upperBound ..< input.endIndex) {
                cursor = angleEnd.upperBound
            } else {
                cursor = input.endIndex
            }
        }
        return result
    }
}

extension PostizPayloadBuilder {
    private struct CanonicalPayloadEnvelope: Encodable {
        let integrationIDs: [String]
        let segments: [PostizPostSegment]
        let modeType: String
        let scheduledAt: String?
        let shortLink: Bool
        let tags: [String]
        let providerSettings: [String: PostizProviderSettings]
    }

    public static func scopeKey(pinnedBaseURL: String, principalID: String, idempotencyKey: String) -> String {
        CanonicalManifestDigest.sha256Hex(of: Data("\(pinnedBaseURL)|\(principalID)|\(idempotencyKey)".utf8))
    }

    public static func authorizationDigest(integrationIDs: [String], mode: PostizPublishMode, canonicalPayloadSHA256: String) -> String {
        let sortedIDs = Set(integrationIDs.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
            .filter { !$0.isEmpty }.sorted().joined(separator: ",")
        let scheduled = mode.scheduledAtISO8601 ?? ""
        return CanonicalManifestDigest.sha256Hex(of: Data("\(sortedIDs)|\(mode.wireType)|\(scheduled)|\(canonicalPayloadSHA256)".utf8))
    }

    public static func verifyAuthorization(mode: PostizPublishMode, integrationIDs: [String], canonicalPayloadSHA256: String, proof: PostizAuthorizationProof?) throws(PostizError) {
        if case .schedule(let at) = mode { _ = try validateISO8601(at) }
        guard mode.requiresExplicitAuthorization else { return }
        guard let proof, proof.confirmed else { throw .authorizationRequired(mode: mode.wireType) }
        let expected = authorizationDigest(integrationIDs: integrationIDs, mode: mode, canonicalPayloadSHA256: canonicalPayloadSHA256)
        guard proof.authorizationDigest == expected else { throw .authorizationMismatch }
    }

    public static func prepare(_ request: PostizPublishRequest, pinnedBaseURL: URL) throws(PostizError) -> PostizPreparedPublish {
        let integrationIDs = try normalizedIntegrationIDs(request.integrationIDs)
        try validateRequestInputs(request, integrationIDs: integrationIDs)
        let processedText = request.options.stripReasoning
            ? sanitizeReasoningAndControlTokens(request.text)
            : request.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !processedText.isEmpty else {
            throw .invalidRequest(reason: "post text must not be empty after sanitization")
        }
        let rawSegments = request.options.splitThread
            ? splitThread(processedText, maxLength: request.options.maxSegmentLength)
            : [processedText]
        let segments = rawSegments.enumerated().map { index, body in
            PostizPostSegment(content: body, image: index == 0 ? request.media : [])
        }
        let digest = try canonicalDigest(integrationIDs: integrationIDs, segments: segments, request: request)
        let fallbackKey = CanonicalManifestDigest.sha256Hex(
            of: Data("\(pinnedBaseURL.absoluteString)|\(request.accountID)|\(digest)".utf8)
        )
        let trimmedKey = request.idempotencyKey?.trimmingCharacters(in: .whitespacesAndNewlines)
        let idempotencyKey = (trimmedKey?.isEmpty == false) ? trimmedKey! : fallbackKey
        let authDigest = authorizationDigest(integrationIDs: integrationIDs, mode: request.mode, canonicalPayloadSHA256: digest)
        return PostizPreparedPublish(
            integrationIDs: integrationIDs,
            segments: segments,
            canonicalPayloadSHA256: digest,
            idempotencyKey: idempotencyKey,
            contentFingerprint: CanonicalManifestDigest.sha256Hex(of: Data(processedText.utf8)),
            authorizationDigest: authDigest
        )
    }

    public static func buildDryRunPreview(request: PostizPublishRequest, pinnedBaseURL: URL) throws(PostizError) -> PostizDryRunPreview {
        let prepared = try prepare(request, pinnedBaseURL: pinnedBaseURL)
        return PostizDryRunPreview(
            redactedHost: PostizEndpointPolicy.redactedHostDisplay(pinnedBaseURL),
            mode: request.mode,
            prepared: prepared,
            requiredAuthorizationDigest: request.mode.requiresExplicitAuthorization ? prepared.authorizationDigest : nil
        )
    }

    public static func redactErrorMessage(_ raw: String, secret: String? = nil) -> String {
        var sanitized = raw
        if let secret, !secret.isEmpty {
            sanitized = sanitized.replacingOccurrences(of: secret, with: "[REDACTED:postiz_key]")
        }
        return SecretRedactor.redact(sanitized)
    }

    private static func validateRequestInputs(_ request: PostizPublishRequest, integrationIDs: [String]) throws(PostizError) {
        if request.options.splitThread && request.options.maxSegmentLength <= 0 {
            throw .invalidRequest(reason: "maxSegmentLength must be greater than 0")
        }
        for id in integrationIDs {
            guard let settings = request.options.providerSettings[id] else {
                throw .invalidRequest(reason: "missing providerSettings.__type for integration \(id)")
            }
            try settings.validate()
        }
        for (_, settings) in request.options.providerSettings { try settings.validate() }
        for item in request.media {
            guard !item.path.lowercased().hasPrefix("data:") else {
                throw .invalidRequest(reason: "inline base64 data URIs are forbidden; pre-upload media first")
            }
        }
        if case .schedule(let at) = request.mode { _ = try validateISO8601(at) }
        try validateCadence(
            mode: request.mode,
            minCadenceMinutes: request.options.minCadenceMinutes,
            lastScheduledAtISO8601: request.options.lastScheduledAtISO8601
        )
    }

    private static func canonicalDigest(integrationIDs: [String], segments: [PostizPostSegment], request: PostizPublishRequest) throws(PostizError) -> String {
        let envelope = CanonicalPayloadEnvelope(
            integrationIDs: integrationIDs, segments: segments, modeType: request.mode.wireType,
            scheduledAt: request.mode.scheduledAtISO8601, shortLink: request.options.shortLink,
            tags: request.options.tags.sorted(), providerSettings: request.options.providerSettings
        )
        do throws(BasaltError) {
            return try CanonicalManifestDigest.sha256Hex(of: envelope)
        } catch {
            throw .invalidRequest(reason: "canonical payload encoding failed")
        }
    }
}

extension PostizPayloadBuilder {
    private static let defaultListWindowSeconds: TimeInterval = 30 * 86_400

    private struct WireTag: Encodable {
        let value: String
        let label: String
    }

    private struct WireCreateEnvelope: Encodable {
        let type: String
        let date: String
        let shortLink: Bool
        let tags: [WireTag]
        let posts: [WirePostTarget]
    }

    private struct WirePostTarget: Encodable {
        let integration: WireIntegrationRef
        let value: [PostizPostSegment]
        let settings: PostizProviderSettings
    }

    private struct WireIntegrationRef: Encodable {
        let id: String
    }

    private struct WireReceiptItem: Decodable {
        let postId: String?
        let id: String?
        let integration: String?
        let integrationId: String?
        let error: String?
    }

    private struct WirePostsWrapper: Decodable {
        let posts: [WireRemotePost]
    }

    private struct WireRemotePost: Decodable {
        let id: String
        let integrationID: String?
        let integration: WireRemoteIntegration?
        let content: String
        let state: String?
        let publishDate: String?
        let releaseURL: String?
    }

    private struct WireRemoteIntegration: Decodable {
        let id: String
    }

    public static func formatUTCISO8601(_ date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        return formatter.string(from: date)
    }

    public static func formatUTCISO8601(milliseconds: Int64) -> String {
        formatUTCISO8601(Date(timeIntervalSince1970: Double(milliseconds) / 1000.0))
    }

    public static func resolvedWireDate(for mode: PostizPublishMode, nowMs: Int64) -> String {
        switch mode {
        case .schedule(let timestamp): timestamp
        case .draft, .now: formatUTCISO8601(milliseconds: nowMs)
        }
    }

    public static func resolveListPostsWindow(startDate: String?, endDate: String?, nowMs: Int64) throws(PostizError) -> (startDate: String, endDate: String) {
        let now = Date(timeIntervalSince1970: Double(nowMs) / 1000.0)
        let parsedStart = try parseOptionalISO8601(startDate)
        let parsedEnd = try parseOptionalISO8601(endDate)
        let start: Date
        let end: Date
        switch (parsedStart, parsedEnd) {
        case (let s?, let e?):
            guard s <= e else { throw .invalidRequest(reason: "startDate must not be after endDate") }
            start = s
            end = e
        case (let s?, nil):
            start = s
            end = s > now ? s.addingTimeInterval(defaultListWindowSeconds) : now
        case (nil, let e?):
            end = e
            start = e.addingTimeInterval(-defaultListWindowSeconds)
        case (nil, nil):
            end = now
            start = now.addingTimeInterval(-defaultListWindowSeconds)
        }
        return (formatUTCISO8601(start), formatUTCISO8601(end))
    }

    public static func buildCreatePostBody(request: PostizPublishRequest, prepared: PostizPreparedPublish, nowMs: Int64) throws(PostizError) -> Data {
        var targets: [WirePostTarget] = []
        targets.reserveCapacity(prepared.integrationIDs.count)
        for id in prepared.integrationIDs {
            guard let settings = request.options.providerSettings[id] else {
                throw .invalidRequest(reason: "missing providerSettings.__type for integration \(id)")
            }
            try settings.validate()
            targets.append(WirePostTarget(integration: WireIntegrationRef(id: id), value: prepared.segments, settings: settings))
        }
        let envelope = WireCreateEnvelope(
            type: request.mode.wireType,
            date: resolvedWireDate(for: request.mode, nowMs: nowMs),
            shortLink: request.options.shortLink,
            tags: request.options.tags.map { WireTag(value: $0, label: $0) },
            posts: targets
        )
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return try encoder.encode(envelope)
        } catch {
            throw .invalidRequest(reason: "json encoding failed")
        }
    }

    private static func parseOptionalISO8601(_ raw: String?) throws(PostizError) -> Date? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        return try validateISO8601(trimmed)
    }
}

extension PostizPayloadBuilder {
    public static func isMediaReady(_ status: String) -> Bool {
        let lower = status.lowercased()
        return lower == "ready" || lower == "completed" || lower == "uploaded"
    }

    public static func terminalFailureError(
        for record: PostizReservationRecord,
        maxRetryAfterSeconds: Int
    ) -> PostizError {
        let codes = record.receipts.compactMap { receipt -> String? in
            if case .failed(let code) = receipt.status { return code }
            return nil
        }
        guard let first = codes.first else {
            return .unresolvedRequiresReconcile(reservationID: record.reservationID)
        }
        if codes.allSatisfy({ $0 == "rate_limited" }) {
            return .rateLimited(retryAfterSeconds: min(60, maxRetryAfterSeconds))
        }
        if first.hasPrefix("http_"), let status = Int(first.dropFirst(5)), (400 ... 499).contains(status) {
            return .upstreamRejected(status: status, redactedCode: first)
        }
        return .upstreamRejected(status: 502, redactedCode: first)
    }

    public static func mergeReceipts(requested: [PostizIntegrationReceipt], body: Data) -> [PostizIntegrationReceipt] {
        let items = (try? JSONDecoder().decode([WireReceiptItem].self, from: body)) ?? []
        var grouped: [String: [WireReceiptItem]] = [:]
        var ambiguousKeys: Set<String> = []
        for item in items {
            let first = trimmedNonEmpty(item.integration)
            let second = trimmedNonEmpty(item.integrationId)
            if let first, let second, first != second {
                ambiguousKeys.insert(first)
                ambiguousKeys.insert(second)
                continue
            }
            if let key = first ?? second { grouped[key, default: []].append(item) }
        }
        return requested.map { existing in
            guard !ambiguousKeys.contains(existing.integrationID),
                  let matches = grouped[existing.integrationID],
                  matches.count == 1 else {
                return PostizIntegrationReceipt(integrationID: existing.integrationID, status: .unresolved)
            }
            return resolveSingleReceipt(integrationID: existing.integrationID, item: matches[0])
        }
    }

    public static func parseRemotePosts(_ body: Data) throws(PostizError) -> [PostizRemotePostSummary] {
        let wire: [WireRemotePost]
        if let wrapped = try? JSONDecoder().decode(WirePostsWrapper.self, from: body) {
            wire = wrapped.posts
        } else if let direct = try? JSONDecoder().decode([WireRemotePost].self, from: body) {
            wire = direct
        } else {
            throw .upstreamRejected(status: 502, redactedCode: "invalid_posts_payload")
        }
        return wire.compactMap { item in
            let top = trimmedNonEmpty(item.integrationID)
            let nested = trimmedNonEmpty(item.integration?.id)
            if let top, let nested, top != nested { return nil }
            guard let id = trimmedNonEmpty(item.id), id.utf8.count <= 256,
                  let integrationID = top ?? nested else { return nil }
            return PostizRemotePostSummary(
                id: id,
                integrationID: integrationID,
                content: item.content,
                state: item.state ?? "unknown",
                publishDate: item.publishDate,
                releaseURL: item.releaseURL
            )
        }
    }

    public static func reconcileWindow(
        for record: PostizReservationRecord,
        nowMs: Int64
    ) -> (startDate: String, endDate: String) {
        if case .schedule(let targetRaw) = record.mode,
           let targetDate = try? validateISO8601(targetRaw) {
            return (
                formatUTCISO8601(targetDate.addingTimeInterval(-3600)),
                formatUTCISO8601(targetDate.addingTimeInterval(3600))
            )
        }
        let created = Date(timeIntervalSince1970: Double(record.createdAtMs) / 1000.0)
        let upper = Date(timeIntervalSince1970: Double(max(nowMs, record.createdAtMs)) / 1000.0)
        return (
            formatUTCISO8601(created.addingTimeInterval(-300)),
            formatUTCISO8601(upper.addingTimeInterval(300))
        )
    }

    public static func matchesRemotePost(
        _ post: PostizRemotePostSummary,
        integrationID: String,
        record: PostizReservationRecord
    ) -> Bool {
        guard let trimmedID = trimmedNonEmpty(post.id), trimmedID.utf8.count <= 256,
              post.integrationID == integrationID else { return false }
        let trimmed = post.content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard CanonicalManifestDigest.sha256Hex(of: Data(trimmed.utf8)) == record.contentFingerprint else {
            return false
        }
        guard let rawDate = post.publishDate,
              let postDate = try? validateISO8601(rawDate) else {
            return false
        }
        let createdDate = Date(timeIntervalSince1970: Double(record.createdAtMs) / 1000.0)
        let lowerState = post.state.lowercased()
        switch record.mode {
        case .draft:
            return lowerState == "draft" && abs(postDate.timeIntervalSince(createdDate)) <= 300
        case .schedule(let expectedAt):
            guard (lowerState == "queue" || lowerState == "scheduled"),
                  let expectedDate = try? validateISO8601(expectedAt) else {
                return false
            }
            return abs(postDate.timeIntervalSince(expectedDate)) < 1.0
        case .now:
            return (lowerState == "published" || lowerState == "queue") && abs(postDate.timeIntervalSince(createdDate)) <= 300
        }
    }

    private static func trimmedNonEmpty(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func resolveSingleReceipt(integrationID: String, item: WireReceiptItem) -> PostizIntegrationReceipt {
        let primaryID = trimmedNonEmpty(item.postId)
        let fallbackID = trimmedNonEmpty(item.id)
        if let primaryID, let fallbackID, primaryID != fallbackID {
            return PostizIntegrationReceipt(integrationID: integrationID, status: .unresolved)
        }
        let postID = primaryID ?? fallbackID
        let errorCode = trimmedNonEmpty(item.error)
        if postID != nil && errorCode != nil {
            return PostizIntegrationReceipt(integrationID: integrationID, status: .unresolved)
        }
        if let postID {
            return PostizIntegrationReceipt(integrationID: integrationID, status: .sent(postID: postID))
        }
        if let errorCode {
            return PostizIntegrationReceipt(integrationID: integrationID, status: .failed(redactedCode: redactErrorMessage(errorCode)))
        }
        return PostizIntegrationReceipt(integrationID: integrationID, status: .unresolved)
    }
}
