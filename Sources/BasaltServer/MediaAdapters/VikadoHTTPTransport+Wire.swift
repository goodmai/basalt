import BasaltCore
import Foundation

private struct StockJobError: Decodable, Sendable {
    let code: String
    let message: String
}

private struct StockJobStatus: Decodable, Sendable {
    let jobID: String
    let status: String
    let progress: Double
    let error: StockJobError?

    enum CodingKeys: String, CodingKey {
        case jobID = "job_id"
        case status, progress, error
    }

    func toRemoteResponse() -> VikadoRemoteJobResponse {
        let errorText = error.map { "\($0.code): \($0.message)" }
        return VikadoRemoteJobResponse(jobID: jobID, phase: status, progress: progress, error: errorText)
    }
}

extension URLSessionVikadoTransport {
    static func isValidProgress(_ value: Double) -> Bool {
        value.isFinite && (0.0 ... 1.0).contains(value)
    }

    static func parseVersionResponse(_ data: Data) throws(VikadoError) -> VikadoVersionInfo {
        let trimmed = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .providerFailed(status: 502, reason: "empty /api/v1/version response")
        }
        if trimmed.hasPrefix("{") {
            do {
                return try JSONDecoder().decode(VikadoVersionInfo.self, from: data)
            } catch {
                throw .providerFailed(status: 502, reason: "invalid /api/v1/version response")
            }
        }
        let validPlain = trimmed.count <= 64 && trimmed.unicodeScalars.allSatisfy {
            (0x21 ... 0x7E).contains($0.value)
        }
        guard validPlain else {
            throw .providerFailed(status: 502, reason: "invalid /api/v1/version plain-text response")
        }
        let schema = trimmed == "0.1.0" ? 1 : 0
        return VikadoVersionInfo(packageVersion: trimmed, projectSchemaVersion: schema)
    }

    static func makeMultipartBody(
        boundary: String,
        fieldName: String,
        filename: String,
        contentType: String,
        data: Data
    ) -> Data {
        let safeFile = sanitizeMultipartValue(URL(fileURLWithPath: filename).lastPathComponent, fallback: "asset.bin")
        let safeType = sanitizeMultipartValue(contentType, fallback: "application/octet-stream")
        var body = Data()
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"\(fieldName)\"; filename=\"\(safeFile)\"\r\n".utf8))
        body.append(Data("Content-Type: \(safeType)\r\n\r\n".utf8))
        body.append(data)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        return body
    }

    static func sanitizeMultipartValue(_ raw: String, fallback: String) -> String {
        let filtered = raw.unicodeScalars.filter {
            $0.value >= 0x20 && $0.value != 0x7F && $0 != "\"" && $0 != "\\" && $0 != "\r" && $0 != "\n"
        }
        let cleaned = String(String.UnicodeScalarView(filtered)).trimmingCharacters(in: .whitespacesAndNewlines)
        return cleaned.isEmpty ? fallback : cleaned
    }

    static func decodeRemoteStatus(from data: Data, expectedJobID: String) -> VikadoRemoteJobResponse? {
        guard let stock = try? JSONDecoder().decode(StockJobStatus.self, from: data),
              stock.jobID == expectedJobID,
              isValidProgress(stock.progress),
              mapStockPhase(stock.status) != nil else {
            return nil
        }
        return stock.toRemoteResponse()
    }

    static func decodeSSEEvent(_ data: Data, expectedJobID: String) throws(VikadoError) -> VikadoProgressEvent {
        guard let stock = try? JSONDecoder().decode(StockJobStatus.self, from: data) else {
            throw .providerFailed(status: 502, reason: "invalid SSE job status payload")
        }
        guard stock.jobID == expectedJobID else {
            throw .providerFailed(status: 502, reason: "SSE event job_id mismatch")
        }
        guard isValidProgress(stock.progress) else {
            throw .providerFailed(status: 502, reason: "SSE progress value out of bounds")
        }
        guard let phase = mapStockPhase(stock.status) else {
            throw .providerFailed(status: 502, reason: "unknown SSE job status '\(stock.status)'")
        }
        let message = stock.error.map { "\($0.code): \($0.message)" }
        return VikadoProgressEvent(jobID: stock.jobID, phase: phase, progress: stock.progress, message: message)
    }

    static func mapStockPhase(_ raw: String) -> VikadoJobPhase? {
        switch raw.lowercased() {
        case "created", "queued", "rendering": .observeSSE
        case "done", "completed", "ready": .verifiedDownload
        case "failed", "error": .failed
        case "canceled", "cancelled": .cancelled
        default: nil
        }
    }
}

extension URLSessionVikadoTransport {
    static func readBoundedBytes(_ bytes: URLSession.AsyncBytes, maxBytes: Int64) async throws(VikadoError) -> Data {
        try await readBoundedData(
            bytes,
            maxBytes: maxBytes,
            overflow: .invalidDownloadedMedia(reason: "downloaded MP4 exceeds maxDownloadBytes")
        )
    }

    static func readBoundedControlBytes(_ bytes: URLSession.AsyncBytes, maxBytes: Int64) async throws(VikadoError) -> Data {
        try await readBoundedData(
            bytes,
            maxBytes: maxBytes,
            overflow: .providerFailed(status: 502, reason: "control response exceeds byte limit")
        )
    }

    private static func readBoundedData(
        _ bytes: URLSession.AsyncBytes,
        maxBytes: Int64,
        overflow: VikadoError
    ) async throws(VikadoError) -> Data {
        var data = Data()
        do {
            for try await byte in bytes {
                try Task.checkCancellation()
                guard Int64(data.count) < maxBytes else {
                    throw overflow
                }
                data.append(byte)
            }
            return data
        } catch let error as VikadoError {
            throw error
        } catch {
            throw .providerUnavailable(reason: error.localizedDescription)
        }
    }

    static func readBoundedSSELines(
        _ bytes: URLSession.AsyncBytes,
        maxLineBytes: Int,
        onLine: (String) throws -> Void
    ) async throws {
        var lineBuffer = Data()
        for try await byte in bytes {
            try Task.checkCancellation()
            if byte == 0x0A {
                try emitSSELine(lineBuffer, onLine: onLine)
                lineBuffer.removeAll(keepingCapacity: true)
                continue
            }
            guard lineBuffer.count < maxLineBytes else {
                throw VikadoError.providerFailed(status: 502, reason: "SSE line exceeds byte limit")
            }
            lineBuffer.append(byte)
        }
        if !lineBuffer.isEmpty {
            try emitSSELine(lineBuffer, onLine: onLine)
        }
    }

    private static func emitSSELine(_ buffer: Data, onLine: (String) throws -> Void) throws {
        let trimmed = buffer.last == 0x0D ? buffer.dropLast() : buffer[...]
        try onLine(String(decoding: trimmed, as: UTF8.self))
    }

    func makeRequest(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        path: String,
        method: String,
        auth: VikadoProxyAuth?,
        body: Data? = nil,
        contentType: String = "application/json"
    ) -> URLRequest {
        var req = URLRequest(url: endpoint.baseURL.appending(path: path))
        req.httpMethod = method
        req.httpBody = body
        req.cachePolicy = .reloadIgnoringLocalCacheData
        if body != nil { req.setValue(contentType, forHTTPHeaderField: "Content-Type") }
        if let auth, auth.isValid { req.setValue(auth.headerValue, forHTTPHeaderField: auth.headerName) }
        return req
    }

    func perform(
        _ request: URLRequest,
        maxBytes: Int64 = URLSessionVikadoTransport.maxControlResponseBytes
    ) async throws(VikadoError) -> (Data, Int) {
        let (bytes, response): (URLSession.AsyncBytes, URLResponse)
        do {
            (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
        } catch {
            throw .providerUnavailable(reason: error.localizedDescription)
        }
        guard let http = response as? HTTPURLResponse else {
            throw .providerFailed(status: 502, reason: "non-HTTP response")
        }
        if http.expectedContentLength > maxBytes {
            throw .providerFailed(status: 502, reason: "control response exceeds byte limit")
        }
        let data = try await Self.readBoundedControlBytes(bytes, maxBytes: maxBytes)
        return (data, http.statusCode)
    }
}
