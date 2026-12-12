import Foundation
import ImageIO
import BasaltCore

public enum HFEFileGuard {
    public static let maxDatasetBytes = 64 * 1024 * 1024
    public static let maxImageBytes = 16 * 1024 * 1024
    public static let maxImageAxis = 16_384
    public static let maxImagePixels = 67_108_864

    public static func readRegularFileNoFollow(at fileURL: URL, under root: URL?, maxBytes: Int) throws -> Data {
        let rawPath = fileURL.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw BenchmarkError.invalidResponse("unsafe file path '\(rawPath)'")
        }
        if let root {
            try verifyContainedNoSymlink(fileURL: fileURL, under: root)
        }
        let fd = Darwin.open(rawPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let detail = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw BenchmarkError.invalidResponse("failed to open '\(rawPath)': \(detail)")
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw BenchmarkError.invalidResponse("path '\(rawPath)' must be a regular file")
        }
        let fileSize = Int64(st.st_size)
        guard fileSize >= 0, fileSize <= Int64(maxBytes) else {
            throw BenchmarkError.invalidResponse("file '\(rawPath)' size \(fileSize) exceeds limit \(maxBytes)")
        }
        return try readExact(fd: fd, byteCount: Int(fileSize), path: rawPath)
    }

    public static func verifyContainedNoSymlink(fileURL: URL, under root: URL) throws {
        var rootStat = stat()
        let rootStd = root.standardizedFileURL
        guard Darwin.lstat(rootStd.path, &rootStat) == 0,
              (rootStat.st_mode & S_IFMT) == S_IFDIR else {
            throw BenchmarkError.invalidResponse("dataset root '\(rootStd.path)' must be a non-symlink directory")
        }
        let fileStd = fileURL.standardizedFileURL
        let prefix = rootStd.path.hasSuffix("/") ? rootStd.path : rootStd.path + "/"
        guard fileStd.path.hasPrefix(prefix) else {
            throw BenchmarkError.invalidResponse("path '\(fileURL.path)' escapes dataset root '\(rootStd.path)'")
        }
        let relative = String(fileStd.path.dropFirst(prefix.count))
        var cursor = rootStd
        for component in relative.split(separator: "/") {
            cursor = cursor.appendingPathComponent(String(component))
            var st = stat()
            guard Darwin.lstat(cursor.path, &st) == 0 else {
                throw BenchmarkError.invalidResponse("failed to stat '\(cursor.path)': \(String(cString: strerror(errno)))")
            }
            guard (st.st_mode & S_IFMT) != S_IFLNK else {
                throw BenchmarkError.invalidResponse("symbolic link rejected at '\(cursor.path)'")
            }
        }
    }

    public static func validateImageHeaderAndDetectMIME(_ data: Data, label: String) throws -> String {
        guard data.count >= 12 else {
            throw BenchmarkError.invalidResponse("image '\(label)' is truncated (\(data.count) bytes)")
        }
        let mime = try detectImageMIME(data, label: label)
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = (props[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let height = (props[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              width > 0, height > 0 else {
            throw BenchmarkError.invalidResponse("image '\(label)' header is unreadable or has zero dimensions")
        }
        guard width <= maxImageAxis, height <= maxImageAxis else {
            throw BenchmarkError.invalidResponse("image '\(label)' dimensions \(width)x\(height) exceed axis cap \(maxImageAxis)")
        }
        let (pixels, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, pixels <= maxImagePixels else {
            throw BenchmarkError.invalidResponse("image '\(label)' pixel count exceeds cap \(maxImagePixels)")
        }
        return mime
    }

    private static func detectImageMIME(_ data: Data, label: String) throws -> String {
        let bytes = Array(data.prefix(12))
        if bytes[0] == 0x89, bytes[1] == 0x50, bytes[2] == 0x4E, bytes[3] == 0x47 {
            return "image/png"
        }
        if bytes[0] == 0xFF, bytes[1] == 0xD8, bytes[2] == 0xFF {
            return "image/jpeg"
        }
        if bytes[0] == 0x52, bytes[1] == 0x49, bytes[2] == 0x46, bytes[3] == 0x46,
           bytes[8] == 0x57, bytes[9] == 0x45, bytes[10] == 0x42, bytes[11] == 0x50 {
            return "image/webp"
        }
        if bytes[0] == 0x47, bytes[1] == 0x49, bytes[2] == 0x46, bytes[3] == 0x38 {
            return "image/gif"
        }
        throw BenchmarkError.invalidResponse("image '\(label)' has unsupported file signature")
    }

    private static func readExact(fd: Int32, byteCount: Int, path: String) throws -> Data {
        if byteCount == 0 { return Data() }
        var buffer = Data(count: byteCount)
        var total = 0
        try buffer.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            while total < byteCount {
                let n = Darwin.read(fd, base.advanced(by: total), byteCount - total)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw BenchmarkError.invalidResponse("read failed for '\(path)': \(String(cString: strerror(errno)))")
                }
                if n == 0 { break }
                total += n
            }
        }
        if total < byteCount { buffer.removeSubrange(total ..< byteCount) }
        return buffer
    }
}

public enum HFEDatasetLoader {
    public static let smokePNGDataURI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

    private static func makeSmokePrompt(
        id: String, family: String, variant: Int, prompt: String, expected: String, imageURI: String?
    ) -> HFEPromptItem {
        let isImage = imageURI != nil
        var item = HFEPromptItem(
            promptID: id,
            familyID: family,
            prompt: prompt,
            expectedAnswer: expected,
            modality: isImage ? .image : .text,
            capability: isImage ? "visual_counting" : "basic_math"
        )
        item.variantIndex = variant
        item.imagePath = imageURI
        item.gradingKind = .numeric
        return item
    }

    public static let builtinSmokePrompts: [HFEPromptItem] = [
        makeSmokePrompt(
            id: "hfe-smoke-text-f01-v0", family: "hfe-smoke-text-f01", variant: 0,
            prompt: "What is 17 + 25? Reply with the number only.", expected: "42", imageURI: nil
        ),
        makeSmokePrompt(
            id: "hfe-smoke-text-f01-v1", family: "hfe-smoke-text-f01", variant: 1,
            prompt: "Compute the sum of 25 and 17. Reply with the number only.", expected: "42", imageURI: nil
        ),
        makeSmokePrompt(
            id: "hfe-smoke-text-f01-v2", family: "hfe-smoke-text-f01", variant: 2,
            prompt: "If you have 17 apples and receive 25 more, how many apples do you have in total? Reply with the number only.",
            expected: "42", imageURI: nil
        ),
        makeSmokePrompt(
            id: "hfe-smoke-text-f01-v3", family: "hfe-smoke-text-f01", variant: 3,
            prompt: "Add seventeen and twenty-five. Output only the integer result.", expected: "42", imageURI: nil
        ),
        makeSmokePrompt(
            id: "hfe-smoke-img-f01-v0", family: "hfe-smoke-img-f01", variant: 0,
            prompt: "How many solid red squares appear in this image? Reply with the integer only.",
            expected: "1", imageURI: smokePNGDataURI
        ),
        makeSmokePrompt(
            id: "hfe-smoke-img-f01-v1", family: "hfe-smoke-img-f01", variant: 1,
            prompt: "Count the single-pixel red tiles shown in the picture. Reply with the integer only.",
            expected: "1", imageURI: smokePNGDataURI
        ),
        makeSmokePrompt(
            id: "hfe-smoke-img-f01-v2", family: "hfe-smoke-img-f01", variant: 2,
            prompt: "State the number of colored squares visible in the image (integer only).",
            expected: "1", imageURI: smokePNGDataURI
        ),
        makeSmokePrompt(
            id: "hfe-smoke-img-f01-v3", family: "hfe-smoke-img-f01", variant: 3,
            prompt: "How many red squares are pictured here? Output only the number.",
            expected: "1", imageURI: smokePNGDataURI
        ),
    ]

    public static func load(
        from path: String?,
        modality: HFEModalityFilter = .all,
        limitFamilies: Int? = nil
    ) throws -> (prompts: [HFEPromptItem], datasetRoot: URL?) {
        let loaded: [HFEPromptItem]
        let root: URL?
        if let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let expanded = (path as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded).standardizedFileURL
            let (fileURL, resolvedRoot) = try resolveDatasetFile(at: url)
            let data = try HFEFileGuard.readRegularFileNoFollow(at: fileURL, under: resolvedRoot, maxBytes: HFEFileGuard.maxDatasetBytes)
            let ext = fileURL.pathExtension.lowercased()
            if ext == "csv" {
                loaded = try parseCSV(data)
            } else if ext == "json" {
                loaded = try parseJSONArray(data)
            } else {
                loaded = try parseJSONL(data)
            }
            root = resolvedRoot
        } else {
            loaded = builtinSmokePrompts
            root = nil
        }
        var filtered = loaded.filter { modality.matches($0.modality) }
        if let cap = limitFamilies, cap > 0 {
            let allowedFamilies = Set(HFEBenchmarkCore.groupFamilies(filtered).prefix(cap).map(\.familyID))
            filtered = filtered.filter { allowedFamilies.contains($0.familyID) }
        }
        guard !filtered.isEmpty else {
            throw BenchmarkError.invalidResponse("HFE dataset yielded zero prompts after modality=\(modality.rawValue) filter")
        }
        return (filtered, root)
    }

    public static func loadImageDataURI(imagePath: String, datasetRoot: URL?) throws -> String {
        let trimmed = imagePath.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("data:image/") { return trimmed }
        guard !trimmed.isEmpty, !trimmed.hasPrefix("/"), !trimmed.hasPrefix("~"),
              !trimmed.contains(".."), !trimmed.contains("\\"), !trimmed.contains("\0") else {
            throw BenchmarkError.invalidResponse("unsafe HFE image path '\(imagePath)'")
        }
        guard let root = datasetRoot else {
            throw BenchmarkError.invalidResponse("cannot resolve relative image '\(imagePath)' without a dataset root directory")
        }
        let target = root.appendingPathComponent(trimmed).standardizedFileURL
        let data = try HFEFileGuard.readRegularFileNoFollow(at: target, under: root, maxBytes: HFEFileGuard.maxImageBytes)
        let mime = try HFEFileGuard.validateImageHeaderAndDetectMIME(data, label: trimmed)
        return "data:\(mime);base64,\(data.base64EncodedString())"
    }
}

private extension HFEDatasetLoader {
    static func resolveDatasetFile(at url: URL) throws -> (file: URL, root: URL) {
        var st = stat()
        guard Darwin.lstat(url.path, &st) == 0 else {
            throw BenchmarkError.invalidResponse("HFE dataset path not found: '\(url.path)'")
        }
        guard (st.st_mode & S_IFMT) != S_IFLNK else {
            throw BenchmarkError.invalidResponse("HFE dataset path must not be a symbolic link: '\(url.path)'")
        }
        if (st.st_mode & S_IFMT) == S_IFDIR {
            let candidates = ["prompts.jsonl", "hfe_public.jsonl", "dataset.jsonl", "hfe.jsonl", "prompts.csv", "hfe_public.csv", "dataset.csv", "hfe.csv"]
            for name in candidates {
                let candidate = url.appendingPathComponent(name)
                var cst = stat()
                if Darwin.lstat(candidate.path, &cst) == 0, (cst.st_mode & S_IFMT) == S_IFREG {
                    return (candidate, url)
                }
            }
            throw BenchmarkError.invalidResponse("no HFE JSONL/CSV manifest found in directory '\(url.path)'")
        }
        return (url, url.deletingLastPathComponent())
    }

    static func parseJSONArray(_ data: Data) throws -> [HFEPromptItem] {
        if let direct = try? JSONDecoder().decode([HFEPromptItem].self, from: data), !direct.isEmpty {
            return direct
        }
        guard let raw = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw BenchmarkError.invalidResponse("HFE JSON dataset must be a non-empty array of prompt objects")
        }
        return try raw.enumerated().map { try decodePromptDict($0.element, rowIndex: $0.offset) }
    }

    static func parseJSONL(_ data: Data) throws -> [HFEPromptItem] {
        let text = String(decoding: data, as: UTF8.self)
        var items: [HFEPromptItem] = []
        for (lineIdx, rawLine) in text.split(whereSeparator: \.isNewline).enumerated() {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            guard let obj = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else {
                throw BenchmarkError.invalidResponse("HFE JSONL line \(lineIdx + 1) is not a JSON object")
            }
            items.append(try decodePromptDict(obj, rowIndex: lineIdx))
        }
        return items
    }

    static func decodePromptDict(_ obj: [String: Any], rowIndex: Int) throws -> HFEPromptItem {
        let promptID = firstString(obj, keys: ["prompt_id", "id"]) ?? "hfe-\(rowIndex)"
        let familyID = firstString(obj, keys: ["family_id", "family"]) ?? promptID
        let variantIndex = (obj["variant_index"] as? Int) ?? (obj["variant"] as? Int) ?? 0
        let imagePath = firstString(obj, keys: ["image_path", "image"]).flatMap { $0.isEmpty ? nil : $0 }
        let rawModality = firstString(obj, keys: ["modality"])?.lowercased()
        let modality: HFEModality = rawModality.flatMap { HFEModality(rawValue: $0) } ?? (imagePath != nil ? .image : .text)
        let capability = firstString(obj, keys: ["capability", "category"]) ?? "general"
        guard let prompt = firstString(obj, keys: ["prompt", "question"]), !prompt.isEmpty else {
            throw BenchmarkError.invalidResponse("HFE prompt row \(rowIndex + 1) ('\(promptID)') is missing prompt text")
        }
        let expected = firstString(obj, keys: ["expected_answer", "answer", "target"]) ?? ""
        let rawKind = firstString(obj, keys: ["grading_kind", "grader"])?.lowercased()
        let gradingKind = rawKind.flatMap { HFEGradingKind(rawValue: $0) } ?? .normalizedText
        var item = HFEPromptItem(
            promptID: promptID,
            familyID: familyID,
            prompt: prompt,
            expectedAnswer: expected,
            modality: modality,
            capability: capability
        )
        item.variantIndex = variantIndex
        item.imagePath = imagePath
        item.gradingKind = gradingKind
        item.rubric = firstString(obj, keys: ["rubric"])
        item.acceptedAliases = (obj["accepted_aliases"] as? [String]) ?? (obj["aliases"] as? [String]) ?? []
        return item
    }

    static func firstString(_ obj: [String: Any], keys: [String]) -> String? {
        for key in keys {
            if let value = obj[key] as? String {
                let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { return trimmed }
            }
        }
        return nil
    }

    static func parseCSV(_ data: Data) throws -> [HFEPromptItem] {
        let rows = parseCSVRows(String(decoding: data, as: UTF8.self))
        guard rows.count >= 2 else {
            throw BenchmarkError.invalidResponse("HFE CSV dataset requires a header row and at least one prompt row")
        }
        let headers = rows[0].map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
        var items: [HFEPromptItem] = []
        for (idx, row) in rows.dropFirst().enumerated() {
            if row.allSatisfy({ $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) { continue }
            var dict: [String: Any] = [:]
            for (col, key) in headers.enumerated() where col < row.count {
                let value = row[col].trimmingCharacters(in: .whitespacesAndNewlines)
                if key == "variant_index" || key == "variant", let intVal = Int(value) {
                    dict[key] = intVal
                } else if key == "accepted_aliases" || key == "aliases", !value.isEmpty {
                    dict[key] = value.split(separator: "|").map { $0.trimmingCharacters(in: .whitespaces) }
                } else {
                    dict[key] = value
                }
            }
            items.append(try decodePromptDict(dict, rowIndex: idx))
        }
        return items
    }

    static func parseCSVRows(_ text: String) -> [[String]] {
        var rows: [[String]] = []
        var row: [String] = []
        var field = ""
        var inQuotes = false
        let chars = Array(text)
        var i = 0
        while i < chars.count {
            let ch = chars[i]
            if inQuotes {
                if ch == "\"" {
                    if i + 1 < chars.count && chars[i + 1] == "\"" {
                        field.append("\"")
                        i += 1
                    } else {
                        inQuotes = false
                    }
                } else {
                    field.append(ch)
                }
            } else if ch == "\"" {
                inQuotes = true
            } else if ch == "," {
                row.append(field)
                field = ""
            } else if ch == "\n" || ch == "\r" {
                if ch == "\r" && i + 1 < chars.count && chars[i + 1] == "\n" { i += 1 }
                row.append(field)
                rows.append(row)
                row = []
                field = ""
            } else {
                field.append(ch)
            }
            i += 1
        }
        if !field.isEmpty || !row.isEmpty {
            row.append(field)
            rows.append(row)
        }
        return rows
    }
}
