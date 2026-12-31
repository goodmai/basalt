#!/usr/bin/env swift
import CryptoKit
import Darwin
import Foundation

private struct ScriptFailure: Error {
    let message: String
    let code: Int32

    init(_ message: String, code: Int32 = 1) {
        self.message = message
        self.code = code
    }
}

private struct PackageResolved: Decodable {
    struct Pin: Decodable {
        struct State: Decodable {
            let revision: String?
        }
        let identity: String
        let state: State
    }
    let pins: [Pin]
}

private struct ReleaseManifest: Encodable {
    let binarySHA256: String
    let headerSHA256: String
    let metallibMagicVerified: Bool
    let metallibProvenanceNote: String
    let metallibRevisionStampMatched: Bool
    let metallibSHA256: String
    let metallibSource: String
    let mlxSwiftRevision: String
    let ndebugSymbolsVerified: Bool

    enum CodingKeys: String, CodingKey {
        case binarySHA256 = "binary_sha256"
        case headerSHA256 = "header_sha256"
        case metallibMagicVerified = "metallib_magic_verified"
        case metallibProvenanceNote = "metallib_provenance_note"
        case metallibRevisionStampMatched = "metallib_revision_stamp_matched"
        case metallibSHA256 = "metallib_sha256"
        case metallibSource = "metallib_source"
        case mlxSwiftRevision = "mlx_swift_revision"
        case ndebugSymbolsVerified = "ndebug_symbols_verified"
    }
}

private func writeStderr(_ line: String) {
    if let data = (line + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func containsControlCharacters(_ value: String) -> Bool {
    value.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F }
}

private func statInfo(at path: String, followSymlinks: Bool) -> stat? {
    var info = stat()
    let rc = followSymlinks ? stat(path, &info) : lstat(path, &info)
    return rc == 0 ? info : nil
}

private func isRegularFile(_ info: stat) -> Bool {
    (info.st_mode & S_IFMT) == S_IFREG
}

private func isSymlink(_ info: stat) -> Bool {
    (info.st_mode & S_IFMT) == S_IFLNK
}

private func sameInode(_ lhs: stat, _ rhs: stat) -> Bool {
    lhs.st_dev == rhs.st_dev && lhs.st_ino == rhs.st_ino
}

private func validateDestinationNotSymlinkOrDir(_ path: String) throws {
    guard let info = statInfo(at: path, followSymlinks: false) else { return }
    if isSymlink(info) {
        throw ScriptFailure("Refusing to write through destination symlink '\(path)'.")
    }
    if !isRegularFile(info) {
        throw ScriptFailure("Refusing to overwrite non-regular destination '\(path)'.")
    }
}

private func openRegularReadOnly(_ path: String, followSymlinks: Bool = true) throws -> (fd: Int32, info: stat) {
    let flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC | (followSymlinks ? 0 : O_NOFOLLOW)
    let fd = open(path, flags)
    guard fd >= 0 else {
        throw ScriptFailure("Could not open '\(path)': \(String(cString: strerror(errno)))")
    }
    var info = stat()
    guard fstat(fd, &info) == 0, isRegularFile(info) else {
        close(fd)
        throw ScriptFailure("Expected regular file at '\(path)'.")
    }
    return (fd, info)
}

private func isASCIIHex40(_ value: String) -> Bool {
    value.unicodeScalars.count == 40 && value.unicodeScalars.allSatisfy { scalar in
        let v = scalar.value
        return (v >= 0x30 && v <= 0x39) || (v >= 0x41 && v <= 0x46) || (v >= 0x61 && v <= 0x66)
    }
}

private func sha256RegularFile(
    at path: String,
    requireMagic: [UInt8]? = nil,
    requireNonEmpty: Bool = false,
    followSymlinks: Bool = true
) throws -> String {
    let opened = try openRegularReadOnly(path, followSymlinks: followSymlinks)
    defer { close(opened.fd) }
    if requireNonEmpty && opened.info.st_size <= 0 {
        throw ScriptFailure("Expected non-empty regular file at '\(path)'.")
    }
    var hasher = SHA256()
    var buffer = [UInt8](repeating: 0, count: 1 << 20)
    var prefix: [UInt8] = []
    while true {
        let readCount = read(opened.fd, &buffer, buffer.count)
        if readCount < 0 {
            if errno == EINTR { continue }
            throw ScriptFailure("Failed reading '\(path)': \(String(cString: strerror(errno)))")
        }
        if readCount == 0 { break }
        let slice = buffer[0 ..< readCount]
        if let expected = requireMagic, prefix.count < expected.count {
            let need = min(expected.count - prefix.count, readCount)
            prefix.append(contentsOf: buffer[0 ..< need])
        }
        hasher.update(data: Data(slice))
    }
    if let expected = requireMagic, prefix != expected {
        throw ScriptFailure("Invalid Metal library header in '\(path)' (expected MTLB).")
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

private func filesEqualByteForByte(_ lhsPath: String, _ rhsPath: String) throws -> Bool {
    let lhs = try openRegularReadOnly(lhsPath)
    defer { close(lhs.fd) }
    let rhs = try openRegularReadOnly(rhsPath)
    defer { close(rhs.fd) }
    if sameInode(lhs.info, rhs.info) { return true }
    if lhs.info.st_size != rhs.info.st_size { return false }
    var a = [UInt8](repeating: 0, count: 1 << 18)
    var b = [UInt8](repeating: 0, count: 1 << 18)
    var remaining = lhs.info.st_size
    while remaining > 0 {
        let want = Int(min(Int64(a.count), remaining))
        guard readExact(lhs.fd, into: &a, count: want), readExact(rhs.fd, into: &b, count: want) else {
            return false
        }
        if a[0 ..< want] != b[0 ..< want] { return false }
        remaining -= Int64(want)
    }
    return true
}

private func readExact(_ fd: Int32, into buffer: inout [UInt8], count: Int) -> Bool {
    var offset = 0
    while offset < count {
        let n = buffer.withUnsafeMutableBytes { raw -> Int in
            guard let base = raw.baseAddress else { return -1 }
            return read(fd, base.advanced(by: offset), count - offset)
        }
        if n < 0 {
            if errno == EINTR { continue }
            return false
        }
        if n == 0 { return false }
        offset += n
    }
    return true
}

private func writeAll(_ fd: Int32, bytes: UnsafeRawBufferPointer) throws {
    guard let base = bytes.baseAddress else { return }
    var written = 0
    while written < bytes.count {
        let n = write(fd, base.advanced(by: written), bytes.count - written)
        if n < 0 {
            if errno == EINTR { continue }
            throw ScriptFailure("Write failed: \(String(cString: strerror(errno)))")
        }
        written += n
    }
}

private func stagePromoteMetallib(from sourcePath: String, to destPath: String) throws -> String {
    try validateDestinationNotSymlinkOrDir(destPath)
    let src = try openRegularReadOnly(sourcePath)
    defer { close(src.fd) }
    if let dstInfo = statInfo(at: destPath, followSymlinks: false), sameInode(src.info, dstInfo) {
        return try sha256RegularFile(at: destPath, requireMagic: [0x4D, 0x54, 0x4C, 0x42])
    }
    let dir = URL(fileURLWithPath: destPath).deletingLastPathComponent().path
    let stagingPath = "\(dir)/.mlx.metallib.\(UUID().uuidString)"
    let dstFD = open(stagingPath, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o644)
    guard dstFD >= 0 else {
        throw ScriptFailure("Could not create staging file '\(stagingPath)': \(String(cString: strerror(errno)))")
    }
    var promoted = false
    defer {
        if !promoted { _ = unlink(stagingPath) }
    }
    var hasher = SHA256()
    var buffer = [UInt8](repeating: 0, count: 1 << 20)
    var prefix: [UInt8] = []
    let expectedMagic: [UInt8] = [0x4D, 0x54, 0x4C, 0x42]
    do {
        while true {
            let n = read(src.fd, &buffer, buffer.count)
            if n < 0 {
                if errno == EINTR { continue }
                throw ScriptFailure("Failed reading '\(sourcePath)': \(String(cString: strerror(errno)))")
            }
            if n == 0 { break }
            if prefix.count < expectedMagic.count {
                let need = min(expectedMagic.count - prefix.count, n)
                prefix.append(contentsOf: buffer[0 ..< need])
            }
            hasher.update(data: Data(buffer[0 ..< n]))
            try buffer.withUnsafeBytes { raw in
                try writeAll(dstFD, bytes: UnsafeRawBufferPointer(rebasing: raw[0 ..< n]))
            }
        }
        if prefix != expectedMagic {
            throw ScriptFailure("Invalid Metal library header in '\(sourcePath)' (expected MTLB).")
        }
        if fsync(dstFD) != 0 {
            throw ScriptFailure("fsync failed on '\(stagingPath)': \(String(cString: strerror(errno)))")
        }
        close(dstFD)
    } catch {
        close(dstFD)
        throw error
    }
    try validateDestinationNotSymlinkOrDir(destPath)
    guard rename(stagingPath, destPath) == 0 else {
        throw ScriptFailure("Atomic rename failed for '\(destPath)': \(String(cString: strerror(errno)))")
    }
    promoted = true
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

private func writeAtomicJSON(_ data: Data, to destPath: String) throws {
    try validateDestinationNotSymlinkOrDir(destPath)
    let dir = URL(fileURLWithPath: destPath).deletingLastPathComponent().path
    let stagingPath = "\(dir)/.mlx-release-manifest.\(UUID().uuidString)"
    let fd = open(stagingPath, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o644)
    guard fd >= 0 else {
        throw ScriptFailure("Could not create staging manifest '\(stagingPath)': \(String(cString: strerror(errno)))")
    }
    var promoted = false
    defer {
        if !promoted { _ = unlink(stagingPath) }
    }
    do {
        try data.withUnsafeBytes { raw in
            try writeAll(fd, bytes: raw)
        }
        if fsync(fd) != 0 {
            throw ScriptFailure("fsync failed on '\(stagingPath)': \(String(cString: strerror(errno)))")
        }
        close(fd)
    } catch {
        close(fd)
        throw error
    }
    try validateDestinationNotSymlinkOrDir(destPath)
    guard rename(stagingPath, destPath) == 0 else {
        throw ScriptFailure("Atomic rename failed for '\(destPath)': \(String(cString: strerror(errno)))")
    }
    promoted = true
}

private func resolvePinnedMLXRevision(in root: URL) throws -> String {
    let resolvedURL = root.appendingPathComponent("Package.resolved")
    let data: Data
    do {
        data = try Data(contentsOf: resolvedURL)
    } catch {
        throw ScriptFailure("Could not read Package.resolved: \(error.localizedDescription)")
    }
    let decoded: PackageResolved
    do {
        decoded = try JSONDecoder().decode(PackageResolved.self, from: data)
    } catch {
        throw ScriptFailure("Could not parse Package.resolved: \(error.localizedDescription)")
    }
    let matches = decoded.pins.filter { $0.identity == "mlx-swift" }
    guard matches.count == 1,
          let rev = matches[0].state.revision,
          isASCIIHex40(rev)
    else {
        throw ScriptFailure("Could not resolve unique pinned 40-hex mlx-swift revision from Package.resolved.")
    }
    return rev.lowercased()
}

private func runTool(
    _ tool: String,
    arguments: [String],
    cwd: URL,
    captureStdoutToFile: URL? = nil
) throws -> Int32 {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = [tool] + arguments
    process.currentDirectoryURL = cwd
    var outHandle: FileHandle?
    if let captureURL = captureStdoutToFile {
        FileManager.default.createFile(atPath: captureURL.path, contents: nil)
        let handle = try FileHandle(forWritingTo: captureURL)
        outHandle = handle
        process.standardOutput = handle
    }
    defer { try? outHandle?.close() }
    do {
        try process.run()
    } catch {
        throw ScriptFailure("Failed to launch '\(tool)': \(error.localizedDescription)")
    }
    process.waitUntilExit()
    return process.terminationStatus
}

private func captureStdout(tool: String, arguments: [String], cwd: URL) throws -> String {
    let tmp = FileManager.default.temporaryDirectory
        .appendingPathComponent("mlx-release-out-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tmp) }
    let rc = try runTool(tool, arguments: arguments, cwd: cwd, captureStdoutToFile: tmp)
    guard rc == 0 else {
        throw ScriptFailure("Command '\(tool) \(arguments.joined(separator: " "))' exited with status \(rc).", code: rc)
    }
    return try String(contentsOf: tmp, encoding: .utf8)
}

private func verifyReleaseSymbols(binaryPath: String, cwd: URL) throws {
    let tmp = FileManager.default.temporaryDirectory
        .appendingPathComponent("mlx-release-nm-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tmp) }
    let rc = try runTool("nm", arguments: [binaryPath], cwd: cwd, captureStdoutToFile: tmp)
    guard rc == 0 else {
        throw ScriptFailure("nm failed on '\(binaryPath)' with exit code \(rc).", code: rc)
    }
    let text = try String(contentsOf: tmp, encoding: .utf8)
    let expectedSymbols: Set<String> = [
        "__ZNK3mlx4core5metal14CommandEncoder12needs_commitEv",
        "_ZNK3mlx4core5metal14CommandEncoder12needs_commitEv",
    ]
    let forbidden = ["verify_graph", "has_invalid_memory", "track_allocation"]
    var hasExpected = false
    for line in text.split(whereSeparator: \.isNewline) {
        let cols = line.split(whereSeparator: \.isWhitespace)
        guard cols.count >= 2 else { continue }
        let symType = cols.count >= 3 ? cols[1] : cols[0]
        let symName = String(cols.last ?? "")
        if (symType == "T" || symType == "t"), expectedSymbols.contains(symName) {
            hasExpected = true
        }
        if forbidden.contains(where: { symName.contains($0) }) {
            throw ScriptFailure("Could not verify the expected MLX Metal Release symbols. Check the pinned mlx-swift configuration.")
        }
    }
    guard hasExpected else {
        throw ScriptFailure("Could not verify the expected MLX Metal Release symbols. Check the pinned mlx-swift configuration.")
    }
}

private func verifyRevisionStampMatch(
    metalSourcePath: String,
    promotedMetalPath: String,
    root: URL,
    expectedRevision: String
) -> Bool {
    let candidates = [
        URL(fileURLWithPath: metalSourcePath).deletingLastPathComponent().appendingPathComponent(".mlx_revision"),
        root.appendingPathComponent(".build/debug/.mlx_revision"),
        root.appendingPathComponent(".build/out/Products/Debug/.mlx_revision"),
        root.appendingPathComponent(".build/arm64-apple-macosx/debug/.mlx_revision"),
    ]
    for stampURL in candidates {
        let siblingMetal = stampURL.deletingLastPathComponent().appendingPathComponent("default.metallib")
        guard let rawStamp = try? String(contentsOf: stampURL, encoding: .utf8) else { continue }
        let stamp = rawStamp.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard stamp == expectedRevision else { continue }
        if (try? filesEqualByteForByte(promotedMetalPath, siblingMetal.path)) == true {
            return true
        }
    }
    return false
}

private func parseInputMetalURL(args: [String], root: URL) throws -> URL {
    guard args.count <= 1 else {
        throw ScriptFailure("Run ./scripts/build_metal.swift first or supply the matching mlx.metallib path as the only argument.")
    }
    let rawMetal = args.first ?? root.appendingPathComponent("default.metallib").path
    guard !containsControlCharacters(rawMetal) else {
        throw ScriptFailure("Metal library path must not contain control characters.")
    }
    let metalURL = URL(fileURLWithPath: rawMetal).standardizedFileURL
    guard let srcStat = statInfo(at: metalURL.path, followSymlinks: true), isRegularFile(srcStat) else {
        throw ScriptFailure("Run ./scripts/build_metal.swift first or supply the matching mlx.metallib path as the only argument.")
    }
    _ = try sha256RegularFile(at: metalURL.path, requireMagic: [0x4D, 0x54, 0x4C, 0x42])
    return metalURL
}

private func validatedBinDirectory(_ rawOutput: String, root: URL) throws -> URL {
    let trimmed = rawOutput.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty, !containsControlCharacters(trimmed), trimmed.hasPrefix("/") else {
        throw ScriptFailure("swift build --show-bin-path returned an invalid path.")
    }
    let scratchResolved = root.appendingPathComponent(".build/mlx-release").resolvingSymlinksInPath().standardizedFileURL
    let binResolved = URL(fileURLWithPath: trimmed).resolvingSymlinksInPath().standardizedFileURL
    let scratchParts = scratchResolved.pathComponents
    let binParts = binResolved.pathComponents
    guard binParts.count > scratchParts.count,
          Array(binParts.prefix(scratchParts.count)) == scratchParts
    else {
        throw ScriptFailure("Refusing output directory outside .build/mlx-release: '\(binResolved.path)'.")
    }
    var info = stat()
    guard stat(binResolved.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFDIR else {
        throw ScriptFailure("Expected build output directory at '\(binResolved.path)'.")
    }
    return binResolved
}

private func buildOptimizedBinary(root: URL, headerURL: URL) throws -> URL {
    writeStderr("Experimental Release: forces NDEBUG target-wide via -include mlx_release.h (Cmlx Release already defines NDEBUG via mlx-swift #537).")
    let baseArgs = [
        "build",
        "--scratch-path", ".build/mlx-release",
        "-c", "release",
        "--product", "Basalt",
        "--disable-automatic-resolution",
    ]
    let buildArgs = baseArgs + [
        "-Xswiftc", "-warnings-as-errors",
        "-Xcxx", "-include", "-Xcxx", headerURL.path,
    ]
    let buildRC = try runTool("swift", arguments: buildArgs, cwd: root)
    guard buildRC == 0 else {
        throw ScriptFailure("swift build failed with exit code \(buildRC).", code: buildRC)
    }
    let rawBinPath = try captureStdout(tool: "swift", arguments: baseArgs + ["--show-bin-path"], cwd: root)
    return try validatedBinDirectory(rawBinPath, root: root)
}

private func publishReleaseArtifacts(
    root: URL,
    metalURL: URL,
    headerURL: URL,
    headerSHA: String,
    mlxRevision: String,
    binURL: URL
) throws -> String {
    let binaryPath = binURL.appendingPathComponent("Basalt").path
    let destMetalPath = binURL.appendingPathComponent("mlx.metallib").path
    let manifestPath = binURL.appendingPathComponent("mlx-release-manifest.json").path

    try validateDestinationNotSymlinkOrDir(binaryPath)
    let binarySHA = try sha256RegularFile(at: binaryPath, requireNonEmpty: true, followSymlinks: false)
    try verifyReleaseSymbols(binaryPath: binaryPath, cwd: root)
    guard try resolvePinnedMLXRevision(in: root) == mlxRevision else {
        throw ScriptFailure("Package.resolved mlx-swift revision changed during build; aborting publication.")
    }
    guard try sha256RegularFile(at: headerURL.path, requireNonEmpty: true) == headerSHA else {
        throw ScriptFailure("scripts/mlx_release.h changed during build; aborting publication.")
    }
    try validateDestinationNotSymlinkOrDir(destMetalPath)
    try validateDestinationNotSymlinkOrDir(manifestPath)
    let promotedMetalSHA = try stagePromoteMetallib(from: metalURL.path, to: destMetalPath)
    let stampMatched = verifyRevisionStampMatch(
        metalSourcePath: metalURL.path,
        promotedMetalPath: destMetalPath,
        root: root,
        expectedRevision: mlxRevision
    )
    let manifest = ReleaseManifest(
        binarySHA256: binarySHA,
        headerSHA256: headerSHA,
        metallibMagicVerified: true,
        metallibProvenanceNote: "MTLB magic and SHA-256 verify promoted file identity only; metallib_revision_stamp_matched checks byte equality with a local build_metal.swift default.metallib whose sibling .mlx_revision equals mlx_swift_revision.",
        metallibRevisionStampMatched: stampMatched,
        metallibSHA256: promotedMetalSHA,
        metallibSource: metalURL.path,
        mlxSwiftRevision: mlxRevision,
        ndebugSymbolsVerified: true
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    var jsonBytes = try encoder.encode(manifest)
    jsonBytes.append(0x0A)
    try writeAtomicJSON(jsonBytes, to: manifestPath)
    return binaryPath
}

private func runMain() -> Int32 {
    #if !os(macOS) || !arch(arm64)
    writeStderr("Requires Apple Silicon macOS.")
    return 1
    #else
    do {
        let scriptURL = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
        let root = scriptURL.deletingLastPathComponent().deletingLastPathComponent()
        let metalURL = try parseInputMetalURL(args: Array(CommandLine.arguments.dropFirst()), root: root)
        let mlxRevision = try resolvePinnedMLXRevision(in: root)
        let headerURL = root.appendingPathComponent("scripts/mlx_release.h")
        let headerSHA = try sha256RegularFile(at: headerURL.path, requireNonEmpty: true)
        let binURL = try buildOptimizedBinary(root: root, headerURL: headerURL)
        let binaryPath = try publishReleaseArtifacts(
            root: root,
            metalURL: metalURL,
            headerURL: headerURL,
            headerSHA: headerSHA,
            mlxRevision: mlxRevision,
            binURL: binURL
        )
        print(binaryPath)
        return 0
    } catch let failure as ScriptFailure {
        writeStderr(failure.message)
        return failure.code
    } catch {
        writeStderr(error.localizedDescription)
        return 1
    }
    #endif
}

exit(runMain())
