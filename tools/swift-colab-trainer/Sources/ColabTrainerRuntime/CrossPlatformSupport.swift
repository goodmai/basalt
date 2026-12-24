import ColabTrainerCore
import Foundation
import Synchronization
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

public enum PureCrypto: Sendable {
    private static let k: [UInt32] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ]

    public static func sha256(_ data: Data) -> [UInt8] {
        var bytes = Array(data)
        let bitLen = UInt64(bytes.count) &* 8
        bytes.append(0x80)
        while bytes.count % 64 != 56 { bytes.append(0) }
        for shift in stride(from: 56, through: 0, by: -8) {
            bytes.append(UInt8((bitLen >> UInt64(shift)) & 0xFF))
        }
        var h: [UInt32] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
        var offset = 0
        while offset < bytes.count {
            compressBlock(bytes: bytes, offset: offset, state: &h)
            offset += 64
        }
        var out: [UInt8] = []
        out.reserveCapacity(32)
        for word in h {
            out.append(UInt8((word >> 24) & 0xFF))
            out.append(UInt8((word >> 16) & 0xFF))
            out.append(UInt8((word >> 8) & 0xFF))
            out.append(UInt8(word & 0xFF))
        }
        return out
    }

    public static func sha256Hex(_ data: Data) -> String { hex(sha256(data)) }

    public static func hmacSHA256(key: Data, message: Data) -> [UInt8] {
        var keyBytes = key.count > 64 ? sha256(key) : Array(key)
        if keyBytes.count < 64 { keyBytes.append(contentsOf: repeatElement(UInt8(0), count: 64 - keyBytes.count)) }
        var inner = Data(keyBytes.map { $0 ^ 0x36 })
        inner.append(message)
        let innerDigest = sha256(inner)
        var outer = Data(keyBytes.map { $0 ^ 0x5c })
        outer.append(contentsOf: innerDigest)
        return sha256(outer)
    }

    public static func hmacSHA256Hex(key: Data, message: Data) -> String { hex(hmacSHA256(key: key, message: message)) }

    public static func constantTimeEqual(_ lhs: String, _ rhs: String) -> Bool {
        let a = Array(lhs.utf8)
        let b = Array(rhs.utf8)
        var diff: UInt8 = 0
        for idx in 0 ..< max(a.count, b.count) {
            diff |= (idx < a.count ? a[idx] : 0) ^ (idx < b.count ? b[idx] : 0)
        }
        return a.count == b.count && diff == 0
    }

    public static func hex(_ bytes: [UInt8]) -> String {
        let table = Array("0123456789abcdef".utf8)
        var out: [UInt8] = []
        out.reserveCapacity(bytes.count * 2)
        for byte in bytes {
            out.append(table[Int(byte >> 4)])
            out.append(table[Int(byte & 0x0F)])
        }
        return String(decoding: out, as: UTF8.self)
    }

    private static func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 { (x >> n) | (x << (32 - n)) }

    private static func compressBlock(bytes: [UInt8], offset: Int, state h: inout [UInt32]) {
        var w = [UInt32](repeating: 0, count: 64)
        for i in 0 ..< 16 {
            let j = offset + i * 4
            w[i] = (UInt32(bytes[j]) << 24) | (UInt32(bytes[j + 1]) << 16) | (UInt32(bytes[j + 2]) << 8) | UInt32(bytes[j + 3])
        }
        for i in 16 ..< 64 {
            let s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
            let s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
            w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
        }
        var (a, b, c, d, e, f, g, hh) = (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7])
        for i in 0 ..< 64 {
            let s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
            let ch = (e & f) ^ ((~e) & g)
            let t1 = hh &+ s1 &+ ch &+ k[i] &+ w[i]
            let s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
            let maj = (a & b) ^ (a & c) ^ (b & c)
            let t2 = s0 &+ maj
            hh = g; g = f; f = e; e = d &+ t1; d = c; c = b; b = a; a = t1 &+ t2
        }
        h[0] &+= a; h[1] &+= b; h[2] &+= c; h[3] &+= d; h[4] &+= e; h[5] &+= f; h[6] &+= g; h[7] &+= hh
    }
}

public enum AtomicFileOps: Sendable {
    public static func writeAtomic(data: Data, to url: URL) throws(ColabTrainerError) {
        let dir = url.deletingLastPathComponent()
        do { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
        catch { throw .ioFailure("createDirectory failed: \(error)") }
        let dirFD = open(dir.path, O_RDONLY | O_DIRECTORY)
        guard dirFD >= 0 else { throw .ioFailure("open directory failed for \(dir.path)") }
        defer { _ = close(dirFD) }
        try writeAtomic(inDirFD: dirFD, filename: url.lastPathComponent, data: data)
    }

    public static func writeAtomic(inDirFD dirFD: Int32, filename: String, data: Data) throws(ColabTrainerError) {
        guard isValidBasename(filename) else { throw .checkpointCorrupted("invalid filename: \(filename)") }
        let tempName = ".\(filename).\(UUID().uuidString).tmp"
        let fd = openat(dirFD, tempName, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw .ioFailure("openat temp file failed for \(tempName)") }
        var closed = false
        defer { if !closed { _ = close(fd) } }
        guard writeAll(fd: fd, data: data), fsync(fd) == 0 else {
            _ = unlinkat(dirFD, tempName, 0)
            throw .ioFailure("write or fsync failed for \(tempName)")
        }
        _ = close(fd)
        closed = true
        guard renameat(dirFD, tempName, dirFD, filename) == 0 else {
            _ = unlinkat(dirFD, tempName, 0)
            throw .ioFailure("atomic renameat failed for \(filename)")
        }
        _ = fsync(dirFD)
    }

    public static func isValidBasename(_ name: String) -> Bool {
        !name.isEmpty && name != "." && name != ".." && !name.contains("/") && !name.contains("\0")
    }

    public static func readBoundedRegularFile(inDirFD dirFD: Int32, relativeFilename: String, maxBytes: Int) throws(ColabTrainerError) -> Data {
        guard maxBytes >= 0, isValidBasename(relativeFilename) else {
            throw .checkpointCorrupted("invalid relative filename: \(relativeFilename)")
        }
        let fd = openat(dirFD, relativeFilename, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { throw .checkpointCorrupted("openat refused for \(relativeFilename)") }
        defer { _ = close(fd) }
        return try readRegularFD(fd, label: relativeFilename, maxBytes: maxBytes)
    }

    public static func readBoundedRegularFile(inDirectory dirPath: String, relativeFilename: String, maxBytes: Int) throws(ColabTrainerError) -> Data {
        let dirFD = open(dirPath, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        guard dirFD >= 0 else { throw .ioFailure("open directory failed for \(dirPath)") }
        defer { _ = close(dirFD) }
        return try readBoundedRegularFile(inDirFD: dirFD, relativeFilename: relativeFilename, maxBytes: maxBytes)
    }

    public static func readBoundedFile(atPath path: String, maxBytes: Int) throws(ColabTrainerError) -> Data {
        guard maxBytes >= 0 else { throw .invalidConfiguration("maxBytes must be non-negative") }
        let fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { throw .ioFailure("open refused for \(path)") }
        defer { _ = close(fd) }
        return try readRegularFD(fd, label: path, maxBytes: maxBytes)
    }

    public static func freeDiskGB(at directory: String) -> Double? {
        var st = statvfs()
        guard statvfs(directory, &st) == 0 else { return nil }
        let bytes = Double(st.f_bavail) * Double(st.f_frsize)
        return bytes.isFinite ? bytes / 1_073_741_824.0 : nil
    }

    private static func writeAll(fd: Int32, data: Data) -> Bool {
        data.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return data.isEmpty }
            var offset = 0
            while offset < raw.count {
                let n = write(fd, base.advanced(by: offset), raw.count - offset)
                if n > 0 { offset += n } else if n < 0 && errno == EINTR { continue } else { return false }
            }
            return true
        }
    }

    private static func readRegularFD(_ fd: Int32, label: String, maxBytes: Int) throws(ColabTrainerError) -> Data {
        var st = stat()
        guard fstat(fd, &st) == 0 else { throw .ioFailure("fstat failed for \(label)") }
        guard (st.st_mode & S_IFMT) == S_IFREG else { throw .checkpointCorrupted("not a regular file: \(label)") }
        guard st.st_size >= 0, st.st_size <= Int64(maxBytes) else { throw .spoolLimitExceeded("file exceeds \(maxBytes) bytes: \(label)") }
        var result = Data()
        result.reserveCapacity(min(Int(st.st_size), maxBytes))
        var chunk = [UInt8](repeating: 0, count: 16_384)
        while true {
            let n = read(fd, &chunk, chunk.count)
            if n > 0 {
                guard result.count + n <= maxBytes else { throw .spoolLimitExceeded("file grew past \(maxBytes) bytes: \(label)") }
                result.append(contentsOf: chunk[0 ..< n])
            } else if n == 0 {
                return result
            } else if errno == EINTR {
                continue
            } else {
                throw .ioFailure("read failed for \(label)")
            }
        }
    }
}

public struct SubprocessResult: Sendable, Equatable {
    public let exitCode: Int32
    public let stdout: Data
    public let stderr: Data
    public let timedOut: Bool
}

public enum BoundedSubprocess: Sendable {
    public static func scrubbedEnvironment(extra: [String: String] = [:]) -> [String: String] {
        let source = ProcessInfo.processInfo.environment
        var env: [String: String] = [:]
        for key in ["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"] {
            if let value = source[key] { env[key] = value }
        }
        for (k, v) in extra { env[k] = v }
        return env
    }

    public static func run(
        executable: String,
        arguments: [String],
        stdinData: Data? = nil,
        timeoutSeconds: Double = 30.0,
        maxOutputBytes: Int = 262_144
    ) throws(ColabTrainerError) -> SubprocessResult {
        guard timeoutSeconds.isFinite, (0.1 ... 86_400.0).contains(timeoutSeconds) else {
            throw .invalidConfiguration("subprocess timeoutSeconds must be finite in 0.1...86400")
        }
        let clock = ContinuousClock()
        let deadline = clock.now + .milliseconds(Int64((timeoutSeconds * 1_000.0).rounded()))
        let pipes = try openPipeTriplet()
        let pid = try spawnProcessGroup(executable: executable, arguments: arguments, pipes: pipes)
        closeFD(pipes.inRead); closeFD(pipes.outWrite); closeFD(pipes.errWrite)
        var io = IOState(inFD: stdinData == nil ? -1 : pipes.inWrite, outFD: pipes.outRead, errFD: pipes.errRead, stdinData: stdinData ?? Data(), maxOutput: max(0, maxOutputBytes))
        if stdinData == nil { closeFD(pipes.inWrite) }
        defer { closeFD(io.inFD); closeFD(io.outFD); closeFD(io.errFD) }
        let outcome = driveIOAndReap(pid: pid, io: &io, clock: clock, deadline: deadline)
        return SubprocessResult(exitCode: outcome.exitCode, stdout: io.outData, stderr: io.errData, timedOut: outcome.timedOut)
    }

    private struct PipeTriplet {
        let inRead: Int32, inWrite: Int32, outRead: Int32, outWrite: Int32, errRead: Int32, errWrite: Int32
    }

    fileprivate struct IOState {
        var inFD: Int32, outFD: Int32, errFD: Int32
        let stdinData: Data
        var stdinOffset = 0
        let maxOutput: Int
        var outData = Data()
        var errData = Data()
    }

    private static func openPipeTriplet() throws(ColabTrainerError) -> PipeTriplet {
        var pIn: [Int32] = [-1, -1], pOut: [Int32] = [-1, -1], pErr: [Int32] = [-1, -1]
        guard pipe(&pIn) == 0, pipe(&pOut) == 0, pipe(&pErr) == 0 else {
            for fd in pIn + pOut + pErr { closeFD(fd) }
            throw .ioFailure("pipe creation failed")
        }
        setNonBlocking(pIn[1]); setNonBlocking(pOut[0]); setNonBlocking(pErr[0])
        #if canImport(Darwin)
        _ = fcntl(pIn[1], F_SETNOSIGPIPE, 1)
        #endif
        return PipeTriplet(inRead: pIn[0], inWrite: pIn[1], outRead: pOut[0], outWrite: pOut[1], errRead: pErr[0], errWrite: pErr[1])
    }

    private static func spawnProcessGroup(executable: String, arguments: [String], pipes: PipeTriplet) throws(ColabTrainerError) -> pid_t {
        #if canImport(Darwin)
        var actions: posix_spawn_file_actions_t?
        var attr: posix_spawnattr_t?
        #else
        var actions = posix_spawn_file_actions_t()
        var attr = posix_spawnattr_t()
        #endif
        guard posix_spawn_file_actions_init(&actions) == 0 else {
            throw .ioFailure("posix_spawn_file_actions_init failed")
        }
        defer { posix_spawn_file_actions_destroy(&actions) }
        guard posix_spawnattr_init(&attr) == 0 else {
            throw .ioFailure("posix_spawnattr_init failed")
        }
        defer { posix_spawnattr_destroy(&attr) }
        posix_spawn_file_actions_adddup2(&actions, pipes.inRead, STDIN_FILENO)
        posix_spawn_file_actions_adddup2(&actions, pipes.outWrite, STDOUT_FILENO)
        posix_spawn_file_actions_adddup2(&actions, pipes.errWrite, STDERR_FILENO)
        for fd in [pipes.inRead, pipes.inWrite, pipes.outRead, pipes.outWrite, pipes.errRead, pipes.errWrite] {
            posix_spawn_file_actions_addclose(&actions, fd)
        }
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP))
        posix_spawnattr_setpgroup(&attr, 0)
        var cArgs = ([executable] + arguments).map { strdup($0) } + [nil]
        var cEnv = scrubbedEnvironment().map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer {
            for ptr in cArgs { free(ptr) }
            for ptr in cEnv { free(ptr) }
        }
        var pid: pid_t = 0
        let rc = posix_spawn(&pid, executable, &actions, &attr, &cArgs, &cEnv)
        guard rc == 0 else {
            for fd in [pipes.inRead, pipes.inWrite, pipes.outRead, pipes.outWrite, pipes.errRead, pipes.errWrite] { closeFD(fd) }
            throw .ioFailure("posix_spawn failed for \(executable): rc=\(rc)")
        }
        return pid
    }
}

extension BoundedSubprocess {
    fileprivate static func driveIOAndReap(pid: pid_t, io: inout IOState, clock: ContinuousClock, deadline: ContinuousClock.Instant) -> (exitCode: Int32, timedOut: Bool) {
        var timedOut = false
        var reaped: Int32?
        while reaped == nil || io.outFD >= 0 || io.errFD >= 0 {
            if !timedOut && clock.now >= deadline {
                timedOut = true
                closeFD(io.inFD); io.inFD = -1
                _ = kill(-pid, SIGTERM)
                let killAt = clock.now + .milliseconds(250)
                drainUntilKill(pid: pid, io: &io, clock: clock, killAt: killAt, reaped: &reaped)
                break
            }
            stepPoll(io: &io, timeoutMs: remainingPollMs(clock: clock, deadline: deadline))
            if reaped == nil { reaped = tryWaitNoHang(pid: pid) }
            if reaped != nil && io.outFD < 0 && io.errFD < 0 { break }
        }
        let code = reaped ?? reapForced(pid: pid)
        return (code, timedOut)
    }

    private static func drainUntilKill(pid: pid_t, io: inout IOState, clock: ContinuousClock, killAt: ContinuousClock.Instant, reaped: inout Int32?) {
        while clock.now < killAt && (reaped == nil || groupAlive(pid: pid)) {
            stepPoll(io: &io, timeoutMs: remainingPollMs(clock: clock, deadline: killAt))
            if reaped == nil { reaped = tryWaitNoHang(pid: pid) }
        }
        if reaped == nil || groupAlive(pid: pid) {
            _ = kill(-pid, SIGKILL)
        }
        if reaped == nil {
            reaped = reapForced(pid: pid)
        }
        stepPoll(io: &io, timeoutMs: 20)
    }

    private static func groupAlive(pid: pid_t) -> Bool {
        kill(-pid, 0) == 0 || errno == EPERM
    }

    private static func stepPoll(io: inout IOState, timeoutMs: Int32) {
        var fds: [pollfd] = []
        if io.inFD >= 0 { fds.append(pollfd(fd: io.inFD, events: Int16(POLLOUT), revents: 0)) }
        if io.outFD >= 0 { fds.append(pollfd(fd: io.outFD, events: Int16(POLLIN), revents: 0)) }
        if io.errFD >= 0 { fds.append(pollfd(fd: io.errFD, events: Int16(POLLIN), revents: 0)) }
        guard !fds.isEmpty else { usleep(5_000); return }
        let ready = fds.withUnsafeMutableBufferPointer { poll($0.baseAddress, nfds_t($0.count), timeoutMs) }
        guard ready > 0 else { return }
        for entry in fds where entry.revents != 0 {
            if entry.fd == io.inFD { pumpStdin(io: &io) }
            else if entry.fd == io.outFD { pumpRead(fd: &io.outFD, dest: &io.outData, maxBytes: io.maxOutput) }
            else if entry.fd == io.errFD { pumpRead(fd: &io.errFD, dest: &io.errData, maxBytes: io.maxOutput) }
        }
    }

    private static func pumpStdin(io: inout IOState) {
        guard io.stdinOffset < io.stdinData.count else { closeFD(io.inFD); io.inFD = -1; return }
        let wrote = io.stdinData.withUnsafeBytes { raw -> Int in
            guard let base = raw.baseAddress else { return 0 }
            return write(io.inFD, base.advanced(by: io.stdinOffset), io.stdinData.count - io.stdinOffset)
        }
        if wrote > 0 {
            io.stdinOffset += wrote
            if io.stdinOffset >= io.stdinData.count { closeFD(io.inFD); io.inFD = -1 }
        } else if wrote < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            return
        } else {
            closeFD(io.inFD); io.inFD = -1
        }
    }

    private static func pumpRead(fd: inout Int32, dest: inout Data, maxBytes: Int) {
        var buf = [UInt8](repeating: 0, count: 16_384)
        for _ in 0 ..< 4 {
            let n = read(fd, &buf, buf.count)
            if n > 0 {
                let space = max(0, maxBytes - dest.count)
                if space > 0 { dest.append(contentsOf: buf[0 ..< min(n, space)]) }
            } else if n == 0 {
                closeFD(fd); fd = -1; return
            } else if errno == EAGAIN || errno == EWOULDBLOCK {
                return
            } else if errno == EINTR {
                continue
            } else {
                closeFD(fd); fd = -1; return
            }
        }
    }

    private static func remainingPollMs(clock: ContinuousClock, deadline: ContinuousClock.Instant) -> Int32 {
        let dur = clock.now.duration(to: deadline)
        let ms = dur.components.seconds * 1_000 + dur.components.attoseconds / 1_000_000_000_000_000
        return Int32(max(1, min(50, ms)))
    }

    private static func tryWaitNoHang(pid: pid_t) -> Int32? {
        var status: Int32 = 0
        let rc = waitpid(pid, &status, WNOHANG)
        guard rc == pid else { return nil }
        return decodeExitStatus(status)
    }

    private static func reapForced(pid: pid_t) -> Int32 {
        var status: Int32 = 0
        for _ in 0 ..< 16 {
            let rc = waitpid(pid, &status, 0)
            if rc == pid { return decodeExitStatus(status) }
            if rc < 0 && errno == EINTR { continue }
            break
        }
        return -1
    }

    private static func decodeExitStatus(_ status: Int32) -> Int32 {
        let sig = status & 0x7F
        if sig == 0 { return (status >> 8) & 0xFF }
        return 128 + sig
    }

    private static func setNonBlocking(_ fd: Int32) {
        let flags = fcntl(fd, F_GETFL)
        if flags >= 0 { _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK) }
    }

    private static func closeFD(_ fd: Int32) {
        if fd >= 0 { _ = close(fd) }
    }
}
