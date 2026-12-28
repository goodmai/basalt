#!/usr/bin/env swift
import Darwin
import Foundation
import notify

let usage = """
    Event bus for the coding agents on this Mac. One append-only log, instant wake-up over Darwin notifications.

      bus.swift send <to> <type> <text...> [--ref <id>]   append an event (sender: $AGENT_NAME); <to> is an agent or "all"
      bus.swift wait <me> [--timeout <seconds>]           block until an event for <me> arrives, print it, exit 0; exit 3 on timeout
      bus.swift watch <me>                                stream events for <me> as they arrive (for a monitor)
      bus.swift peek <me> [n]                             print the last n events for <me> without moving the cursor
      bus.swift status                                    who holds the GPU, open review requests, last activity per agent
      bus.swift gpu claim <what...> [--minutes <n>] [--ref <id>]  take the GPU; exit 2 if another agent holds an unexpired claim
      bus.swift gpu release                               give the GPU back
      bus.swift run [--claim <what>] [--minutes <n>] [--ref <id>] -- <command...>
                                                          wait until no other agent holds the machine, then run the command;
                                                          with --claim, serialize by run even for the same agent, renew while running and release at exit
      bus.swift agents                                    known agents
      bus.swift install                                   (run as `swift bus.swift install`) build, sign and atomically install the binary
      bus.swift --self-test                               check the log, cursors, the GPU rule and wake-up without touching the real bus

    Types: msg, gpu.claim, gpu.release, ci.busy, ci.idle, review.request, review.verdict, pr.opened, pr.merged, heartbeat.
    The log lives in $BASALT_BUS_DIR, default ~/Library/Application Support/basalt-agents/bus (a log left in the old
    /private/tmp/basalt-agents/bus is copied there on first use). Every command an agent runs, and every poll of its
    wait or watch, marks it as seen; status shows how long each agent has been silent and how old each review request is.
    """

struct Event: Codable, Equatable {
    var seq = 0
    var ts = ""
    var from: String
    var to: String
    var type: String
    var text: String
    var ref: String?
    var minutes: Int?
    var runID: UUID?

    var line: String {
        "[\(ts)] #\(seq) \(from) → \(to) \(type)\(ref.map { " (\($0))" } ?? ""): \(text)"
    }
}

struct Failure: Error {
    let message: String
    let code: Int32
}

enum Names {
    static let known = ["claude", "agy", "glm", "qwen"]
    static let types: Set<String> = [
        "msg", "gpu.claim", "gpu.release", "ci.busy", "ci.idle", "review.request", "review.verdict", "pr.opened", "pr.merged", "heartbeat",
    ]

    static func agent(_ name: String, allowAll: Bool = false) throws -> String {
        if allowAll, name == "all" { return name }
        guard name.range(of: #"^[a-z][a-z0-9-]{0,31}$"#, options: .regularExpression) != nil, name != "all" else {
            throw Failure(message: "bad agent name '\(name)' (lowercase, like claude, agy, glm, qwen)", code: 2)
        }
        return name
    }
}

struct GPUState: Equatable {
    var holder: String?
    var what = ""
    var until: Date?
    var runID: UUID?

    func heldByOther(than agent: String, runID: UUID? = nil, at now: Date) -> Bool {
        guard let holder, holder != agent || self.runID != runID, let until else { return false }
        return until > now
    }
}

enum Reducer {
    static let stamp = Date.ISO8601FormatStyle()

    static func gpu(_ events: [Event]) -> GPUState {
        events.reduce(into: GPUState()) { state, event in
            switch event.type {
            case "gpu.claim":
                let start = (try? stamp.parse(event.ts)) ?? .distantPast
                if state.heldByOther(than: event.from, runID: event.runID, at: start) { break }
                state = GPUState(holder: event.from, what: event.text, until: start.addingTimeInterval(Double(event.minutes ?? 60) * 60), runID: event.runID)
            case "gpu.release" where state.holder == event.from && state.runID == event.runID:
                state = GPUState()
            default:
                break
            }
        }
    }

    static func openReviews(_ events: [Event]) -> [Event] {
        var open: [String: Event] = [:]
        for event in events {
            guard let ref = event.ref else { continue }
            if event.type == "review.request" { open[ref] = event }
            if event.type == "review.verdict" || event.type == "pr.merged" { open[ref] = nil }
        }
        return open.values.sorted { $0.seq < $1.seq }
    }

    static func busyCI(_ events: [Event], at now: Date) -> [Event] {
        var busy: [String: Event] = [:]
        for event in events {
            let key = event.ref ?? event.from
            if event.type == "ci.busy" { busy[key] = event }
            if event.type == "ci.idle" || event.type == "pr.merged" { busy[key] = nil }
            if event.type == "ci.idle", event.ref == nil { busy = busy.filter { $0.value.from != event.from } }
        }
        return busy.values
            .filter { ((try? stamp.parse($0.ts)) ?? .distantPast).addingTimeInterval(40 * 60) > now }
            .sorted { $0.seq < $1.seq }
    }

    static func lastSeen(_ events: [Event]) -> [String: Event] {
        events.reduce(into: [:]) { $0[$1.from] = $1 }
    }

    static func inbox(_ events: [Event], for agent: String, after cursor: Int) -> [Event] {
        events.filter { $0.seq > cursor && $0.from != agent && ($0.to == agent || $0.to == "all") }
    }
}

struct Bus {
    static let channel = "ai.basalt.agents.bus"
    static let legacy = URL(fileURLWithPath: "/private/tmp/basalt-agents/bus")
    static let home = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/basalt-agents")
    let root: URL

    init(root: URL? = nil, legacy: URL? = nil) throws {
        let configured = ProcessInfo.processInfo.environment["BASALT_BUS_DIR"].map { URL(fileURLWithPath: $0) }
        self.root = root ?? configured ?? Self.home.appendingPathComponent("bus")
        try FileManager.default.createDirectory(at: self.root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        if let old = legacy ?? (root == nil && configured == nil ? Self.legacy : nil) { try adopt(old) }
    }

    func adopt(_ old: URL) throws {
        let manager = FileManager.default
        guard !manager.fileExists(atPath: log.path), manager.fileExists(atPath: old.appendingPathComponent("events.jsonl").path) else { return }
        for name in try manager.contentsOfDirectory(atPath: old.path) where name == "events.jsonl" || name.hasPrefix("cursor-") {
            try manager.copyItem(at: old.appendingPathComponent(name), to: root.appendingPathComponent(name))
        }
    }

    func seenFile(_ agent: String) -> URL { root.appendingPathComponent("seen-\(agent)") }

    func markSeen(_ agent: String, now: Date = Date()) {
        try? Reducer.stamp.format(now).write(to: seenFile(agent), atomically: true, encoding: .utf8)
    }

    func seen(_ events: [Event]) -> [String: Date] {
        var seen = Reducer.lastSeen(events).compactMapValues { try? Reducer.stamp.parse($0.ts) }
        let names = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        for name in names where name.hasPrefix("seen-") {
            let agent = String(name.dropFirst(5))
            guard let text = try? String(contentsOf: root.appendingPathComponent(name), encoding: .utf8),
                  let date = try? Reducer.stamp.parse(text.trimmingCharacters(in: .whitespacesAndNewlines)) else { continue }
            seen[agent] = max(seen[agent] ?? .distantPast, date)
        }
        return seen
    }

    var log: URL { root.appendingPathComponent("events.jsonl") }
    func cursorFile(_ agent: String) -> URL { root.appendingPathComponent("cursor-\(agent)") }

    func events() -> [Event] {
        guard let text = try? String(contentsOf: log, encoding: .utf8) else { return [] }
        let decoder = JSONDecoder()
        return text.split(separator: "\n").compactMap { try? decoder.decode(Event.self, from: Data($0.utf8)) }
    }

    func cursor(_ agent: String) -> Int {
        (try? String(contentsOf: cursorFile(agent), encoding: .utf8)).flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) } ?? 0
    }

    func setCursor(_ agent: String, _ seq: Int) throws {
        try String(seq).write(to: cursorFile(agent), atomically: true, encoding: .utf8)
    }

    @discardableResult
    func append(from: String, to: String, type: String, text: String, ref: String? = nil, minutes: Int? = nil, now: Date = Date()) throws -> Event {
        try publish(Event(from: from, to: to, type: type, text: text, ref: ref, minutes: minutes), at: now)
    }

    @discardableResult
    func publish(_ request: Event, at now: Date? = nil) throws -> Event {
        let type = request.type
        guard Names.types.contains(type) else {
            throw Failure(message: "unknown event type '\(type)' (one of: \(Names.types.sorted().joined(separator: ", ")))", code: 2)
        }
        return try withLockedLog { descriptor in
            var event = request
            event.seq = (events().last?.seq ?? 0) + 1
            event.ts = Reducer.stamp.format(now ?? Date())
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            var line = try encoder.encode(event)
            line.append(0x0A)
            let written = line.withUnsafeBytes { write(descriptor, $0.baseAddress, $0.count) }
            guard written == line.count else { throw Failure(message: "short write to \(log.path)", code: 1) }
            notify_post(Self.channel)
            return event
        }
    }

    private func withLockedLog<T>(_ operation: (Int32) throws -> T) throws -> T {
        let descriptor = open(log.path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0o600)
        guard descriptor >= 0 else { throw Failure(message: "cannot open \(log.path): \(String(cString: strerror(errno)))", code: 1) }
        defer { close(descriptor) }
        guard flock(descriptor, LOCK_EX) == 0 else { throw Failure(message: "cannot lock \(log.path)", code: 1) }
        defer { flock(descriptor, LOCK_UN) }
        return try operation(descriptor)
    }

    func take(_ agent: String) throws -> [Event] {
        try withLockedLog { _ in
            let position = cursor(agent)
            let snapshot = events()
            let fresh = Reducer.inbox(snapshot, for: agent, after: position)
            if let last = snapshot.last, last.seq > position { try setCursor(agent, last.seq) }
            return fresh
        }
    }

    func wait(_ agent: String, timeout: Double?, afterSequence: Int? = nil) throws -> [Event] {
        var descriptor: Int32 = -1
        var token: Int32 = 0
        guard notify_register_file_descriptor(Self.channel, &descriptor, 0, &token) == NOTIFY_STATUS_OK else {
            throw Failure(message: "cannot register on the notification bus", code: 1)
        }
        defer { notify_cancel(token) }
        let deadline = timeout.map { Date().addingTimeInterval($0) }
        while true {
            markSeen(agent)
            if let afterSequence {
                if let last = events().last, last.seq > afterSequence { return [last] }
            } else {
                let fresh = try take(agent)
                if !fresh.isEmpty { return fresh }
            }
            let remaining = deadline.map { $0.timeIntervalSinceNow }
            if let remaining, remaining <= 0 { return [] }
            var poller = pollfd(fd: descriptor, events: Int16(POLLIN), revents: 0)
            let slice = Int32(min(remaining ?? 30, 30) * 1000)
            if poll(&poller, 1, slice) > 0 {
                var drained: Int32 = 0
                _ = read(descriptor, &drained, MemoryLayout<Int32>.size)
            }
        }
    }
}

func option(_ name: String, in arguments: inout [String]) -> String? {
    guard let index = arguments.firstIndex(of: name), index + 1 < arguments.count else { return nil }
    let value = arguments[index + 1]
    arguments.removeSubrange(index ... index + 1)
    return value
}

func duration(in arguments: inout [String], fallback: Int) throws -> Int {
    guard let value = option("--minutes", in: &arguments) else { return fallback }
    guard let minutes = Int(value), minutes > 0 else {
        throw Failure(message: "--minutes must be a positive integer", code: 2)
    }
    return minutes
}

func refuseUnknownOptions(_ arguments: [String]) throws {
    if let stray = arguments.first(where: { $0.range(of: #"^--[a-z][a-z-]*$"#, options: .regularExpression) != nil }) {
        throw Failure(message: "unknown option '\(stray)' (options: --ref, --minutes, --timeout)", code: 2)
    }
}

func sender() throws -> String {
    try Names.agent(ProcessInfo.processInfo.environment["AGENT_NAME"] ?? "user")
}

func waitForMachine(_ bus: Bus, me: String, runID: UUID?) throws {
    var announced = false
    while true {
        let events = bus.events()
        let state = Reducer.gpu(events)
        guard state.heldByOther(than: me, runID: runID, at: Date()) else { return }
        if !announced {
            FileHandle.standardError.write(Data("waiting: \(state.holder ?? "?") holds the machine (\(state.what))\n".utf8))
            announced = true
        }
        _ = try bus.wait(me, timeout: 20, afterSequence: events.last?.seq ?? 0)
    }
}

func runCommand(_ bus: Bus, me: String, claim: String?, minutes: Int, ref: String?, command: [String]) throws -> Int32 {
    guard !command.isEmpty else { throw Failure(message: "usage: bus.swift run [--claim <what>] [--minutes <n>] [--ref <id>] -- <command...>", code: 2) }
    let inherited = ProcessInfo.processInfo.environment["BASALT_BUS_RUN"].flatMap(UUID.init(uuidString:))
    if let inherited, Reducer.gpu(bus.events()).runID == inherited, claim != nil {
        throw Failure(message: "nested run --claim would wait on the parent lease", code: 2)
    }
    let id = claim == nil ? inherited : UUID()
    func hold() throws -> Bool {
        guard let claim else { return true }
        try bus.publish(Event(from: me, to: "all", type: "gpu.claim", text: claim, ref: ref, minutes: minutes, runID: id))
        let owner = Reducer.gpu(bus.events())
        return owner.holder == me && owner.runID == id
    }
    func release() throws {
        if claim != nil { try bus.publish(Event(from: me, to: "all", type: "gpu.release", text: "", runID: id)) }
    }
    repeat { try waitForMachine(bus, me: me, runID: id) } while try !hold()
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = command
    if let id { process.environment = ProcessInfo.processInfo.environment.merging(["BASALT_BUS_RUN": id.uuidString]) { _, new in new } }
    do {
        try process.run()
    } catch {
        try release()
        throw error
    }
    let renewal = Double(max(1, minutes)) * 30
    var nextRenewal = Date().addingTimeInterval(renewal)
    while process.isRunning {
        Thread.sleep(forTimeInterval: 2)
        if claim != nil, Date() >= nextRenewal {
            _ = try? hold()
            nextRenewal = Date().addingTimeInterval(renewal)
        }
    }
    try release()
    return process.terminationStatus
}

func status(_ bus: Bus, now: Date = Date()) -> String {
    let events = bus.events()
    let gpu = Reducer.gpu(events)
    var lines: [String] = []
    if let holder = gpu.holder, let until = gpu.until, until > now {
        lines.append("GPU: \(holder) — \(gpu.what) (until \(Reducer.stamp.format(until)))")
    } else {
        lines.append("GPU: free")
    }
    let ci = Reducer.busyCI(events, at: now)
    lines.append(ci.isEmpty ? "CI: idle" : "CI: busy — " + ci.map { "\($0.ref ?? "?") by \($0.from) since \($0.ts)" }.joined(separator: "; "))
    let seen = bus.seen(events)
    let reviews = Reducer.openReviews(events)
    lines.append(reviews.isEmpty ? "Reviews waiting: none" : "Reviews waiting:")
    lines += reviews.map { review in
        let age = (try? Reducer.stamp.parse(review.ts)).map { minutes(now.timeIntervalSince($0)) } ?? "?"
        let reviewer = review.to == "all" ? "" : ", \(review.to) " + liveness(seen[review.to], now: now)
        return "  \(review.ref ?? "?") from \(review.from) to \(review.to), waiting \(age)\(reviewer)"
    }
    lines.append("Agents:")
    for agent in Array(Set(Names.known + seen.keys)).sorted() where seen[agent] != nil || Names.known.prefix(2).contains(agent) {
        lines.append("  \(agent): " + liveness(seen[agent], now: now))
    }
    return lines.joined(separator: "\n")
}

func minutes(_ interval: TimeInterval) -> String {
    let total = max(0, Int(interval / 60))
    return total < 60 ? "\(total) min" : "\(total / 60) h \(total % 60) min"
}

func liveness(_ date: Date?, now: Date) -> String {
    guard let date else { return "never seen" }
    let silence = now.timeIntervalSince(date)
    return silence < 15 * 60 ? "active (seen \(minutes(silence)) ago)" : "SILENT \(minutes(silence))"
}

func install(source: URL, into directory: URL, legacyLink: URL?) throws -> URL {
    let manager = FileManager.default
    try manager.createDirectory(at: directory, withIntermediateDirectories: true)
    let target = directory.appendingPathComponent("bus")
    let staged = directory.appendingPathComponent("bus.staged-\(getpid())")
    defer { try? manager.removeItem(at: staged) }
    for step in [["swiftc", "-O", source.path, "-o", staged.path], ["codesign", "-s", "-", "-f", staged.path], [staged.path, "--self-test"]] {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = step
        try process.run()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw Failure(message: "install: \(step[0]) failed (\(process.terminationStatus))", code: 1) }
    }
    guard rename(staged.path, target.path) == 0 else { throw Failure(message: "install: cannot move into \(target.path)", code: 1) }
    if let legacyLink {
        try manager.createDirectory(at: legacyLink.deletingLastPathComponent(), withIntermediateDirectories: true)
        let link = legacyLink.deletingLastPathComponent().appendingPathComponent("bus.link-\(getpid())")
        try? manager.removeItem(at: link)
        try manager.createSymbolicLink(at: link, withDestinationURL: target)
        guard rename(link.path, legacyLink.path) == 0 else { throw Failure(message: "install: cannot replace \(legacyLink.path)", code: 1) }
    }
    return target
}

func selfTest() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-bus-test-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let bus = try Bus(root: root)
    var checks = 0
    func check(_ condition: Bool, _ what: String) throws {
        checks += 1
        guard condition else { throw Failure(message: "self-test failed: \(what)", code: 1) }
    }
    let start = Date(timeIntervalSince1970: 1_800_000_000)
    let first = try bus.append(from: "claude", to: "agy", type: "msg", text: "hello", now: start)
    let second = try bus.append(from: "agy", to: "all", type: "heartbeat", text: "alive", now: start)
    try check(first.seq == 1 && second.seq == 2, "sequence numbers rise by one")
    try check(try bus.take("agy").map(\.seq) == [1], "an agent gets what is addressed to it, not its own broadcast")
    try check(try bus.take("agy").isEmpty, "a second read returns nothing")
    try check(try bus.take("glm").map(\.seq) == [2], "a third agent gets the broadcast and not another agent's mail")
    try check(try bus.take("claude").map(\.seq) == [2], "the sender does not get its own message back")
    try bus.append(from: "claude", to: "all", type: "gpu.claim", text: "bench", minutes: 30, now: start)
    let held = Reducer.gpu(bus.events())
    try check(held.holder == "claude" && held.heldByOther(than: "agy", at: start.addingTimeInterval(60)), "a claim holds the GPU against others")
    try check(!held.heldByOther(than: "claude", at: start), "the holder may claim again")
    try check(!held.heldByOther(than: "agy", at: start.addingTimeInterval(31 * 60)), "a claim expires")
    try bus.append(from: "agy", to: "all", type: "gpu.claim", text: "late", minutes: 30, now: start.addingTimeInterval(1))
    try check(Reducer.gpu(bus.events()).holder == "claude", "a claim that lands while another holds is ignored")
    try bus.append(from: "agy", to: "all", type: "gpu.release", text: "", now: start)
    try check(Reducer.gpu(bus.events()).holder == "claude", "only the holder can release")
    try bus.append(from: "claude", to: "all", type: "gpu.release", text: "", now: start)
    try check(Reducer.gpu(bus.events()).holder == nil, "the holder's release frees the GPU")
    try bus.append(from: "claude", to: "agy", type: "review.request", text: "please", ref: "#1", now: start)
    try check(Reducer.openReviews(bus.events()).map(\.ref) == ["#1"], "a review request stays open")
    try bus.append(from: "agy", to: "claude", type: "review.verdict", text: "LGTM", ref: "#1", now: start)
    try check(Reducer.openReviews(bus.events()).isEmpty, "a verdict closes the request")
    try check((try? bus.append(from: "claude", to: "agy", type: "nonsense", text: "")) == nil, "an unknown type is refused")
    try bus.append(from: "claude", to: "all", type: "ci.busy", text: "pushed", ref: "PR#9", now: start)
    try bus.append(from: "agy", to: "all", type: "ci.busy", text: "pushed", ref: "PR#8", now: start)
    try check(Reducer.busyCI(bus.events(), at: start.addingTimeInterval(60)).compactMap(\.ref) == ["PR#9", "PR#8"], "two pushes keep CI busy")
    try bus.append(from: "claude", to: "all", type: "pr.merged", text: "merged", ref: "PR#9", now: start)
    try bus.append(from: "agy", to: "all", type: "ci.idle", text: "done", ref: "PR#8", now: start)
    try check(Reducer.busyCI(bus.events(), at: start.addingTimeInterval(60)).isEmpty, "a merge or an idle event with the same ref frees CI")
    try bus.append(from: "agy", to: "all", type: "ci.busy", text: "pushed", ref: "PR#7", now: start)
    try check(Reducer.busyCI(bus.events(), at: start.addingTimeInterval(41 * 60)).isEmpty, "a busy mark expires after 40 minutes")
    try bus.append(from: "claude", to: "all", type: "gpu.release", text: "", now: start)
    try check(try runCommand(bus, me: "claude", claim: "self-test run", minutes: 1, ref: nil, command: ["true"]) == 0, "run executes a command and returns its status")
    try check(Reducer.gpu(bus.events()).holder == nil, "run releases its claim when the command ends")
    try check(try runCommand(bus, me: "claude", claim: nil, minutes: 1, ref: nil, command: ["false"]) == 1, "run passes a failing status through")
    try check((try? refuseUnknownOptions(["tts", "--ttl", "900"])) == nil, "an unknown option is refused")
    try check((try? refuseUnknownOptions(["a -- b", "--", "x"])) != nil, "text with dashes passes")
    try check((try? Names.agent("Bad Name")) == nil && (try? Names.agent("all")) == nil, "bad agent names are refused")
    _ = try bus.take("agy")
    try check(try bus.wait("agy", timeout: 0).isEmpty, "wait with nothing new times out")
    try bus.append(from: "glm", to: "agy", type: "msg", text: "wake", now: start)
    try check(try bus.wait("agy", timeout: 5).map(\.text) == ["wake"], "wait returns an event that is already there")
    try selfTestLiveness(bus, root: root, start: start, check: check)
    try selfTestLeases(bus, start: start, check: check)
    print("self-test passed: \(checks) checks")
}

func selfTestLeases(_ bus: Bus, start: Date, check: (Bool, String) throws -> Void) throws {
    let owner = UUID()
    let peer = UUID()
    let first = Event(from: "glm", to: "all", type: "gpu.claim", text: "one", minutes: 1, runID: owner)
    let second = Event(from: "glm", to: "all", type: "gpu.claim", text: "two", minutes: 1, runID: peer)
    try bus.publish(first, at: start)
    try bus.publish(second, at: start)
    try check(Reducer.gpu(bus.events()).runID == owner, "simultaneous commands with one name cannot both enter")
    try bus.publish(first, at: start.addingTimeInterval(30))
    try bus.append(from: "glm", to: "all", type: "gpu.release", text: "", now: start)
    try check(Reducer.gpu(bus.events()).until == start.addingTimeInterval(90), "renewals belong to a run until expiry")
    try bus.publish(second, at: start.addingTimeInterval(90))
    try bus.publish(Event(from: "glm", to: "all", type: "gpu.release", text: "", runID: owner), at: start.addingTimeInterval(91))
    try check(Reducer.gpu(bus.events()).runID == peer, "a late release cannot end the next run")
    try bus.publish(Event(from: "glm", to: "all", type: "gpu.release", text: "", runID: peer))
    let update = try bus.append(from: "agy", to: "glm", type: "msg", text: "review")
    let before = bus.cursor("glm")
    let wake = try bus.wait("glm", timeout: 0, afterSequence: update.seq - 1)
    try check(wake == [update] && before == bus.cursor("glm"), "machine wake preserves unread mail")
    try check(try bus.take("glm").last == update, "the owner receives its mail after the wait")
    var invalid = ["--minutes", "0"]
    try check((try? duration(in: &invalid, fallback: 30)) == nil, "zero-length claims are rejected")
}

func selfTestLiveness(_ bus: Bus, root: URL, start: Date, check: (Bool, String) throws -> Void) throws {
    let now = start.addingTimeInterval(3600)
    bus.markSeen("agy", now: now.addingTimeInterval(-120))
    try check(liveness(bus.seen(bus.events())["agy"], now: now).hasPrefix("active"), "a poll marks an agent as seen")
    try check(liveness(bus.seen(bus.events())["claude"], now: now).hasPrefix("SILENT"), "an agent that only sent an hour ago is silent")
    try bus.append(from: "agy", to: "claude", type: "review.request", text: "please", ref: "#2", now: start)
    try check(status(bus, now: now).contains("#2 from agy to claude, waiting 1 h 0 min, claude SILENT"), "status shows a review's age and a silent reviewer")
    let fresh = root.appendingPathComponent("fresh")
    let adopted = try Bus(root: fresh, legacy: root)
    try check(adopted.events().count == bus.events().count && adopted.cursor("agy") == bus.cursor("agy"), "a new home adopts the old log and cursors")
    try adopted.append(from: "claude", to: "agy", type: "msg", text: "new", now: now)
    _ = try Bus(root: fresh, legacy: root)
    try check(adopted.events().count == bus.events().count + 1, "adoption happens once and never overwrites the new log")
}

func gpuCommand(_ bus: Bus, _ arguments: inout [String]) throws -> Int32 {
    let me = try sender()
    let minutes = try duration(in: &arguments, fallback: 60)
    let ref = option("--ref", in: &arguments)
    try refuseUnknownOptions(arguments)
    guard let action = arguments.first, ["claim", "release"].contains(action) else {
        throw Failure(message: "usage: bus.swift gpu claim <what...> [--minutes <n>] | gpu release", code: 2)
    }
    let state = Reducer.gpu(bus.events())
    if action == "release" {
        if state.holder == me, state.runID != nil, state.heldByOther(than: me, at: Date()) {
            throw Failure(message: "a running command owns this lease", code: 2)
        }
        try bus.append(from: me, to: "all", type: "gpu.release", text: "")
        print("GPU released by \(me)")
        return 0
    }
    if state.heldByOther(than: me, at: Date()) {
        throw Failure(message: "GPU is held by \(state.holder ?? "?") (\(state.what)) until \(state.until.map(Reducer.stamp.format) ?? "?")", code: 2)
    }
    try bus.append(from: me, to: "all", type: "gpu.claim", text: arguments.dropFirst().joined(separator: " "), ref: ref, minutes: minutes)
    let after = Reducer.gpu(bus.events())
    guard after.holder == me, after.runID == nil else {
        throw Failure(message: "GPU was taken first by \(after.holder ?? "?") (\(after.what))", code: 2)
    }
    print("GPU claimed by \(me) for \(minutes) min")
    let ci = Reducer.busyCI(bus.events(), at: Date())
    if !ci.isEmpty {
        let runs = ci.map { "\($0.ref ?? "?") by \($0.from)" }.joined(separator: ", ")
        FileHandle.standardError.write(Data("warning: CI is running on this Mac (\(runs)); speed numbers measured now do not count\n".utf8))
    }
    return 0
}

func readInbox(_ bus: Bus, command: String, arguments: inout [String]) throws -> Int32 {
    let value = command == "wait" ? option("--timeout", in: &arguments) : nil
    try refuseUnknownOptions(arguments)
    guard let name = arguments.first else { throw Failure(message: "missing agent name", code: 2) }
    let me = try Names.agent(name)
    if command == "peek" {
        guard let count = Int(arguments.dropFirst().first ?? "10"), count >= 0 else { throw Failure(message: "peek count must be nonnegative", code: 2) }
        Reducer.inbox(bus.events(), for: me, after: 0).suffix(count).forEach { print($0.line) }
        return 0
    }
    if command == "watch" {
        setvbuf(stdout, nil, _IOLBF, 0)
        while true { try bus.wait(me, timeout: nil).forEach { print($0.line) } }
    }
    let timeout = value.map { Double($0) ?? .nan }
    if let timeout, !timeout.isFinite || timeout < 0 { throw Failure(message: "invalid wait duration", code: 2) }
    let fresh = try bus.wait(me, timeout: timeout)
    fresh.forEach { print($0.line) }
    return fresh.isEmpty ? 3 : 0
}

func run(_ arguments: [String]) throws -> Int32 {
    var arguments = arguments
    guard let command = arguments.first else { print(usage); return 2 }
    arguments.removeFirst()
    if command == "--self-test" { try selfTest(); return 0 }
    if command == "install" {
        let source = URL(fileURLWithPath: CommandLine.arguments[0])
        guard source.pathExtension == "swift" else { throw Failure(message: "run install from the source: swift bus.swift install", code: 2) }
        let target = try install(source: source, into: Bus.home.appendingPathComponent("bin"), legacyLink: Bus.legacy.appendingPathComponent("bus"))
        print("installed \(target.path); \(Bus.legacy.appendingPathComponent("bus").path) points to it")
        return 0
    }
    let bus = try Bus()
    if let me = try? sender(), me != "user" { bus.markSeen(me) }
    switch command {
    case "send":
        let ref = option("--ref", in: &arguments)
        try refuseUnknownOptions(arguments)
        guard arguments.count >= 3 else { throw Failure(message: "usage: bus.swift send <to> <type> <text...> [--ref <id>]", code: 2) }
        let event = try bus.append(
            from: try sender(), to: try Names.agent(arguments[0], allowAll: true), type: arguments[1],
            text: arguments.dropFirst(2).joined(separator: " "), ref: ref)
        print("sent #\(event.seq) to \(event.to)")
    case "wait", "watch", "peek":
        return try readInbox(bus, command: command, arguments: &arguments)
    case "status": print(status(bus))
    case "gpu": return try gpuCommand(bus, &arguments)
    case "run":
        let me = try sender()
        guard let separator = arguments.firstIndex(of: "--") else {
            throw Failure(message: "usage: bus.swift run [--claim <what>] [--minutes <n>] [--ref <id>] -- <command...>", code: 2)
        }
        var options = Array(arguments[..<separator])
        let claim = option("--claim", in: &options)
        let minutes = try duration(in: &options, fallback: 30)
        let ref = option("--ref", in: &options)
        guard options.isEmpty else { throw Failure(message: "unknown option '\(options[0])' before --", code: 2) }
        return try runCommand(bus, me: me, claim: claim, minutes: minutes, ref: ref, command: Array(arguments[(separator + 1)...]))
    case "agents": print(Array(Set(Names.known + Reducer.lastSeen(bus.events()).keys)).sorted().joined(separator: "\n"))
    default: print(usage); return 2
    }
    return 0
}

do {
    exit(try run(Array(CommandLine.arguments.dropFirst())))
} catch let failure as Failure {
    FileHandle.standardError.write(Data((failure.message + "\n").utf8))
    exit(failure.code)
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
