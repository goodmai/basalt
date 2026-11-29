import Foundation

public enum ExpertProfileFile {
    public enum Outcome: Sendable, Equatable {
        case missing
        case refused(String)
        case loaded(ExpertRoutingProfile)
    }

    public static func load(_ url: URL, key: ExpertProfileKey) -> Outcome {
        guard let data = FileManager.default.contents(atPath: url.path) else {
            return FileManager.default.fileExists(atPath: url.path) ? .refused("the file is not readable") : .missing
        }
        let profile: ExpertRoutingProfile
        do {
            profile = try ExpertRoutingProfile.decodeJSON(data)
        } catch {
            return .refused("\(error)")
        }
        guard profile.key == key else {
            return .refused("it was saved for \(profile.key?.description ?? "a profile without a revision and quantization key"), the loaded model is \(key)")
        }
        return .loaded(profile)
    }

    public static func save(_ profile: ExpertRoutingProfile, to url: URL) throws(BasaltError) {
        let data = try profile.encodeJSON()
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url, options: .atomic)
        } catch {
            throw .inferenceError("expert profile \(url.path) could not be written: \(error.localizedDescription)")
        }
    }
}

public actor ExpertProfileKeeper {
    public typealias Snapshot = @Sendable () async -> ExpertRoutingProfile?

    public nonisolated let url: URL
    private let interval: Duration
    private let snapshot: Snapshot
    private let sleep: @Sendable (Duration) async throws -> Void
    private var timer: Task<Void, Never>?
    private var finished = false
    public private(set) var saves = 0
    private let logger = BasaltLogger(module: "ExpertProfile")

    public init(
        url: URL, interval: Duration,
        sleep: @escaping @Sendable (Duration) async throws -> Void = { try await ContinuousClock().sleep(for: $0) },
        snapshot: @escaping Snapshot
    ) {
        (self.url, self.interval, self.sleep, self.snapshot) = (url, interval, sleep, snapshot)
    }

    public func start() {
        guard timer == nil, !finished else { return }
        timer = Task { [weak self, interval, sleep] in
            while (try? await sleep(interval)) != nil {
                guard let self else { return }
                await self.save()
            }
        }
    }

    @discardableResult
    public func save() async -> Bool {
        guard let profile = await snapshot() else { return false }
        do {
            try ExpertProfileFile.save(profile, to: url)
            saves += 1
            return true
        } catch {
            logger.warn("\(error)")
            return false
        }
    }

    @discardableResult
    public func finish() async -> Bool {
        finished = true
        let running = timer
        timer = nil
        running?.cancel()
        await running?.value
        return await save()
    }
}
