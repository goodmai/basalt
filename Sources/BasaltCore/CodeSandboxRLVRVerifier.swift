import Foundation

public struct CodeSandboxRLVRVerifier: RLVRVerifier {
    public let driver: any ContainerRuntimeDriving
    public let defaultImage: String?
    public let defaultTimeoutSeconds: Int
    public let formatWeight: Float

    public init(
        driver: any ContainerRuntimeDriving = ContainerRuntimeDriver(),
        defaultImage: String? = nil,
        defaultTimeoutSeconds: Int = 10,
        formatWeight: Float = 0.0
    ) {
        self.driver = driver
        self.defaultImage = defaultImage
        self.defaultTimeoutSeconds = max(1, min(defaultTimeoutSeconds, 120))
        self.formatWeight = max(0, formatWeight)
    }

    public static func validateImage(_ rawImage: String) throws(BasaltError) -> ContainerImageRef {
        let trimmed = rawImage.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidRequestStructure(details: "grpo: --grpo-verifier code requires an @sha256: pinned container image")
        }
        let pathHead = trimmed.split(separator: "@", maxSplits: 1)[0]
        let normalized = pathHead.contains("/") ? trimmed : "docker.io/library/\(trimmed)"
        let ref: ContainerImageRef
        do {
            ref = try ContainerImageRef.parse(normalized, defaultRegistry: "docker.io")
        } catch {
            throw .invalidRequestStructure(details: "grpo: invalid sandbox image '\(rawImage)': \(error.localizedDescription)")
        }
        guard ref.isPinnedDigest, ref.digest?.hasPrefix("sha256:") == true else {
            throw .invalidRequestStructure(details: "grpo: --grpo-verifier code requires an @sha256: pinned image digest, got '\(rawImage)'")
        }
        return ref
    }

    public static func validateTasks(_ tasks: [RLVRTask], defaultImage: String?) throws(BasaltError) {
        for (index, task) in tasks.enumerated() {
            let raw = task.metadata["image"] ?? defaultImage ?? ""
            guard !raw.isEmpty else {
                throw .invalidRequestStructure(details: "grpo: task \(index + 1) is missing metadata.image and --grpo-sandbox-image was not set")
            }
            _ = try validateImage(raw)
        }
    }

    public func score(task: RLVRTask, response: String) async -> RLVRScore {
        let rawImage = task.metadata["image"] ?? defaultImage ?? ""
        guard let imageRef = try? Self.validateImage(rawImage) else {
            return RLVRScore(scalar: 0, channels: [RLVRRewardChannel(name: "tests_passed", value: 0, weight: 1.0)], passed: false)
        }
        let timeoutSeconds = max(1, min(task.metadata["timeout_s"].flatMap(Int.init) ?? defaultTimeoutSeconds, 120))
        let code = Self.extractCode(from: response)
        let passed = await runInContainer(image: imageRef, code: code, tests: task.answer, timeoutSeconds: timeoutSeconds)
        let value: Float = passed ? 1.0 : 0.0
        var channels = [RLVRRewardChannel(name: "tests_passed", value: value, weight: 1.0)]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: value + fmtBonus, channels: channels, passed: passed)
    }

    private func runInContainer(image: ContainerImageRef, code: String, tests: String, timeoutSeconds: Int) async -> Bool {
        let workspace = FileManager.default.temporaryDirectory.appending(path: "basalt-rlvr-code-\(UUID().uuidString)")
        defer {
            withTaskCancellationShield { try? FileManager.default.removeItem(at: workspace) }
        }
        do {
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try Data(code.utf8).write(to: workspace.appending(component: "solution.py"))
            try Data(tests.utf8).write(to: workspace.appending(component: "test_harness.py"))
        } catch {
            return false
        }
        let spec = ContainerLaunchSpec(
            name: "basalt-rlvr-\(UUID().uuidString.prefix(8))",
            image: image,
            command: ["python3", "-B", "/workspace/task/test_harness.py"],
            readOnlyMounts: [ContainerMount(hostPath: workspace.path, containerPath: "/workspace/task", readOnly: true)],
            memoryLimitMB: 512
        )
        var sandboxSpec = spec
        sandboxSpec.network = .none
        sandboxSpec.cpuCores = 1
        return await executeWithTimeout(spec: sandboxSpec, timeoutSeconds: timeoutSeconds)
    }

    private func executeWithTimeout(spec: ContainerLaunchSpec, timeoutSeconds: Int) async -> Bool {
        let driver = self.driver
        do {
            return try await withThrowingTaskGroup(of: Bool.self) { group in
                group.addTask {
                    let result = try await driver.run(
                        spec: spec,
                        environment: ["PYTHONPATH": "/workspace/task", "PYTHONDONTWRITEBYTECODE": "1"],
                        runtime: .auto
                    )
                    return result.exitCode == 0
                }
                group.addTask {
                    try await Task.sleep(for: .seconds(timeoutSeconds))
                    return false
                }
                let first = try await group.next() ?? false
                group.cancelAll()
                return first
            }
        } catch {
            return false
        }
    }

    public static func extractCode(from response: String) -> String {
        let text = FormatTagVerifier.extractAnswer(from: response) ?? response
        if let start = text.range(of: "```python\n") ?? text.range(of: "```py\n") ?? text.range(of: "```\n"),
           let end = text.range(of: "\n```", range: start.upperBound ..< text.endIndex) {
            return String(text[start.upperBound ..< end.lowerBound])
        }
        return text
    }
}
