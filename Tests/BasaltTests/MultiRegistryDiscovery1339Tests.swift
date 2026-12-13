import ArgumentParser
import CryptoKit
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("Multi-Registry ModelScope, Mirrors, Download Queue & Zero-Copy Discovery (#1339)")
struct MultiRegistryDiscovery1339Tests {
    @Test("ModelRegistrySource parsing, binary GiB formatting, and HF/MS mirror URL rewriting")
    func mirrorConfigAndBinaryFormatting() throws {
        #expect(ModelRegistrySource(parsing: "hf") == .huggingFace)
        #expect(ModelRegistrySource(parsing: "modelscope") == .modelScope)
        #expect(ModelRegistrySource(parsing: "local") == .local)
        #expect(ModelRegistrySource(parsing: "unknown") == nil)

        #expect(BinarySizeFormatter.format(2 * 1_073_741_824) == "2.00 GiB")
        #expect(BinarySizeFormatter.format(512 * 1_048_576) == "512.0 MiB")

        let env = BasaltEnvironment(["HF_ENDPOINT": "https://hf-mirror.com/", "MODELSCOPE_ENDPOINT": "https://mirror.modelscope.cn/"])
        let cfg = try HubMirrorConfig.resolved(environment: env)
        #expect(cfg.effectiveHFEndpoint == "https://hf-mirror.com")
        #expect(cfg.effectiveMSEndpoint == "https://mirror.modelscope.cn")
        #expect(cfg.metadataTimeoutSeconds >= 45.0)

        let hfURL = try cfg.hfResolveURL(repoId: "mlx-community/Qwen3-4B-4bit", path: "config.json")
        #expect(hfURL.absoluteString == "https://hf-mirror.com/mlx-community/Qwen3-4B-4bit/resolve/main/config.json")

        let msURL = try cfg.msResolveURL(repoId: "Qwen/Qwen3-4B-MLX", path: "model.safetensors")
        #expect(msURL.absoluteString == "https://mirror.modelscope.cn/models/Qwen/Qwen3-4B-MLX/resolve/master/model.safetensors")

        #expect(throws: HubMirrorError.self) {
            _ = try HubMirrorConfig.resolved(hfOverride: "file:///etc/passwd")
        }
        #expect(throws: HubMirrorError.self) {
            _ = try cfg.msResolveURL(repoId: "bad/../repo", path: "config.json")
        }
        #expect(throws: HubMirrorError.self) {
            _ = try cfg.msResolveURL(repoId: "Qwen/Qwen3", path: "../secret")
        }
    }

    @Test("ModelScopeHubClient parses search results, file trees, and cherry-picks GGUF + paired mmproj")
    func modelScopeParsingAndSelectiveFiles() throws {
        let searchJSON = #"""
        {"Data":{"Models":[
          {"Path":"Qwen","Name":"Qwen3-4B-MLX-4bit","Downloads":42000,"Stars":310},
          {"Path":"deepseek-ai","Name":"DeepSeek-R1-Distill","Downloads":99000,"Stars":800}
        ]}}
        """#
        let parsed = try ModelScopeHubClient.parseSearchResponse(
            Data(searchJSON.utf8),
            localInventory: ["Qwen/Qwen3-4B-MLX-4bit"]
        )
        #expect(parsed.count == 2)
        #expect(parsed[0].id == "Qwen/Qwen3-4B-MLX-4bit")
        #expect(parsed[0].alreadyDownloaded)
        #expect(!parsed[1].alreadyDownloaded)

        let filesJSON = #"""
        {"Data":{"Files":[
          {"Path":"model-q4.gguf","Size":4294967296,"Sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","Type":"blob"},
          {"Path":"mmproj-model-f16.gguf","Size":536870912,"Type":"blob"},
          {"Path":"../escape.gguf","Size":100,"Type":"blob"},
          {"Path":"README.md","Size":2048,"Type":"blob"}
        ]}}
        """#
        let files = try ModelScopeHubClient.parseFileTreeResponse(Data(filesJSON.utf8))
        #expect(files.count == 3)
        #expect(files[0].sizeHuman == "4.00 GiB")
        let selected = ModelScopeHubClient.selectFiles(from: files, requestedFiles: ["model-q4.gguf"])
        #expect(selected.map(\.path) == ["model-q4.gguf", "mmproj-model-f16.gguf"])
    }

    @Test("Persistent resumable download queue survives restart with 0600 permissions and verifies SHA-256")
    func downloadQueuePersistenceAndSHA256() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-dlq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let queueFile = dir.appendingPathComponent("download-queue.json")
        let store1 = DownloadQueueStore(fileURL: queueFile, now: 1000)
        var initialJob = DownloadJobItem(
            id: "job-1",
            source: .modelScope,
            repoId: "Qwen/Qwen3-4B-MLX",
            destinationPath: dir.path,
            mirrorURL: "https://modelscope.cn",
            selectedFiles: ["model.safetensors"]
        )
        initialJob.totalBytes = 1000
        let job = try await store1.enqueue(initialJob)
        _ = try await store1.markProgress(id: job.id, downloadedBytes: 400, totalBytes: 1000, now: 1005)

        let attrs = try FileManager.default.attributesOfItem(atPath: queueFile.path)
        let perms = (attrs[.posixPermissions] as? NSNumber)?.uint16Value
        #expect(perms == 0o600)

        let store2 = DownloadQueueStore(fileURL: queueFile, now: 2000)
        let reloaded = await store2.jobs
        #expect(reloaded.count == 1)
        #expect(reloaded[0].status == .pending)
        #expect(reloaded[0].downloadedBytes == 400)

        _ = try await store2.pause(id: "job-1", now: 2010)
        #expect(await store2.jobs.first?.status == .paused)
        _ = try await store2.resume(id: "job-1", now: 2020)
        #expect(await store2.jobs.first?.status == .pending)

        let weightFile = dir.appendingPathComponent("weights.bin")
        let payload = Data("basalt-verified-weight-payload".utf8)
        try payload.write(to: weightFile)
        let expectedHex = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let verified = try DownloadQueueStore.verifyFileSHA256(at: weightFile, expectedHex: expectedHex)
        #expect(verified == expectedHex)

        #expect(throws: DownloadVerificationError.self) {
            _ = try DownloadQueueStore.verifyFileSHA256(
                at: weightFile,
                expectedHex: String(repeating: "0", count: 64)
            )
        }
    }
}

extension MultiRegistryDiscovery1339Tests {
    private static func seedLocalFixtures(root: URL, secretFile: URL) throws -> (modelDir: URL, ollama: URL, lmStudio: URL) {
        let modelDir = root.appendingPathComponent("custom-models")
        let mlxDir = modelDir.appendingPathComponent("mlx-community/Qwen3-4B-4bit")
        let ggufDir = modelDir.appendingPathComponent("bartowski/Qwen2.5-VL-7B")
        try FileManager.default.createDirectory(at: mlxDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: ggufDir, withIntermediateDirectories: true)
        try Data("{\"model_type\":\"qwen3\"}".utf8).write(to: mlxDir.appendingPathComponent("config.json"))
        try Data("weights".utf8).write(to: mlxDir.appendingPathComponent("model.safetensors"))
        try Data("gguf1".utf8).write(to: ggufDir.appendingPathComponent("qwen-00001-of-00002.gguf"))
        try Data("gguf2".utf8).write(to: ggufDir.appendingPathComponent("qwen-00002-of-00002.gguf"))
        try Data("vision".utf8).write(to: ggufDir.appendingPathComponent("mmproj-model-f16.gguf"))
        try FileManager.default.createSymbolicLink(at: ggufDir.appendingPathComponent("escaped.gguf"), withDestinationURL: secretFile)

        let ollamaRoot = root.appendingPathComponent("ollama")
        let ollamaBlobs = ollamaRoot.appendingPathComponent("blobs")
        let ollamaManifestDir = ollamaRoot.appendingPathComponent("manifests/registry.ollama.ai/library/qwen3")
        try FileManager.default.createDirectory(at: ollamaBlobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: ollamaManifestDir, withIntermediateDirectories: true)
        let modelHex = String(repeating: "a", count: 64)
        let projHex = String(repeating: "b", count: 64)
        let evilHex = String(repeating: "c", count: 64)
        try Data("ollama-gguf".utf8).write(to: ollamaBlobs.appendingPathComponent("sha256-\(modelHex)"))
        try Data("ollama-mmproj".utf8).write(to: ollamaBlobs.appendingPathComponent("sha256-\(projHex)"))
        try FileManager.default.createSymbolicLink(at: ollamaBlobs.appendingPathComponent("sha256-\(evilHex)"), withDestinationURL: secretFile)
        let validManifest = #"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:\#(modelHex)"},{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:\#(projHex)"}]}"#
        let escapedManifest = #"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:\#(evilHex)"}]}"#
        try Data(validManifest.utf8).write(to: ollamaManifestDir.appendingPathComponent("4b"))
        try Data(escapedManifest.utf8).write(to: ollamaManifestDir.appendingPathComponent("evil"))

        let lmStudioRoot = root.appendingPathComponent("lmstudio")
        let lmRepo = lmStudioRoot.appendingPathComponent("lmstudio-community/gemma-4-GGUF")
        try FileManager.default.createDirectory(at: lmRepo, withIntermediateDirectories: true)
        try Data("lm-gguf".utf8).write(to: lmRepo.appendingPathComponent("gemma-4-Q4_K_M.gguf"))
        return (modelDir, ollamaRoot, lmStudioRoot)
    }

    @Test("Zero-copy LocalLibraryScanner discovers 2-level MLX/GGUF + mmproj, Ollama blobs, LM Studio, and blocks escaping symlinks")
    func zeroCopyDiscoveryAndSymlinkContainment() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-discover-\(UUID().uuidString)")
        let outside = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-outside-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let secretFile = outside.appendingPathComponent("secret.gguf")
        try Data("secret".utf8).write(to: secretFile)
        let fixtures = try Self.seedLocalFixtures(root: root, secretFile: secretFile)

        let report = LocalLibraryScanner.scanAll(
            modelDirs: [fixtures.modelDir],
            includeOllama: true,
            includeLMStudio: true,
            ollamaRoot: fixtures.ollama,
            lmStudioRoot: fixtures.lmStudio
        )
        let ids = Set(report.models.map(\.id))
        #expect(ids.contains("mlx-community/Qwen3-4B-4bit"))
        #expect(ids.contains("bartowski/Qwen2.5-VL-7B/qwen-00001-of-00002"))
        #expect(!ids.contains("bartowski/Qwen2.5-VL-7B/qwen-00002-of-00002"))
        #expect(!ids.contains("bartowski/Qwen2.5-VL-7B/escaped"))
        let paired = try #require(report.models.first { $0.id == "bartowski/Qwen2.5-VL-7B/qwen-00001-of-00002" })
        #expect(paired.mmprojPath?.hasSuffix("mmproj-model-f16.gguf") == true)

        let ollamaModel = try #require(report.models.first { $0.source == .ollama })
        #expect(ollamaModel.id == "ollama/qwen3:4b")
        #expect(ollamaModel.format == .gguf)
        #expect(ollamaModel.mmprojPath != nil)
        #expect(report.models.filter { $0.source == .ollama }.count == 1)

        let lmModel = try #require(report.models.first { $0.source == .lmStudio })
        #expect(lmModel.format == .gguf)
    }

    @Test("REST /admin/api/downloads, /admin/api/library/discover, /admin/api/reload (read-only 0555 dir), and CLI commands")
    func adminLibraryRESTAndReadOnlyReload() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-ro-\(UUID().uuidString)")
        let readOnlyDir = root.appendingPathComponent("ro-models")
        let repoDir = readOnlyDir.appendingPathComponent("org/ro-model")
        try FileManager.default.createDirectory(at: repoDir, withIntermediateDirectories: true)
        try Data("gguf-ro".utf8).write(to: repoDir.appendingPathComponent("ro.gguf"))
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: repoDir.path)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: readOnlyDir.path)
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: readOnlyDir.path)
            try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: repoDir.path)
            try? FileManager.default.removeItem(at: root)
        }

        let queueStore = DownloadQueueStore(fileURL: root.appendingPathComponent("queue.json"))
        let settingsStore = AtomicServerSettingsStore(initial: RuntimeServerSettings(modelDirs: [readOnlyDir.path]))
        let admin = AdminLibraryController(queue: queueStore, settings: settingsStore)

        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 4096, telemetry: TelemetryTracker())
        let config = try ServerConfig(modelPath: "org/mock", restPort: 8080, host: "127.0.0.1", apiKey: "admin-key")
        let app = Application(router: RESTServer(orchestrator: orchestrator, config: config).withAdminLibrary(admin).makeRouter())
        let auth: HTTPFields = [.authorization: "Bearer admin-key", .contentType: "application/json"]

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/admin/api/reload",
                method: .post,
                headers: auth,
                body: ByteBuffer(string: "{}")
            ) { res in
                #expect(res.status == .ok)
                let report = try JSONDecoder().decode(LocalLibraryScanReport.self, from: Data(buffer: res.body))
                #expect(report.models.count == 1)
                #expect(report.models[0].readOnly)
            }
            try await client.execute(
                uri: "/admin/api/downloads",
                method: .post,
                headers: auth,
                body: ByteBuffer(string: #"{"source":"ms","repo_id":"Qwen/Qwen3-4B","mirror_url":"https://modelscope.cn"}"#)
            ) { res in
                #expect(res.status == .created)
            }
            try await client.execute(uri: "/admin/api/downloads", method: .get, headers: [.authorization: "Bearer admin-key"]) { res in
                #expect(res.status == .ok)
                let jobs = try JSONDecoder().decode([DownloadJobItem].self, from: Data(buffer: res.body))
                #expect(jobs.count == 1)
                #expect(jobs[0].source == .modelScope)
            }
        }

        _ = try SearchSubcommand.parse(["--source", "ms", "--mirror", "https://modelscope.cn", "Qwen3"])
        _ = try PullSubcommand.parse(["--source", "hf", "--mirror", "https://hf-mirror.com", "--queue-only", "mlx-community/Qwen3-4B-4bit"])
        _ = try DiscoverSubcommand.parse(["--include-ollama", "--include-lmstudio", "--json"])
    }
}
