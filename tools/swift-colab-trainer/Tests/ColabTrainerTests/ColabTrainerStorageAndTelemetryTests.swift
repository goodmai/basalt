import ColabTrainerCore
import ColabTrainerRuntime
import Foundation
import Testing

@Suite("Swift Colab Trainer Storage and Telemetry")
struct ColabTrainerStorageAndTelemetryTests {
    @Test("PureCrypto matches NIST SHA-256 and RFC 4231 HMAC-SHA256 vectors")
    func cryptoVectors() {
        #expect(PureCrypto.sha256Hex(Data("abc".utf8)) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        let key = Data(repeating: 0x0b, count: 20)
        #expect(PureCrypto.hmacSHA256Hex(key: key, message: Data("Hi There".utf8)) == "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7")
        #expect(PureCrypto.constantTimeEqual("abcd", "abcd"))
        #expect(!PureCrypto.constantTimeEqual("abcd", "abce") && !PureCrypto.constantTimeEqual("abc", "abcd"))
    }

    @Test("AtomicFileCheckpointStore uses unique filenames, persists champion across restart, and rejects escapes or symlinks")
    func checkpointHardening() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-ckpt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try AtomicFileCheckpointStore(directory: dir.path, minImprovement: 0.0)
        let r1 = try await store.save(runID: "run1", generationID: "g1", progress: CheckpointProgress(step: 1, epoch: 0, loss: 2.0, learningRate: 1e-3), payload: Data("v1".utf8))
        let r1b = try await store.save(runID: "run1", generationID: "g1", progress: CheckpointProgress(step: 1, epoch: 0, loss: 2.5, learningRate: 1e-3), payload: Data("v1b".utf8))
        #expect(r1.digest.isChampion && !r1b.digest.isChampion && r1.digest.filename != r1b.digest.filename)
        let reopened = try AtomicFileCheckpointStore(directory: dir.path, minImprovement: 0.0)
        let r2 = try await reopened.save(runID: "run1", generationID: "g1", progress: CheckpointProgress(step: 2, epoch: 0, loss: 2.2, learningRate: 1e-3), payload: Data("v2".utf8))
        #expect(!r2.digest.isChampion)
        let loaded = try #require(try await reopened.loadLatest(runID: "run1"))
        #expect(loaded.record.progress.step == 2 && loaded.payload == Data("v2".utf8))

        let runDir = dir.appendingPathComponent("run1")
        let outside = dir.appendingPathComponent("outside.bin")
        try Data("secret".utf8).write(to: outside)
        let escapedRecord = CheckpointRecord(runID: "run1", generationID: "g1", progress: CheckpointProgress(step: 3, epoch: 0, loss: 1.0, learningRate: 1e-3), digest: CheckpointDigest(sha256Hex: PureCrypto.sha256Hex(Data("secret".utf8)), filename: "../outside.bin", isChampion: true, payloadBytes: 6))
        try JSONEncoder().encode(escapedRecord).write(to: runDir.appendingPathComponent("latest.meta.json"))
        await #expect(throws: ColabTrainerError.self) { _ = try await reopened.loadLatest(runID: "run1") }

        let wrongRun = CheckpointRecord(runID: "other", generationID: "g1", progress: CheckpointProgress(step: 1, epoch: 0, loss: 1.0, learningRate: 1e-3), digest: r1.digest)
        try JSONEncoder().encode(wrongRun).write(to: runDir.appendingPathComponent("latest.meta.json"))
        await #expect(throws: ColabTrainerError.self) { _ = try await reopened.loadLatest(runID: "run1") }
    }

    @Test("DurableJSONLSpoolSink reloads WAL tail and acknowledges only exact identity")
    func spoolReloadAndExactAck() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-wal-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let spoolPath = dir.appendingPathComponent("spool.jsonl").path
        let e1 = TelemetryEnvelope(identity: TelemetryIdentity(runID: "r1", generationID: "g1", epoch: 0, seq: 1), mode: .train, timestampUnix: 10, payload: TelemetryPayload(kind: "tick"))
        let e2 = TelemetryEnvelope(identity: TelemetryIdentity(runID: "r2", generationID: "g2", epoch: 0, seq: 1), mode: .train, timestampUnix: 11, payload: TelemetryPayload(kind: "tick"))
        let e3 = TelemetryEnvelope(identity: TelemetryIdentity(runID: "r1", generationID: "g1", epoch: 1, seq: 1), mode: .train, timestampUnix: 12, payload: TelemetryPayload(kind: "tick"))
        let sink = DurableJSONLSpoolSink(spoolPath: spoolPath, maxSpoolBytes: 4_096)
        try await sink.emit(e1); try await sink.emit(e2); try await sink.emit(e3)
        try await sink.acknowledgeExact(e1.identity)
        let reloaded = DurableJSONLSpoolSink(spoolPath: spoolPath, maxSpoolBytes: 4_096)
        let remaining = await reloaded.drainAll()
        #expect(remaining.map(\.identity) == [e2.identity, e3.identity])

        let line3 = try JSONEncoder().encode(e3)
        let tiny = DurableJSONLSpoolSink(spoolPath: spoolPath, maxSpoolBytes: line3.count + 2)
        let tailOnly = await tiny.drainAll()
        #expect(tailOnly.map(\.identity) == [e3.identity])
    }

    @Test("CompositeTelemetrySink keeps failed head on HTTP 503 and preserves events when endpoint is nil")
    func compositeFIFODoesNotDropEvents() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-fifo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let nilSpool = DurableJSONLSpoolSink(spoolPath: dir.appendingPathComponent("nil.jsonl").path, maxSpoolBytes: 8_192)
        let nilRemote = try HTTPPushTelemetrySink(transport: HostTransportConfig(endpointURL: nil))
        let nilComposite = CompositeTelemetrySink(spool: nilSpool, remote: nilRemote)
        let sample = TelemetryEnvelope(identity: TelemetryIdentity(runID: "r1", generationID: "g1", epoch: 0, seq: 1), mode: .train, timestampUnix: 10, payload: TelemetryPayload(kind: "tick"))
        try await nilComposite.emit(sample)
        #expect(await nilSpool.drainAll().count == 1)

        #expect(throws: ColabTrainerError.self) {
            let remoteCfg = try HostTransportConfig(endpointURL: "https://remote.example.org/ingest", allowedHosts: ["remote.example.org"], hmacSecretEnvName: "DEFINITELY_UNSET_BASALT_TEST_KEY")
            _ = try HTTPPushTelemetrySink(transport: remoteCfg)
        }

        let stub = try runLocal503Stub()
        defer { stub.terminate(); stub.waitUntilExit() }
        let port = try #require(stub.port)
        let liveSpool = DurableJSONLSpoolSink(spoolPath: dir.appendingPathComponent("live.jsonl").path, maxSpoolBytes: 8_192)
        let liveRemote = try HTTPPushTelemetrySink(transport: HostTransportConfig(endpointURL: "http://127.0.0.1:\(port)/v1/telemetry"), failureThreshold: 10)
        let liveComposite = CompositeTelemetrySink(spool: liveSpool, remote: liveRemote)
        for seq: UInt64 in 1 ... 3 {
            let env = TelemetryEnvelope(identity: TelemetryIdentity(runID: "rf", generationID: "gf", epoch: 0, seq: seq), mode: .train, timestampUnix: Double(seq), payload: TelemetryPayload(kind: "tick"))
            try await liveComposite.emit(env)
        }
        let pending = await liveSpool.drainAll()
        #expect(pending.map(\.seq) == [1, 2, 3])
    }

    @Test("dryRun registry isolates checkpoint store and telemetry sink")
    func dryRunIsolation() throws {
        let cfg = try TrainerConfig(
            identity: RunIdentityConfig(runID: "dry", mode: .bench, dryRun: true),
            hyperparameters: TrainingHyperparameters(totalSteps: 2, checkpointInterval: 1, telemetryInterval: 1, learningRate: 1e-3, batchSize: 1, seqLength: 16),
            adapters: AdapterSelection(compute: .cpuNative, checkpoint: .atomicFS, collector: .nvidiaSMI, sink: .composite),
            transport: HostTransportConfig(endpointURL: "http://127.0.0.1:9/v1/telemetry"),
            watchdog: WatchdogThresholds(),
            paths: TrainerPaths(checkpointDirectory: "/nonexistent/dry/ckpt", spoolPath: "/nonexistent/dry/spool.jsonl")
        )
        let deps = try DefaultAdapterRegistry.buildDependencies(from: cfg)
        #expect(deps.checkpointStore.name == "in-memory" && deps.telemetrySink.name == "null-dry-run")
    }

    private func runLocal503Stub() throws -> (process: Process, port: Int?, terminate: () -> Void, waitUntilExit: () -> Void) {
        let py = """
        import http.server, json, sys
        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers.get('Content-Length','0')); body = json.loads(self.rfile.read(n))
                code = 503 if body['seq'] == 1 else 200
                raw = json.dumps({'status':'accepted','runID':body['runID'],'generationID':body['generationID'],'epoch':body['epoch'],'seq':body['seq']}).encode()
                self.send_response(code); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(raw))); self.send_header('Connection','close'); self.end_headers(); self.wfile.write(raw); self.wfile.flush()
        s = http.server.HTTPServer(('127.0.0.1', 0), H)
        s.timeout = 2.0
        print(s.server_address[1], flush=True)
        for _ in range(8):
            s.handle_request()
        s.server_close()
        """
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = ["python3", "-c", py]
        let out = Pipe()
        proc.standardOutput = out
        proc.standardInput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try proc.run()
        let lineData = out.fileHandleForReading.readLineOrPrefix(maxBytes: 64)
        try? out.fileHandleForReading.close()
        let port = Int(String(decoding: lineData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines))
        return (proc, port, { proc.terminate() }, { proc.waitUntilExit() })
    }
}

private extension FileHandle {
    func readLineOrPrefix(maxBytes: Int) -> Data {
        var result = Data()
        while result.count < maxBytes {
            guard let chunk = try? self.read(upToCount: 1), !chunk.isEmpty else { break }
            if chunk[0] == 0x0A { break }
            result.append(chunk)
        }
        return result
    }
}
