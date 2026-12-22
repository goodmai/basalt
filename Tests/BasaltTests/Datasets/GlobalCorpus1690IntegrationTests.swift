@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Synchronization
import Testing

private struct MockCorpusByteTransport: CorpusByteStreamTransport {
    let handler: @Sendable (URLRequest, CorpusTransferLimits) throws(BasaltError) -> CorpusStreamResponse

    func stream(
        _ request: URLRequest,
        limits: CorpusTransferLimits,
        allowedHosts: Set<String>?
    ) async throws(BasaltError) -> CorpusStreamResponse {
        guard let url = request.url else { throw .invalidRequestStructure(details: "missing_url") }
        try CorpusSSRFGuard.validate(url, allowedHosts: allowedHosts)
        return try handler(request, limits)
    }
}

private final class CountingCorpusHost: CorpusExecutionHost {
    let calls = Mutex<Int>(0)
    let inner: any CorpusExecutionHost

    init(inner: any CorpusExecutionHost) {
        self.inner = inner
    }

    func inspectMix(_ mix: ValidatedCorpusMix, maxPreviewRows: Int) async throws(BasaltError) -> CorpusInspectResult {
        calls.withLock { $0 += 1 }
        return try await inner.inspectMix(mix, maxPreviewRows: maxPreviewRows)
    }

    func verifyMixBeforeRun(_ mix: ValidatedCorpusMix) async throws(BasaltError) -> SampledCorpusBatch {
        calls.withLock { $0 += 1 }
        return try await inner.verifyMixBeforeRun(mix)
    }

    func materializeForTraining(mix: ValidatedCorpusMix, expectedManifestSHA256: String) async throws(BasaltError) -> SampledCorpusBatch {
        calls.withLock { $0 += 1 }
        return try await inner.materializeForTraining(mix: mix, expectedManifestSHA256: expectedManifestSHA256)
    }
}

private struct DriftCorpusHost: CorpusExecutionHost {
    func inspectMix(_ mix: ValidatedCorpusMix, maxPreviewRows: Int) async throws(BasaltError) -> CorpusInspectResult {
        throw .invalidRequestStructure(details: "corpusDrift: simulated local file edit")
    }

    func verifyMixBeforeRun(_ mix: ValidatedCorpusMix) async throws(BasaltError) -> SampledCorpusBatch {
        throw .invalidRequestStructure(details: "corpusDrift: simulated local file edit")
    }

    func materializeForTraining(mix: ValidatedCorpusMix, expectedManifestSHA256: String) async throws(BasaltError) -> SampledCorpusBatch {
        throw .invalidRequestStructure(details: "corpusDrift: simulated local file edit")
    }
}

@Suite("Adapters, Preview-Training Parity, Local Drift & REST/CLI/UI (#1690)")
struct GlobalCorpusIntegration1690Tests {
    @Test("Available HF and local adapters deliver records with split filtering before rowBudget, reject unsealed materialize, and detect local drift")
    func adaptersParityAndLocalDrift() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-1690-live-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let localFile = root.appendingPathComponent("local.jsonl")
        let initialJSONL = """
        {"id":"loc-test","text":"test split must not leak","split":"test","license_spdx":"CC-BY-4.0","commercial_use":true}
        {"id":"loc-1","text":"local scientific row one","split":"train","license_spdx":"CC-BY-4.0","commercial_use":true}
        {"id":"loc-2","text":"local scientific row two","split":"train","license_spdx":"CC-BY-4.0","commercial_use":true}
        """
        try Data(initialJSONL.utf8).write(to: localFile)

        let validated = try CorpusMixValidator.validate(Self.fiveAdapterMixRequest())
        let host = LiveCorpusExecutionHost(transport: Self.makeMockTransport(), localRoot: root)

        do {
            _ = try await host.materializeForTraining(mix: validated, expectedManifestSHA256: validated.manifestSHA256)
            Issue.record("Expected unsealed mix materialize rejection")
        } catch {
            #expect(error.localizedDescription.contains("corpusDrift"))
        }

        let preview = try await host.inspectMix(validated, maxPreviewRows: 16)
        #expect(!preview.previewRows.contains { $0.id == "loc-test" })

        let training1 = try await host.materializeForTraining(
            mix: preview.sealedMix,
            expectedManifestSHA256: preview.manifestSHA256
        )
        let training2 = try await host.verifyMixBeforeRun(preview.sealedMix)
        #expect(training1.rows == preview.previewRows)
        #expect(training1.rows == training2.rows)
        #expect(training1.selectedRowsFingerprintSHA256 == preview.selectedRowsFingerprintSHA256)

        let mutated = #"{"id":"loc-1","text":"tampered scientific row","split":"train","license_spdx":"CC-BY-4.0","commercial_use":true}"#
        try Data(mutated.utf8).write(to: localFile)
        do {
            _ = try await host.verifyMixBeforeRun(preview.sealedMix)
            Issue.record("Expected corpusDrift after in-place local JSONL edit")
        } catch {
            #expect(error.localizedDescription.contains("corpusDrift"))
        }

        let badHFRows = Data(#"{"features":[{"feature_idx":0,"name":"input"}],"rows":[{"row_idx":0,"row":{"input":"foo","output":"bar"},"truncated_cells":[]}],"num_rows_total":1,"num_rows_per_page":100,"partial":false}"#.utf8)
        let hfSource = try #require(validated.resolvedSources.first { $0.sourceID == "common-corpus" })
        #expect(throws: BasaltError.self) {
            _ = try CorpusRecordJSONParser.parseHFRows(badHFRows, source: hfSource)
        }
    }
}

extension GlobalCorpusIntegration1690Tests {
    @Test("H61: HF /rows PaginatedResponse without synthetic revision decodes cleanly, verifies raw-bytes digest, rejects pinnedRevision, and detects drift")
    func h61HFRowsContractAndDigest() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-1690-h61-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let initialRaw = Self.hfPaginatedJSON(rowsJSON: #"[{"row_idx":0,"row":{"id":"hf-1","text":"hf open science text","license_spdx":"CC-BY-4.0","commercial_use":true},"truncated_cells":[]}]"#, total: 1)
        let currentBody = Mutex<Data>(initialRaw)
        let capturedURLs = Mutex<[String]>([])
        let transport = MockCorpusByteTransport { request, _ in
            capturedURLs.withLock { $0.append(request.url?.absoluteString ?? "") }
            return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: currentBody.withLock { $0 })
        }
        let host = LiveCorpusExecutionHost(transport: transport, localRoot: root)
        let baseMix = try CorpusMixValidator.validate(CorpusMixRequest(
            sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)],
            compliance: CorpusComplianceConfig(commercialOnly: true, perRecordRightsPolicy: .failClosedCommercial),
            sampling: CorpusSamplingSpec(split: "train", tokenizerID: "default", seed: 11, rowBudget: 1, tokenBudget: 100)
        ))
        let preview = try await host.inspectMix(baseMix, maxPreviewRows: 4)
        let seenURL = try #require(capturedURLs.withLock { $0.first })
        #expect(seenURL.contains("dataset=") && seenURL.contains("config=default") && seenURL.contains("split=train"))
        #expect(seenURL.contains("offset=0") && seenURL.contains("length=") && !seenURL.contains("revision="))
        let recordedDigest = try #require(preview.sealedMix.resolvedSources.first?.contentDigest)
        #expect(recordedDigest.sha256 == CanonicalManifestDigest.sha256Hex(of: initialRaw) && recordedDigest.byteLength == initialRaw.count)
        let hfSource = try #require(baseMix.resolvedSources.first)
        let payload = try await HFDatasetsServerBoundedAdapter(transport: transport).fetchPayload(source: hfSource, rowLimit: 1, limits: .default)
        #expect(payload.observedRevision == "unpinned-hf-rows:\(recordedDigest.sha256)")
        do { _ = try await host.verifyMixBeforeRun(baseMix); Issue.record("Expected unsealed verifyMixBeforeRun rejection") } catch { #expect(error.localizedDescription.contains("corpusDrift")) }
        let staleMix = try CorpusMixValidator.validate(CorpusMixRequest(
            sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0, contentDigest: CorpusContentDigest(sha256: String(repeating: "a", count: 64), byteLength: 1))],
            compliance: CorpusComplianceConfig(commercialOnly: true, perRecordRightsPolicy: .failClosedCommercial),
            sampling: CorpusSamplingSpec(split: "train", tokenizerID: "default", seed: 11, rowBudget: 1, tokenBudget: 100)
        ))
        do { _ = try await host.inspectMix(staleMix, maxPreviewRows: 4); Issue.record("Expected caller-supplied stale digest rejection") } catch { #expect(error.localizedDescription.contains("corpusDrift")) }
        currentBody.withLock { $0 = Self.hfPaginatedJSON(rowsJSON: #"[{"row_idx":0,"row":{"id":"hf-1","text":"hf open science text","license_spdx":"CC-BY-4.0","commercial_use":true},"truncated_cells":[]},{"row_idx":1,"row":{"id":"hf-extra","text":"extra row","license_spdx":"CC-BY-4.0","commercial_use":true},"truncated_cells":[]}]"#, total: 2) }
        do { _ = try await host.verifyMixBeforeRun(preview.sealedMix); Issue.record("Expected drift rejection when raw source bytes change despite same selected row") } catch { #expect(error.localizedDescription.contains("corpusDrift")) }
    }
}

extension GlobalCorpusIntegration1690Tests {
    @Test("H61b: HF /rows rejects caller-supplied pinnedRevision and missing PaginatedResponse envelope")
    func h61HFRowsPinnedRevisionAndInvalidPayload() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-1690-h61b-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let transport = MockCorpusByteTransport { request, _ in
            CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: Data(#"{"rows":[{"row":{"id":"hf-1","text":"missing metadata"}}]}"#.utf8))
        }
        let host = LiveCorpusExecutionHost(transport: transport, localRoot: root)
        for callerRevision in ["rev-wrong", "main", "deadbeef01234567"] {
            let pinnedMix = try CorpusMixValidator.validate(
                CorpusMixRequest(
                    sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0, revision: callerRevision)],
                    compliance: CorpusComplianceConfig(commercialOnly: true, perRecordRightsPolicy: .failClosedCommercial),
                    sampling: CorpusSamplingSpec(split: "train", tokenizerID: "default", seed: 11, rowBudget: 1, tokenBudget: 100)
                )
            )
            do {
                _ = try await host.inspectMix(pinnedMix, maxPreviewRows: 4)
                Issue.record("Expected pinned revision rejection for \(callerRevision)")
            } catch {
                #expect(error.localizedDescription.contains("hf_pinned_revision_unsupported"))
            }
        }
        let baseMix = try CorpusMixValidator.validate(
            CorpusMixRequest(
                sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)],
                compliance: CorpusComplianceConfig(commercialOnly: true, perRecordRightsPolicy: .failClosedCommercial),
                sampling: CorpusSamplingSpec(split: "train", tokenizerID: "default", seed: 11, rowBudget: 1, tokenBudget: 100)
            )
        )
        do {
            _ = try await host.inspectMix(baseMix, maxPreviewRows: 4)
            Issue.record("Expected invalid payload rejection when PaginatedResponse metadata is missing")
        } catch {
            #expect(error.localizedDescription.contains("hf_invalid_payload"))
        }
    }
}

extension GlobalCorpusIntegration1690Tests {
    @Test("REST DatasetsCatalogController rejects missing key, virtual/telemetry keys, cross-site, bad origin, and revoked account with zero side effects")
    func restRejectionMatrixZeroSideEffects() async throws {
        let masterKey = "master-\(UUID().uuidString)"
        let virtualKey = "vk-\(UUID().uuidString)"
        let telemetryKey = "tel-\(UUID().uuidString)"
        let countingHost = CountingCorpusHost(inner: UnavailableCorpusExecutionHost())
        let router = Self.makeRouter(masterKey: masterKey, virtualKey: virtualKey, telemetryKey: telemetryKey, host: countingHost)
        let body = try Self.inspectBody()

        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/api/v1/datasets/catalog", method: .get) { resp in
                #expect(resp.status == .unauthorized)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/datasets/catalog", method: .get, headers: [.authorization: "Bearer \(virtualKey)"]) { resp in
                #expect(resp.status == .forbidden)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/datasets/catalog", method: .get, headers: [.authorization: "Bearer \(telemetryKey)"]) { resp in
                #expect(resp.status == .forbidden)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
            let crossSite: HTTPFields = [.authorization: "Bearer \(masterKey)", HTTPField.Name("Sec-Fetch-Site")!: "cross-site"]
            try await client.execute(uri: "/api/v1/datasets/catalog", method: .get, headers: crossSite) { resp in
                #expect(resp.status == .forbidden)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
            let badOrigin: HTTPFields = [.authorization: "Bearer \(masterKey)", .origin: "https://evil.example"]
            try await client.execute(uri: "/api/v1/datasets/catalog", method: .get, headers: badOrigin) { resp in
                #expect(resp.status == .forbidden)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
            let spoofed: HTTPFields = [.authorization: "Bearer \(masterKey)", HTTPField.Name("x-basalt-account-id")!: "revoked-acct"]
            try await client.execute(uri: "/api/v1/datasets/catalog", method: .get, headers: spoofed) { resp in
                #expect(resp.status == .ok)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
            #expect(countingHost.calls.withLock { $0 } == 0)
        }
        let revokedRouter = Self.makeRouter(
            masterKey: masterKey,
            virtualKey: virtualKey,
            telemetryKey: telemetryKey,
            host: countingHost,
            accountActive: { _ in false }
        )
        try await Application(router: revokedRouter).test(.router) { client in
            try await client.execute(uri: "/api/v1/datasets/inspect", method: .post, headers: [.authorization: "Bearer \(masterKey)", .contentType: "application/json"], body: body) { resp in
                #expect(resp.status == .forbidden)
                #expect(resp.headers[.cacheControl] == "no-store")
                #expect(String(buffer: resp.body).contains("account_revoked"))
            }
            #expect(countingHost.calls.withLock { $0 } == 0)
        }
    }

    @Test("REST DatasetsCatalogController serves catalog, validate, 503 unavailable host, 409 corpusDrift, 415 non-JSON, and fails closed without master key")
    func restAllowedAndErrorResponses() async throws {
        let masterKey = "master-\(UUID().uuidString)"
        let unavailableRouter = Self.makeRouter(masterKey: masterKey, virtualKey: "vk-1", telemetryKey: "tel-1", host: UnavailableCorpusExecutionHost())
        let body = try Self.inspectBody()
        let masterJSON: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json"]

        try await Application(router: unavailableRouter).test(.router) { client in
            try await client.execute(uri: "/api/v1/datasets/catalog?lang=ko&commercial_only=true", method: .get, headers: [.authorization: "Bearer \(masterKey)"]) { resp in
                #expect(resp.status == .ok)
                #expect(resp.headers[.cacheControl] == "no-store")
                let decoded = try JSONDecoder().decode(DatasetsCatalogResponse.self, from: Data(buffer: resp.body))
                #expect(!decoded.entries.contains { $0.id == "ai-hub-korean" })
            }
            try await client.execute(uri: "/api/v1/datasets/inspect", method: .post, headers: masterJSON, body: body) { resp in
                #expect(resp.status == .serviceUnavailable)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/datasets/mix/validate", method: .post, headers: [.authorization: "Bearer \(masterKey)", .contentType: "text/plain"], body: body) { resp in
                #expect(resp.status == .unsupportedMediaType)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
        }

        let driftRouter = Self.makeRouter(masterKey: masterKey, virtualKey: "vk-1", telemetryKey: "tel-1", host: DriftCorpusHost())
        try await Application(router: driftRouter).test(.router) { client in
            try await client.execute(uri: "/api/v1/datasets/inspect", method: .post, headers: masterJSON, body: body) { resp in
                #expect(resp.status == .conflict)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
        }

        let unconfiguredRouter = Router(context: BasicRequestContext.self)
        DatasetsCatalogController(masterKey: nil, host: UnavailableCorpusExecutionHost()).add(to: unconfiguredRouter.group("/api/v1"))
        try await Application(router: unconfiguredRouter).test(.router) { client in
            try await client.execute(uri: "/api/v1/datasets/catalog", method: .get) { resp in
                #expect(resp.status == .unauthorized)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
        }
    }
}

extension GlobalCorpusIntegration1690Tests {
    @Test("H62: corpusSelector reset clears all DOM input controls, catalog options, and restores commercialOnly safe default")
    func h62CorpusSelectorResetClearsDOMControls() {
        let js = WebAdminAssets.dashboardJS
        #expect(js.contains("const resetControls = () => {"))
        #expect(js.contains("sourceEl.replaceChildren(); sourceEl.value = \"\";"))
        #expect(js.contains("if (weightEl) weightEl.value = \"1\";"))
        #expect(js.contains("if (splitEl) splitEl.value = \"train\";"))
        #expect(js.contains("if (localEl) localEl.value = \"\";"))
        #expect(js.contains("if (commercial) commercial.checked = true;"))
        #expect(js.contains("resetControls(); renderSources();"))
    }

    @Test("CLI YAML mix loader, provenance export, macOS selector model, and offline Web Admin fragment")
    @MainActor
    func cliMixAndUISelectorParity() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-1690-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let mixURL = dir.appendingPathComponent("mix.yaml")
        try Data(Self.sampleMixYAML.utf8).write(to: mixURL)
        let loaded = try DatasetsCommand.loadMixRequest(fromFile: mixURL.path, commercialOnlyOverride: true)
        #expect(loaded.compliance.commercialOnly == true)
        let validated = try CorpusMixValidator.validate(loaded)
        let provURL = dir.appendingPathComponent("provenance.json")
        try DatasetsCommand.writeProvenanceManifest(validated.provenance, to: provURL.path)
        let decodedProv = try JSONDecoder().decode(EUAIActProvenanceManifest.self, from: try Data(contentsOf: provURL))
        #expect(decodedProv.manifestSHA256 == validated.manifestSHA256)

        let model = CorpusSelectorModel()
        let unavailable = try #require(GlobalCorpusCatalog.entry(id: "ai-hub-korean"))
        model.toggleSource(unavailable)
        #expect(model.selectedEntries.isEmpty)
        #expect(model.errorMessage?.contains("interactive_portal_or_warc_adapter_not_bundled") == true)

        let clean = try #require(GlobalCorpusCatalog.entry(id: "common-corpus"))
        model.toggleSource(clean)
        model.validateLocally()
        #expect(model.validatedMix != nil)

        #expect(!CorpusWebAdminSelectorFragment.html.contains("https://"))
        #expect(!CorpusWebAdminSelectorFragment.js.contains("https://"))
        #expect(CorpusWebAdminSelectorFragment.js.contains("/api/v1/datasets/mix/validate"))
        #expect(CorpusWebAdminSelectorFragment.js.contains("/api/v1/datasets/inspect"))
        #expect(WebAdminAssets.dashboardHTML.contains("corpus-selector-panel"))
        #expect(WebAdminAssets.dashboardHTML.contains("corpus-source-id"))
        #expect(WebAdminAssets.dashboardHTML.contains("corpus-source-weight"))
        #expect(WebAdminAssets.dashboardHTML.contains("corpus-local-path"))
        #expect(WebAdminAssets.dashboardJS.contains("/api/v1/datasets/mix/validate"))
        #expect(WebAdminAssets.dashboardJS.contains("/api/v1/datasets/inspect"))
        #expect(WebAdminAssets.dashboardJS.contains("apiFetch("))
        #expect(WebAdminAssets.dashboardJS.contains("corpusRequestGen"))
        #expect(WebAdminAssets.dashboardJS.contains("corpusSelector?.reset(reason)"))
        #expect(WebAdminAssets.dashboardJS.contains("AbortController"))
        #expect(WebAdminAssets.dashboardJS.contains("splitmix64-quota-v1"))
        #expect(!WebAdminAssets.dashboardJS.contains("https://"))
        #expect(Set(CorpusWebAdminSelectorFragment.englishI18n.keys) == Set(CorpusWebAdminSelectorFragment.russianI18n.keys))
        #expect(Set(WebAdminI18n.studioEnglish.keys) == Set(WebAdminI18n.studioRussian.keys))
    }
}

extension GlobalCorpusIntegration1690Tests {
    @Test("H28: Web Admin validate and inspect payload shapes decode cleanly on DatasetsCatalogController")
    func h28WebAdminPayloadDecodesOnController() async throws {
        let masterKey = "master-\(UUID().uuidString)"
        let router = Self.makeRouter(masterKey: masterKey, virtualKey: "vk-1", telemetryKey: "tel-1", host: UnavailableCorpusExecutionHost())
        let mixJSON = #"""
        {"sources":[{"sourceID":"local-jsonl","weight":1,"split":"train","localPath":"train.jsonl"}],"compliance":{"commercialOnly":true,"perRecordRightsPolicy":"failClosedCommercial","optInAcknowledgements":[],"swhidExclusions":[],"redactPII":true},"sampling":{"split":"train","tokenizerID":"default","seed":42,"rowBudget":512,"tokenBudget":262144,"algorithm":{"samplerID":"splitmix64-quota-v1","orderingRule":"source-id-asc-then-row-id-asc-seeded-shuffle"}}}
        """#
        let inspectJSON = "{\"mix\":\(mixJSON),\"maxPreviewRows\":8}"
        let headers: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json"]
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/api/v1/datasets/mix/validate", method: .post, headers: headers, body: ByteBuffer(string: mixJSON)) { resp in
                #expect(resp.status == .ok)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/datasets/inspect", method: .post, headers: headers, body: ByteBuffer(string: inspectJSON)) { resp in
                #expect(resp.status == .serviceUnavailable)
                #expect(resp.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("M10: edits to weight and commercialOnly during suspended async inspection discard stale response and clear loading")
    @MainActor
    func m10EditDuringAsyncInspectionDiscardsStaleResponse() async throws {
        let gate = CorpusTestGate()
        let mix = try CorpusMixValidator.validate(
            CorpusMixRequest(sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)])
        )
        let row = SampledCorpusRow(id: "r1", sourceID: "common-corpus", text: "ok", tokenCount: 1, split: "train")
        let batch = SampledCorpusBatch(
            mixID: mix.mixID,
            manifestSHA256: mix.manifestSHA256,
            rows: [row],
            totalTokens: 1,
            rejectedCounts: [:],
            selectedRowsFingerprintSHA256: try CorpusRowBudgetSampler.fingerprint(for: [row])
        )
        let sealed = try mix.sealed(resolvedSources: mix.resolvedSources, selectedRowsFingerprintSHA256: batch.selectedRowsFingerprintSHA256)
        let payload = try JSONEncoder().encode(CorpusInspectResult(batch: batch, sealedMix: sealed, maxPreviewRows: 4))
        let router = Router(context: BasicRequestContext.self)
        router.post("/api/v1/datasets/inspect") { _, _ in
            await gate.enterAndWait()
            return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(bytes: payload)))
        }
        let ports = AsyncStream.makeStream(of: Int.self)
        let app = Application(
            router: router,
            configuration: .init(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in ports.continuation.yield(channel.localAddress?.port ?? 0) }
        )
        let serverTask = Task {
            defer { ports.continuation.finish() }
            try await app.runService(gracefulShutdownSignals: [])
        }
        defer { serverTask.cancel() }
        var iterator = ports.stream.makeAsyncIterator()
        let port = try #require(await iterator.next())
        let model = CorpusSelectorModel(client: CorpusSelectorRESTClient(endpoint: .loopback(port: port, token: "k")))
        model.toggleSource(try #require(GlobalCorpusCatalog.entry(id: "common-corpus")))
        let pending = Task { @MainActor in await model.inspectRemotely(maxPreviewRows: 4) }
        await gate.waitUntilEntered()
        #expect(model.isLoading == true)
        model.setWeight(for: "common-corpus", to: 0.5)
        model.commercialOnly = false
        #expect(model.isLoading == false)
        await gate.release()
        await pending.value
        #expect(model.inspection == nil)
        #expect(model.validatedMix == nil)
        #expect(model.isLoading == false)
        #expect(model.errorMessage == nil)
    }
}

private actor CorpusTestGate {
    private var entered = false
    private var released = false
    private var enteredWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, Never>?

    func enterAndWait() async {
        entered = true
        enteredWaiter?.resume()
        enteredWaiter = nil
        if !released {
            await withCheckedContinuation { releaseWaiter = $0 }
        }
    }

    func waitUntilEntered() async {
        if !entered {
            await withCheckedContinuation { enteredWaiter = $0 }
        }
    }

    func release() {
        released = true
        releaseWaiter?.resume()
        releaseWaiter = nil
    }
}

extension GlobalCorpusIntegration1690Tests {
    private static let sampleMixYAML = """
    sources:
      - sourceID: common-corpus
        weight: 0.6
      - sourceID: swallow-math-v2
        weight: 0.4
    compliance:
      commercialOnly: false
      perRecordRightsPolicy: allowPermissiveResearch
      optInAcknowledgements: []
      swhidExclusions: []
      redactPII: true
    sampling:
      split: train
      tokenizerID: default
      seed: 42
      rowBudget: 32
      tokenBudget: 4096
      algorithm:
        samplerID: splitmix64-quota-v1
        orderingRule: source-id-asc-then-row-id-asc-seeded-shuffle
    """

    private static func fiveAdapterMixRequest() -> CorpusMixRequest {
        CorpusMixRequest(
            sources: [
                CorpusMixSourceSelection(sourceID: "common-corpus", weight: 0.5),
                CorpusMixSourceSelection(sourceID: "local-jsonl", weight: 0.5, localPath: "local.jsonl"),
            ],
            compliance: CorpusComplianceConfig(
                commercialOnly: true,
                perRecordRightsPolicy: .failClosedCommercial
            ),
            sampling: CorpusSamplingSpec(split: "train", tokenizerID: "default", seed: 11, rowBudget: 2, tokenBudget: 500)
        )
    }

    private static func hfPaginatedJSON(rowsJSON: String, total: Int) -> Data {
        let body = """
        {"features":[{"feature_idx":0,"name":"id","type":{"dtype":"string","_type":"Value"}},{"feature_idx":1,"name":"text","type":{"dtype":"string","_type":"Value"}},{"feature_idx":2,"name":"license_spdx","type":{"dtype":"string","_type":"Value"}},{"feature_idx":3,"name":"commercial_use","type":{"dtype":"bool","_type":"Value"}}],"rows":\(rowsJSON),"num_rows_total":\(total),"num_rows_per_page":100,"partial":false}
        """
        return Data(body.utf8)
    }

    private static func makeMockTransport() -> MockCorpusByteTransport {
        MockCorpusByteTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("datasets-server.huggingface.co") {
                let data = hfPaginatedJSON(
                    rowsJSON: #"[{"row_idx":0,"row":{"id":"hf-1","text":"hf open science text","license_spdx":"CC-BY-4.0","commercial_use":true},"truncated_cells":[]}]"#,
                    total: 1
                )
                return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: data)
            }
            if url.contains("europepmc") {
                let body = #"{"articles":[{"pmcid":"PMC1","text":"pmc commercial article","commercial_use":true,"license_spdx":"CC-BY-4.0"},{"pmcid":"PMC2","text":"pmc noncommercial","commercial_use":false,"license_spdx":"CC-BY-NC-4.0"}]}"#
                return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: Data(body.utf8))
            }
            if url.contains("arxiv.org") {
                let body = #"{"records":[{"arxiv_id":"2601.0001","abstract":"arxiv cc-by paper","license_spdx":"CC-BY-4.0","commercial_use":true},{"arxiv_id":"2601.0002","abstract":"arxiv missing rights"}]}"#
                return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: Data(body.utf8))
            }
            let body = #"{"items":[{"swhid":"swh:1:cnt:1111","content":"func add() {}","license_spdx":"MIT","commercial_use":true},{"swhid":"swh:1:cnt:9999","content":"opted out","license_spdx":"MIT","commercial_use":true}]}"#
            return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: Data(body.utf8))
        }
    }

    private static func inspectBody() throws -> ByteBuffer {
        let data = try JSONEncoder().encode(
            DatasetsInspectRequest(
                mix: CorpusMixRequest(sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)]),
                maxPreviewRows: 4
            )
        )
        return ByteBuffer(bytes: data)
    }

    private static func makeRouter(
        masterKey: String,
        virtualKey: String,
        telemetryKey: String,
        host: any CorpusExecutionHost,
        accountActive: @escaping @Sendable (String) async -> Bool = { $0 != "revoked-acct" }
    ) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080))
        router.add(middleware: APIKeyAuthenticator(
            apiKey: masterKey,
            virtualKeys: [VirtualKey(key: virtualKey, id: "vk1")],
            telemetryKey: telemetryKey
        ))
        DatasetsCatalogController(
            masterKey: masterKey,
            host: host,
            accountActive: accountActive
        ).add(to: router.group("/api/v1"))
        return router
    }
}
