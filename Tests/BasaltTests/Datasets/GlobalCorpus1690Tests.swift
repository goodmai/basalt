@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import JavaScriptCore
import NIOCore
import Synchronization
import Testing

@Suite("Global Corpus Catalog, License Gate & Mix Identity (#1690)")
struct GlobalCorpusCore1690Tests {
    @Test("Catalog covers all 10 target languages and separates metadata license from per-record rights")
    func catalogIntegrityAndAvailability() {
        let entries = GlobalCorpusCatalog.entries
        for lang in CorpusLanguage.targetTen {
            let matches = entries.filter { $0.languages.contains(lang) }
            #expect(!matches.isEmpty)
        }
        let finepdfs = GlobalCorpusCatalog.entry(id: "finepdfs-edu")
        #expect(finepdfs?.catalogMetadataLicenseSPDX == "ODC-By-1.0")
        #expect(finepdfs?.perRecordRightsRequirement == .requiresPerRecordCommercialFlag)
        #expect(finepdfs?.available == true)

        let unavailableKinds: [CorpusAdapterKind] = [.aiHubPortal, .klueGatedPortal, .commonCrawlRawWARC, .c4RawWARC]
        for kind in unavailableKinds {
            let matching = entries.filter { $0.adapterKind == kind }
            #expect(!matching.isEmpty)
            for item in matching {
                #expect(item.available == false)
                #expect(item.unavailableReason == "interactive_portal_or_warc_adapter_not_bundled")
            }
        }
        let unverifiedSchemaKinds: [CorpusAdapterKind] = [.pmcOABounded, .arxivMetadataBounded, .swhidCodeBounded]
        for kind in unverifiedSchemaKinds {
            #expect(kind.isAvailable == false)
            #expect(kind.unavailableReason == "real_api_schema_parser_not_bundled")
        }
        let openCode = entries.first { $0.id == "opencode-instruct" }
        #expect(openCode?.available == false)
        #expect(openCode?.unavailableReason == "dataset_config_schema_not_bundled")
        let supportedKinds: [CorpusAdapterKind] = [.hfDatasetsServerBounded, .localContainedJSONL]
        for kind in supportedKinds {
            #expect(kind.isAvailable == true)
            #expect(kind.unavailableReason == nil)
        }
    }

    @Test("Commercial-only gate fails closed on non-commercial, portal, proprietary-teacher, and missing per-record rights")
    func commercialOnlyGateAndPerRecordRights() throws {
        let strictConfig = CorpusComplianceConfig(commercialOnly: true, perRecordRightsPolicy: .failClosedCommercial)
        for blockedID in ["institutional-books-hl", "corpus-carolina", "ai-hub-korean", "klue-gated", "evol-instruct-spanish", "commoncrawl-raw-warc"] {
            let entry = try #require(GlobalCorpusCatalog.entry(id: blockedID))
            let decision = CorpusLicenseGate.evaluateSource(entry, config: strictConfig)
            #expect(decision.allowed == false)
        }

        let pmc = try #require(GlobalCorpusCatalog.entry(id: "pmc-oa-jats"))
        let missingRights = CorpusRecord(id: "r1", sourceID: pmc.id, text: "Biomedical abstract text", rights: CorpusRecordRights())
        #expect(CorpusLicenseGate.evaluateRecord(missingRights, entry: pmc, config: strictConfig).allowed == false)

        let ncArticle = CorpusRecord(id: "r2", sourceID: pmc.id, text: "NC article", rights: CorpusRecordRights(licenseSPDX: "CC-BY-NC-4.0", commercialUse: false))
        #expect(CorpusLicenseGate.evaluateRecord(ncArticle, entry: pmc, config: strictConfig).allowed == false)

        let commercialArticle = CorpusRecord(id: "r3", sourceID: pmc.id, text: "Open commercial article", rights: CorpusRecordRights(licenseSPDX: "CC-BY-4.0", commercialUse: true))
        #expect(CorpusLicenseGate.evaluateRecord(commercialArticle, entry: pmc, config: strictConfig).allowed == true)
    }

    @Test("Gated SWHID source enforces opt-in acknowledgements, SWHID opt-out exclusions, and PII redaction")
    func swhidOptOutAndPIIRedaction() throws {
        let stack = try #require(GlobalCorpusCatalog.entry(id: "the-stack-v2"))
        let noAck = CorpusComplianceConfig(commercialOnly: true)
        #expect(CorpusLicenseGate.evaluateSource(stack, config: noAck).allowed == false)

        let optOutID = "swh:1:cnt:0000000000000000000000000000000000000001"
        let withAck = CorpusComplianceConfig(
            commercialOnly: false,
            perRecordRightsPolicy: .allowPermissiveResearch,
            optInAcknowledgements: ["gated:the-stack-v2", "swhid-agreement"],
            swhidExclusions: [optOutID]
        )
        #expect(CorpusLicenseGate.evaluateSource(stack, config: withAck).allowed == false)
        let missingSWHID = CorpusRecord(id: "c0", sourceID: stack.id, text: "let x = 1", rights: CorpusRecordRights(licenseSPDX: "MIT", commercialUse: true))
        let missingDecision = CorpusLicenseGate.evaluateRecord(missingSWHID, entry: stack, config: withAck)
        #expect(missingDecision.allowed == false)
        #expect(missingDecision.reasonCode == "missing_or_invalid_swhid")

        let optedOut = CorpusRecord(id: "c1", sourceID: stack.id, text: "let x = 1", rights: CorpusRecordRights(licenseSPDX: "MIT", commercialUse: true, swhid: optOutID))
        let optOutDecision = CorpusLicenseGate.evaluateRecord(optedOut, entry: stack, config: withAck)
        #expect(optOutDecision.allowed == false)
        #expect(optOutDecision.reasonCode == "swhid_opted_out")

        let pemBegin = ["-----BEGIN", "PRIVATE", "KEY-----"].joined(separator: " ")
        let pemEnd = ["-----END", "PRIVATE", "KEY-----"].joined(separator: " ")
        let raw = "Contact alice@example.org, key sk-1234567890abcdefghij1234, password=supersecret, Contact Name: Jane Doe, \(pemBegin)\nABC\n\(pemEnd)"
        let redacted = CorpusPIIRedactor.redact(raw)
        #expect(redacted.contains("<EMAIL>"))
        #expect(redacted.contains("<KEY>"))
        #expect(redacted.contains("<PASSWORD>"))
        #expect(redacted.contains("<NAME>"))
        #expect(!redacted.contains("alice@example.org"))
        #expect(!redacted.contains("supersecret"))
    }

    @Test("Mix validator rejects non-finite, negative, non-unit-sum weights and repeated source IDs")
    func mixValidationRejections() {
        let invalidCases: [[CorpusMixSourceSelection]] = [
            [CorpusMixSourceSelection(sourceID: "common-corpus", weight: .nan)],
            [CorpusMixSourceSelection(sourceID: "common-corpus", weight: .infinity)],
            [CorpusMixSourceSelection(sourceID: "common-corpus", weight: -.infinity)],
            [CorpusMixSourceSelection(sourceID: "common-corpus", weight: -0.5), CorpusMixSourceSelection(sourceID: "swallow-math-v2", weight: 1.5)],
            [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 0.6), CorpusMixSourceSelection(sourceID: "swallow-math-v2", weight: 0.6)],
            [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 0.5), CorpusMixSourceSelection(sourceID: "PleIAs/common_corpus", weight: 0.5)],
        ]
        for sources in invalidCases {
            let req = CorpusMixRequest(sources: sources)
            #expect(throws: BasaltError.self) {
                _ = try CorpusMixValidator.validate(req)
            }
        }
        let badAlgo = CorpusMixRequest(
            sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)],
            sampling: CorpusSamplingSpec(algorithm: CorpusSamplerAlgorithm(samplerID: "bogus", orderingRule: "random"))
        )
        #expect(throws: BasaltError.self) {
            _ = try CorpusMixValidator.validate(badAlgo)
        }
        #expect(CorpusRowBudgetSampler.defaultTokenCount("你好世界") == 4)
        #expect(CorpusRowBudgetSampler.truncateToExactTokens("你好世界", maxTokens: 2) == "你好")
        #expect(CorpusRowBudgetSampler.defaultTokenCount("你好世界 abc") == 5)
        #expect(CorpusRowBudgetSampler.truncateToExactTokens("你好世界 abc", maxTokens: 1) == "你")
        let badTokenizer = CorpusMixRequest(
            sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)],
            sampling: CorpusSamplingSpec(tokenizerID: "tok-v1")
        )
        #expect(throws: BasaltError.self) {
            _ = try CorpusMixValidator.validate(badTokenizer)
        }
    }
}

extension GlobalCorpusCore1690Tests {
    @Test("H22: CJK+ASCII budget 1 and mismatched custom counters never exceed tokenBudget")
    func h22UnifiedCounterAndBudgetBound() throws {
        let mix = try CorpusMixValidator.validate(
            CorpusMixRequest(
                sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)],
                compliance: CorpusComplianceConfig(commercialOnly: true, perRecordRightsPolicy: .failClosedCommercial),
                sampling: CorpusSamplingSpec(split: "train", tokenizerID: "default", seed: 1, rowBudget: 4, tokenBudget: 1)
            )
        )
        let cjkRecords: [String: [CorpusRecord]] = [
            "common-corpus": [
                CorpusRecord(id: "cjk-1", sourceID: "common-corpus", text: "你好世界 abc", rights: CorpusRecordRights(licenseSPDX: "CC-BY-4.0", commercialUse: true)),
            ],
        ]
        let cjkBatch = try CorpusRowBudgetSampler.sample(mix: mix, recordsBySource: cjkRecords)
        #expect(cjkBatch.totalTokens == 1)
        #expect(cjkBatch.rows.first?.text == "你")
        #expect(cjkBatch.rows.first?.tokenCount == 1)

        let mix2 = try CorpusMixValidator.validate(
            CorpusMixRequest(
                sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)],
                compliance: CorpusComplianceConfig(commercialOnly: true, perRecordRightsPolicy: .failClosedCommercial),
                sampling: CorpusSamplingSpec(split: "train", tokenizerID: "approx-whitespace-unicode-v1", seed: 1, rowBudget: 4, tokenBudget: 2)
            )
        )
        let asciiRecords: [String: [CorpusRecord]] = [
            "common-corpus": [
                CorpusRecord(id: "ascii-1", sourceID: "common-corpus", text: "abcdef", rights: CorpusRecordRights(licenseSPDX: "CC-BY-4.0", commercialUse: true)),
            ],
        ]
        let charBatch = try CorpusRowBudgetSampler.sample(
            mix: mix2,
            recordsBySource: asciiRecords,
            tokenCounter: { $0.unicodeScalars.count }
        )
        #expect(charBatch.totalTokens == 2)
        #expect(charBatch.rows.first?.text == "ab")

        let overBatch = try CorpusRowBudgetSampler.sample(
            mix: mix2,
            recordsBySource: asciiRecords,
            tokenCounter: { $0.isEmpty ? 0 : 4 }
        )
        #expect(overBatch.totalTokens == 0)
        #expect(overBatch.rows.isEmpty)
    }

    @Test("Exact token boundary truncation, weight swap 90/10 vs 10/90 distinct identity, and deterministic replay")
    func exactTokenBoundaryAndWeightSwapIdentity() throws {
        let req9010 = CorpusMixRequest(
            sources: [
                CorpusMixSourceSelection(sourceID: "common-corpus", weight: 0.9),
                CorpusMixSourceSelection(sourceID: "swallow-math-v2", weight: 0.1),
            ],
            sampling: CorpusSamplingSpec(split: "train", tokenizerID: "default", seed: 77, rowBudget: 10, tokenBudget: 17)
        )
        let req1090 = CorpusMixRequest(
            sources: [
                CorpusMixSourceSelection(sourceID: "common-corpus", weight: 0.1),
                CorpusMixSourceSelection(sourceID: "swallow-math-v2", weight: 0.9),
            ],
            sampling: CorpusSamplingSpec(split: "train", tokenizerID: "default", seed: 77, rowBudget: 10, tokenBudget: 17)
        )
        let mix9010 = try CorpusMixValidator.validate(req9010)
        let mix1090 = try CorpusMixValidator.validate(req1090)
        #expect(mix9010.manifestSHA256 != mix1090.manifestSHA256)

        let records: [String: [CorpusRecord]] = [
            "common-corpus": (0 ..< 10).map { idx in
                CorpusRecord(id: "cc-\(idx)", sourceID: "common-corpus", text: "alpha beta gamma delta epsilon zeta\(idx)")
            },
            "swallow-math-v2": (0 ..< 10).map { idx in
                CorpusRecord(id: "sm-\(idx)", sourceID: "swallow-math-v2", text: "theorem proof lemma corollary omega\(idx)")
            },
        ]
        let batchA1 = try CorpusRowBudgetSampler.sample(mix: mix9010, recordsBySource: records)
        let batchA2 = try CorpusRowBudgetSampler.sample(mix: mix9010, recordsBySource: records)
        let batchB = try CorpusRowBudgetSampler.sample(mix: mix1090, recordsBySource: records)

        #expect(batchA1.totalTokens == 17)
        #expect(batchB.totalTokens == 17)
        #expect(batchA1.rows == batchA2.rows)
        #expect(batchA1.selectedRowsFingerprintSHA256 == batchA2.selectedRowsFingerprintSHA256)
        #expect(batchA1.selectedRowsFingerprintSHA256 != batchB.selectedRowsFingerprintSHA256)

        let provenanceData = try mix9010.provenance.canonicalJSONData()
        let decodedProvenance = try JSONDecoder().decode(EUAIActProvenanceManifest.self, from: provenanceData)
        #expect(decodedProvenance == mix9010.provenance)
    }

    @Test("Tampered ValidatedCorpusMix fails integrity check")
    func tamperedMixFailsIntegrity() throws {
        let valid = try CorpusMixValidator.validate(
            CorpusMixRequest(sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)])
        )
        try valid.verifyIntegrity()
        let tampered = ValidatedCorpusMix(
            identity: CorpusMixIdentity(mixID: valid.mixID, manifestSHA256: String(repeating: "0", count: 64)),
            policy: CorpusMixPolicySnapshot(
                commercialOnly: valid.commercialOnly,
                perRecordRightsPolicy: valid.perRecordRightsPolicy,
                optInAcknowledgements: valid.optInAcknowledgements,
                swhidExclusions: valid.swhidExclusions,
                redactPII: valid.redactPII
            ),
            resolvedSources: valid.resolvedSources,
            sampling: valid.sampling,
            warnings: valid.warnings,
            provenance: valid.provenance
        )
        #expect(throws: BasaltError.self) {
            try tampered.verifyIntegrity()
        }
    }
}

@Suite("Streaming SSRF, Size/Archive Caps & Local Containment (#1690)")
struct GlobalCorpusTransport1690Tests {
    @Test("SSRF guard and redirect delegate reject file://, HTTP, loopback, RFC1918, cloud metadata, and IPv6 ULA/link-local")
    func ssrfGuardAndRedirectRejection() throws {
        let blocked = [
            "file:///etc/passwd",
            "http://datasets-server.huggingface.co/rows",
            "https://127.0.0.1/secret",
            "https://localhost/secret",
            "https://10.0.0.1/internal",
            "https://172.16.5.4/internal",
            "https://192.168.1.1/router",
            "https://169.254.169.254/latest/meta-data/",
            "https://[::1]/secret",
            "https://[fe80::1]/linklocal",
            "https://[fc00::1]/ula",
            "https://[::ffff:127.0.0.1]/mapped",
        ]
        let origin = try #require(URL(string: "https://datasets-server.huggingface.co/rows"))
        for raw in blocked {
            let url = try #require(URL(string: raw))
            #expect(throws: BasaltError.self) {
                try CorpusSSRFGuard.validateRedirect(from: origin, to: url)
            }
        }
        try CorpusSSRFGuard.validate(origin, allowedHosts: ["datasets-server.huggingface.co"])
        #expect(throws: BasaltError.self) {
            try CorpusSSRFGuard.validate(origin, allowedHosts: ["www.ebi.ac.uk"])
        }
    }

    @Test("Bounded stream transfer aborts oversized stream with HTTP 413")
    func oversizedStreamAbortsWith413() async {
        let stream = AsyncStream<Data> { continuation in
            continuation.yield(Data(repeating: 0x41, count: 64))
            continuation.yield(Data(repeating: 0x42, count: 64))
            continuation.finish()
        }
        do {
            _ = try await BoundedCorpusStreamTransport.readBoundedChunks(stream, maxTransferBytes: 100)
            Issue.record("Expected 413 error for oversized stream")
        } catch {
            #expect(error.httpStatus == 413)
        }
    }

    @Test("Archive expander enforces nesting depth <= 2, expanded size, entry count, expansion ratio, and blocks symlinks/traversal")
    func archiveExpansionCaps() throws {
        let leafTar = Self.makeTAR([(name: "doc.txt", data: Data("hello world".utf8), typeflag: UInt8(ascii: "0"))])
        let depth2Tar = Self.makeTAR([(name: "inner.tar", data: leafTar, typeflag: UInt8(ascii: "0"))])
        let depth3Tar = Self.makeTAR([(name: "mid.tar", data: depth2Tar, typeflag: UInt8(ascii: "0"))])

        let expanded = try BoundedArchiveExpander.expandTAR(depth2Tar, limits: CorpusTransferLimits(maxTransferBytes: 65_536, maxExpandedBytes: 65_536, maxArchiveEntries: 16, maxNestingDepth: 2, maxExpansionRatio: 32.0))
        #expect(expanded.count == 1)
        #expect(expanded[0].depth == 2)

        do {
            _ = try BoundedArchiveExpander.expandTAR(depth3Tar, limits: CorpusTransferLimits(maxTransferBytes: 65_536, maxExpandedBytes: 65_536, maxArchiveEntries: 16, maxNestingDepth: 2, maxExpansionRatio: 32.0))
            Issue.record("Expected depth-3 archive abort")
        } catch {
            #expect(error.httpStatus == 413)
        }

        let ratioBomb = Self.makeTAR([(name: "big.txt", data: Data(repeating: 0x41, count: 4096), typeflag: UInt8(ascii: "0"))])
        do {
            _ = try BoundedArchiveExpander.expandTAR(ratioBomb, limits: CorpusTransferLimits(maxTransferBytes: 65_536, maxExpandedBytes: 65_536, maxArchiveEntries: 16, maxNestingDepth: 2, maxExpansionRatio: 2.0), compressedSourceBytes: 100)
            Issue.record("Expected expansion ratio abort")
        } catch {
            #expect(error.httpStatus == 413)
        }

        let traversalTar = Self.makeTAR([(name: "../escape.txt", data: Data("x".utf8), typeflag: UInt8(ascii: "0"))])
        #expect(throws: BasaltError.self) {
            _ = try BoundedArchiveExpander.expandTAR(traversalTar)
        }
        let symlinkTar = Self.makeTAR([(name: "link.txt", data: Data(), typeflag: UInt8(ascii: "2"))])
        #expect(throws: BasaltError.self) {
            _ = try BoundedArchiveExpander.expandTAR(symlinkTar)
        }
    }

    @Test("LocalContainedJSONLAdapter enforces O_NOFOLLOW root containment and rejects traversal, symlink, FIFO, hardlink, and oversize")
    func localContainedAdapterSecurity() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-1690-\(UUID().uuidString)")
        let outside = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-1690-out-\(UUID().uuidString).jsonl")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let goodPath = root.appendingPathComponent("clean.jsonl")
        try Data(#"{"id":"1","text":"scientific corpus row","license_spdx":"CC-BY-4.0","commercial_use":true}"#.utf8).write(to: goodPath)
        try Data(#"{"id":"out","text":"outside secret"}"#.utf8).write(to: outside)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("escape.jsonl"), withDestinationURL: outside)
        let fifoPath = root.appendingPathComponent("pipe.jsonl")
        #expect(Darwin.mkfifo(fifoPath.path, 0o600) == 0)
        let hardlinkSource = root.appendingPathComponent("orig.jsonl")
        let hardlinkAlias = root.appendingPathComponent("alias.jsonl")
        try Data(#"{"id":"h1","text":"hardlinked"}"#.utf8).write(to: hardlinkSource)
        #expect(Darwin.link(hardlinkSource.path, hardlinkAlias.path) == 0)

        let okData = try LocalContainedJSONLAdapter.readContainedFile(relativePath: "clean.jsonl", under: root, maxBytes: 4096)
        #expect(!okData.isEmpty)
        #expect(throws: BasaltError.self) {
            _ = try LocalContainedJSONLAdapter.readContainedFile(relativePath: "../\(outside.lastPathComponent)", under: root, maxBytes: 4096)
        }
        #expect(throws: BasaltError.self) {
            _ = try LocalContainedJSONLAdapter.readContainedFile(relativePath: "escape.jsonl", under: root, maxBytes: 4096)
        }
        #expect(throws: BasaltError.self) {
            _ = try LocalContainedJSONLAdapter.readContainedFile(relativePath: "pipe.jsonl", under: root, maxBytes: 4096)
        }
        #expect(throws: BasaltError.self) {
            _ = try LocalContainedJSONLAdapter.readContainedFile(relativePath: "alias.jsonl", under: root, maxBytes: 4096)
        }
        do {
            _ = try LocalContainedJSONLAdapter.readContainedFile(relativePath: "clean.jsonl", under: root, maxBytes: 8)
            Issue.record("Expected 413 for oversized local JSONL")
        } catch {
            #expect(error.httpStatus == 413)
        }
    }

    @Test("SSRF redirect delegate blocks redirect to cloud metadata IP and records rejection")
    func ssrfRedirectDelegateBlocksMetadata() throws {
        let delegate = CorpusSSRFRedirectDelegate(allowedHosts: ["datasets-server.huggingface.co"])
        let originURL = try #require(URL(string: "https://datasets-server.huggingface.co/rows"))
        let metadataURL = try #require(URL(string: "https://169.254.169.254/latest/meta-data/"))
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let task = session.dataTask(with: URLRequest(url: originURL))
        let response = try #require(HTTPURLResponse(url: originURL, statusCode: 302, httpVersion: nil, headerFields: ["Location": metadataURL.absoluteString]))
        var forwarded: URLRequest? = URLRequest(url: metadataURL)
        delegate.urlSession(session, task: task, willPerformHTTPRedirection: response, newRequest: URLRequest(url: metadataURL)) { next in
            forwarded = next
        }
        #expect(forwarded == nil)
        let rejection = delegate.takeRejection()
        #expect(rejection != nil)
        #expect(rejection?.localizedDescription.contains("ssrf_redirect_blocked") == true)
    }

    private static func makeTAR(_ items: [(name: String, data: Data, typeflag: UInt8)]) -> Data {
        var out = Data()
        for item in items {
            var header = [UInt8](repeating: 0, count: 512)
            let nameBytes = Array(item.name.utf8.prefix(100))
            header.replaceSubrange(0 ..< nameBytes.count, with: nameBytes)
            let sizeOctal = String(format: "%011o", item.data.count)
            let sizeBytes = Array(sizeOctal.utf8)
            header.replaceSubrange(124 ..< (124 + sizeBytes.count), with: sizeBytes)
            header[156] = item.typeflag
            out.append(contentsOf: header)
            out.append(item.data)
            let rem = item.data.count % 512
            if rem != 0 {
                out.append(Data(repeating: 0, count: 512 - rem))
            }
        }
        out.append(Data(repeating: 0, count: 1024))
        return out
    }
}

@Suite("Corpus Selector Regressions H98, H99, C19, M37 (#1690)")
struct CorpusSelectorRegressions1690Tests {
    private enum StubStatus: Sendable { case ok, status(HTTPResponse.Status) }
    private final class StubModeBox: Sendable {
        let value = Mutex<StubStatus>(.ok)
        func set(_ next: StubStatus) { value.withLock { $0 = next } }
        func get() -> StubStatus { value.withLock { $0 } }
    }

    @Test("H98: validate clears stale inspection and failed re-read clears both validatedMix and inspection")
    @MainActor
    func h98ValidateAndFailureClearStaleState() async throws {
        let mode = StubModeBox()
        let (port, server) = try await Self.startStubServer(mode: mode)
        defer { server.cancel() }
        let model = CorpusSelectorModel(client: CorpusSelectorRESTClient(endpoint: .loopback(port: port, token: "k")))
        model.toggleSource(try #require(GlobalCorpusCatalog.entry(id: "common-corpus")))
        await model.inspectRemotely(maxPreviewRows: 4)
        #expect(model.inspection != nil && model.validatedMix != nil)
        await model.validateRemotely()
        #expect(model.validatedMix != nil && model.inspection == nil)
        await model.inspectRemotely(maxPreviewRows: 4)
        model.validateLocally()
        #expect(model.validatedMix != nil && model.inspection == nil)
        await model.inspectRemotely(maxPreviewRows: 4)
        mode.set(.status(.serviceUnavailable))
        await model.inspectRemotely(maxPreviewRows: 4)
        #expect(model.inspection == nil && model.validatedMix == nil && model.errorMessage == "hostUnavailable")
        mode.set(.ok)
        await model.inspectRemotely(maxPreviewRows: 4)
        mode.set(.status(.badRequest))
        await model.validateRemotely()
        #expect(model.inspection == nil && model.validatedMix == nil && model.errorMessage == "invalidInput(\"http_400\")")
    }

    @Test("H99: HTTP 401 and 403 revoke clear validatedMix, inspection, selectedEntries, optInAcknowledgements, and swhidExclusionsText")
    @MainActor
    func h99RevokeClearsSessionState() async throws {
        for (status, expected) in [(HTTPResponse.Status.unauthorized, "unauthorized"), (.forbidden, "forbidden")] {
            let mode = StubModeBox()
            let (port, server) = try await Self.startStubServer(mode: mode)
            defer { server.cancel() }
            let model = CorpusSelectorModel(client: CorpusSelectorRESTClient(endpoint: .loopback(port: port, token: "k")))
            model.toggleSource(try #require(GlobalCorpusCatalog.entry(id: "local-jsonl")))
            model.setLocalPath(for: "local-jsonl", to: "private/train.jsonl")
            model.toggleOptIn("swhid-agreement")
            model.swhidExclusionsText = "swh:1:cnt:0000000000000000000000000000000000000001"
            await model.inspectRemotely(maxPreviewRows: 4)
            #expect(model.validatedMix != nil && model.inspection != nil && !model.selectedEntries.isEmpty)
            mode.set(.status(status))
            await model.inspectRemotely(maxPreviewRows: 4)
            #expect(model.validatedMix == nil && model.inspection == nil && model.selectedEntries.isEmpty)
            #expect(model.optInAcknowledgements.isEmpty && model.swhidExclusionsText.isEmpty && model.errorMessage == expected)
        }
    }

    @Test("C19: setWeight rejects out-of-range and non-finite weights and view percentage formatter never traps")
    @MainActor
    func c19WeightBoundsAndTrapFreeFormatting() throws {
        let model = CorpusSelectorModel()
        model.toggleSource(try #require(GlobalCorpusCatalog.entry(id: "common-corpus")))
        model.setWeight(for: "common-corpus", to: 0.4)
        for bad in [-0.1, 1.01, .greatestFiniteMagnitude, -Double.greatestFiniteMagnitude, .nan, .infinity, -.infinity] {
            model.setWeight(for: "common-corpus", to: bad)
            #expect(model.selectedEntries[0].weight == 0.4)
        }
        model.selectedEntries[0].weight = .greatestFiniteMagnitude
        model.normalizeWeights()
        #expect(model.selectedEntries[0].weight == .greatestFiniteMagnitude)
        let cases: [(Double, String)] = [
            (.nan, "0%"), (.infinity, "0%"), (-.infinity, "0%"),
            (-0.5, "0%"), (-Double.greatestFiniteMagnitude, "0%"),
            (1.5, "100%"), (.greatestFiniteMagnitude, "100%"), (0.425, "43%"),
        ]
        for (weight, expected) in cases { #expect(CorpusSelectorView.formattedWeightPercent(weight) == expected) }
    }

    @Test("M37: empty select after account switch blocks Add, Validate, and Inspect without defaulting to common-corpus")
    func m37EmptySelectAfterAccountSwitchRejected() throws {
        let context = try #require(JSContext())
        var jsError: String?
        context.exceptionHandler = { _, exc in jsError = exc?.toString() }
        context.evaluateScript(Self.m37Harness)
        context.evaluateScript(WebAdminAssets.dashboardJS)
        context.evaluateScript(#"""
        const pre = element(); pre.value = "local-jsonl"; el("corpus-source-id").replaceChildren(pre); el("corpus-source-id").value = "local-jsonl";
        document.events.DOMContentLoaded(); el("api-key-input").value = "tok-2"; el("api-key-save").events.click();
        const afterSwitch = el("corpus-source-id").value;
        el("corpus-add-btn").events.click();
        const addStatus = el("corpus-status").textContent, addCount = el("corpus-sources-list").children.length, addCalls = calls.length;
        el("corpus-validate-btn").events.click();
        const valStatus = el("corpus-status").textContent, valCalls = calls.length;
        el("corpus-inspect-btn").events.click();
        const insStatus = el("corpus-status").textContent, insCalls = calls.length;
        el("corpus-load-btn").events.click();
        """#)
        context.evaluateScript(#"""
        const loadedSource = el("corpus-source-id").value;
        el("corpus-validate-btn").events.click();
        const sentSource = calls[1] ? JSON.parse(calls[1].opts.body).sources[0].sourceID : "";
        el("corpus-source-id").value = "ai-hub-korean"; el("corpus-add-btn").events.click();
        const disabledStatus = el("corpus-status").textContent, disabledCount = el("corpus-sources-list").children.length;
        """#)
        #expect(jsError == nil)
        #expect(context.evaluateScript("afterSwitch")?.toString() == "")
        #expect(context.evaluateScript("addStatus")?.toString() == "source_required" && context.evaluateScript("addCount")?.toInt32() == 0 && context.evaluateScript("addCalls")?.toInt32() == 0)
        #expect(context.evaluateScript("valStatus")?.toString() == "source_required" && context.evaluateScript("valCalls")?.toInt32() == 0)
        #expect(context.evaluateScript("insStatus")?.toString() == "source_required" && context.evaluateScript("insCalls")?.toInt32() == 0)
        #expect(context.evaluateScript("loadedSource")?.toString() == "local-jsonl" && context.evaluateScript("sentSource")?.toString() == "local-jsonl")
        #expect(context.evaluateScript("disabledStatus")?.toString() == "source_required" && context.evaluateScript("disabledCount")?.toInt32() == 0)
    }

    private static func startStubServer(mode: StubModeBox) async throws -> (Int, Task<Void, any Error>) {
        let mix = try CorpusMixValidator.validate(CorpusMixRequest(sources: [CorpusMixSourceSelection(sourceID: "common-corpus", weight: 1.0)]))
        let row = SampledCorpusRow(id: "r1", sourceID: "common-corpus", text: "ok", tokenCount: 1, split: "train")
        let batch = SampledCorpusBatch(
            mixID: mix.mixID, manifestSHA256: mix.manifestSHA256, rows: [row], totalTokens: 1,
            rejectedCounts: [:], selectedRowsFingerprintSHA256: try CorpusRowBudgetSampler.fingerprint(for: [row])
        )
        let sealed = try mix.sealed(resolvedSources: mix.resolvedSources, selectedRowsFingerprintSHA256: batch.selectedRowsFingerprintSHA256)
        let inspectData = try JSONEncoder().encode(CorpusInspectResult(batch: batch, sealedMix: sealed, maxPreviewRows: 4))
        let validateData = try JSONEncoder().encode(mix)
        let respond: @Sendable (Data) -> Response = { data in
            switch mode.get() {
            case .ok: Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(bytes: data)))
            case .status(let code): Response(status: code, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(string: "{}")))
            }
        }
        let router = Router(context: BasicRequestContext.self)
        router.post("/api/v1/datasets/inspect") { _, _ in respond(inspectData) }
        router.post("/api/v1/datasets/mix/validate") { _, _ in respond(validateData) }
        let ports = AsyncStream.makeStream(of: Int.self)
        let app = Application(router: router, configuration: .init(address: .hostname("127.0.0.1", port: 0)), onServerRunning: { ports.continuation.yield($0.localAddress?.port ?? 0) })
        let task = Task { defer { ports.continuation.finish() }; try await app.runService(gracefulShutdownSignals: []) }
        var iterator = ports.stream.makeAsyncIterator()
        return (try #require(await iterator.next()), task)
    }

    private static let m37Harness = #"""
    const nodes = {}, calls = [];
    function element() {
      const classes = new Set();
      return {
        children: [], events: {}, dataset: {}, value: "", textContent: "", checked: false, disabled: false,
        get options() { return this.children; },
        classList: { add: k => classes.add(k), remove: k => classes.delete(k), toggle() {}, contains: k => classes.has(k) },
        setAttribute() {}, removeAttribute() {}, reset() {}, focus() {}, append(...items) { this.children.push(...items); },
        addEventListener(n, fn) { const p = this.events[n]; this.events[n] = p ? e => { p(e); fn(e); } : fn; },
        appendChild(c) { this.children.push(c); }, remove() {}, replaceChildren(...items) { this.children = items.filter(Boolean); },
        querySelector() { return element(); }, querySelectorAll() { return []; }
      };
    }
    const el = id => nodes[id] ??= element();
    const document = { ...element(), documentElement: { ...element(), dataset: {} }, getElementById: el, createElement: element, querySelectorAll() { return []; }, visibilityState: "hidden" };
    const window = { ...element(), location: { origin: "http://127.0.0.1" }, setInterval() {}, clearTimeout() {} };
    class MutationObserver { observe() {} }
    const storage = new Map();
    const sessionStorage = { getItem: k => storage.get(k) || null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k) };
    const localStorage = { getItem() { return null; }, setItem() {} };
    globalThis.AbortController = class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } };
    const fetch = (url, opts) => {
      if (url.startsWith("/api/v1/datasets/")) calls.push({ url, opts });
      const body = url.includes("/catalog") ? { entries: [{ id: "ai-hub-korean", available: false }, { id: "local-jsonl", available: true }] } : {};
      return Promise.resolve({ ok: true, status: 200, json: async () => body });
    };
    """#
}
