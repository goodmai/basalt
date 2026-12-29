@testable import BasaltCore
@testable import BasaltInference
import Foundation
import Synchronization
import Testing

private final class MockSimReadyTransport: CorpusByteStreamTransport {
    private let recordedURLs = Mutex<[String]>([])
    private let handler: @Sendable (URLRequest, CorpusTransferLimits, Set<String>?) throws(BasaltError) -> CorpusStreamResponse

    init(
        handler: @escaping @Sendable (URLRequest, CorpusTransferLimits, Set<String>?) throws(BasaltError) -> CorpusStreamResponse
    ) {
        self.handler = handler
    }

    func stream(
        _ request: URLRequest,
        limits: CorpusTransferLimits,
        allowedHosts: Set<String>?
    ) async throws(BasaltError) -> CorpusStreamResponse {
        guard let url = request.url else {
            throw .invalidRequestStructure(details: "missing_url")
        }
        recordedURLs.withLock { $0.append(url.absoluteString) }
        try CorpusSSRFGuard.validate(url, allowedHosts: allowedHosts)
        return try handler(request, limits, allowedHosts)
    }

    func capturedURLs() -> [String] {
        recordedURLs.withLock { $0 }
    }
}

private struct DishwasherFixture: Sendable {
    let assetPath = "appliances/dishwasher_01"
    let baseUSDA = """
    #usda 1.0
    (
        defaultPrim = "dishwasher_01"
        metersPerUnit = 1.0
        upAxis = "Z"
    )

    def Xform "dishwasher_01" (
        kind = "component"
    )
    {
        custom string semantic:label = "dishwasher"
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Xform "body"
        {
            double3 xformOp:translate = (0, 0, 0.425)
        }

        def Xform "door"
        {
            double3 xformOp:translate = (0, -0.3, 0.05)
        }
    }
    """
    let physicsUSDA = """
    #usda 1.0
    (
        defaultPrim = "dishwasher_01"
        metersPerUnit = 1.0
        upAxis = "Z"
    )

    over "dishwasher_01" (
        prepend apiSchemas = ["PhysicsArticulationRootAPI"]
    )
    {
        over "body" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
        )
        {
            float physics:mass = 42.5
        }

        over "door" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
        )
        {
            float physics:mass = 6.2
        }

        def PhysicsRevoluteJoint "door_hinge"
        {
            uniform token physics:axis = "X"
            float physics:lowerLimit = 0.0
            float physics:upperLimit = 90.0
            rel physics:body0 = </dishwasher_01/body>
            rel physics:body1 = </dishwasher_01/door>
        }
    }
    """
    let newtonUSDA = """
    #usda 1.0
    (
        defaultPrim = "dishwasher_01"
    )

    over "dishwasher_01" (
        prepend apiSchemas = ["NewtonArticulationRootAPI"]
    )
    {
        float newton:maxAngularVelocity = 12.0
        bool newton:selfCollisionEnabled = false
    }
    """
    let metadataJSON = Data("""
    {"name":"dishwasher_01","category":"appliance","description":"Under-counter dishwasher","tags":["kitchen","dishwasher"],"license":"CC-BY-4.0"}
    """.utf8)
    let thumbnailPNG = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52])
    let geometryStub = Data("PXR-USDC-BINARY-MESH-PAYLOAD".utf8)
    let packagingJSON = Data("""
    {
      "files": [
        {"path": "packaging.json", "size": 512},
        {"path": ".metadata/metadata.json", "size": 140},
        {"path": "payloads/base.usda", "size": 360},
        {"path": "Physics/physics.usda", "size": 580},
        {"path": "Newton/enabled.usda", "size": 190},
        {"path": ".thumbs/256x256/dishwasher_01.png", "size": 16},
        {"path": "payloads/geometries.usd", "size": 18432000},
        {"path": "textures/albedo_4k.png", "size": 6291456},
        {"path": "textures/roughness_4k.png", "size": 4194304}
      ]
    }
    """.utf8)

    func routeTable() -> [String: Data] {
        let prefix = "https://huggingface.co/datasets/nvidia/simready-assets/resolve/main/\(assetPath)/"
        return [
            "\(prefix)packaging.json": packagingJSON,
            "\(prefix).metadata/metadata.json": metadataJSON,
            "\(prefix)payloads/base.usda": Data(baseUSDA.utf8),
            "\(prefix)Physics/physics.usda": Data(physicsUSDA.utf8),
            "\(prefix)Newton/enabled.usda": Data(newtonUSDA.utf8),
            "\(prefix).thumbs/256x256/dishwasher_01.png": thumbnailPNG,
            "\(prefix)payloads/geometries.usd": geometryStub,
            "\(prefix)textures/albedo_4k.png": Data(repeating: 0xAA, count: 64),
        ]
    }
}

@Suite("Bounded SimReady OpenUSD Transport Adapter & Byte Accounting (#1810)")
struct W42SimReadyTransportTests {
    @Test("Dishwasher fixture measures exact fetched layer bytes, records declared skipped binary sizes, and never requests geometries.usd or textures")
    func fetchDishwasherFixtureMeasuresExactBytesAndSkipsBinaryGeometry() async throws {
        let fixture = DishwasherFixture()
        let routes = fixture.routeTable()
        let transport = MockSimReadyTransport { request, _, _ in
            let urlString = request.url?.absoluteString ?? ""
            if let body = routes[urlString] {
                return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: body)
            }
            return CorpusStreamResponse(statusCode: 404, finalURL: request.url, data: Data())
        }
        let adapter = SimReadyOpenUSDAdapter(transport: transport)
        let fetched = try await adapter.fetchAsset(at: fixture.assetPath)
        let expectedManifest = try SimReadyUSDAParser.parse(
            assetID: fixture.assetPath,
            baseUSDA: fixture.baseUSDA,
            physicsUSDA: fixture.physicsUSDA,
            newtonUSDA: fixture.newtonUSDA,
            metadataJSON: fixture.metadataJSON
        )

        #expect(fetched.manifest == expectedManifest)
        #expect(fetched.thumbnailData == fixture.thumbnailPNG)

        let expectedUSDA = fixture.baseUSDA.utf8.count
            + fixture.physicsUSDA.utf8.count
            + fixture.newtonUSDA.utf8.count
        let expectedMetadata = fixture.packagingJSON.count + fixture.metadataJSON.count
        let expectedThumbnail = fixture.thumbnailPNG.count
        let expectedSkipped = 18_432_000 + 6_291_456 + 4_194_304

        #expect(fetched.accounting.usdaLayerBytes == expectedUSDA)
        #expect(fetched.accounting.metadataBytes == expectedMetadata)
        #expect(fetched.accounting.thumbnailBytes == expectedThumbnail)
        #expect(fetched.accounting.referencedAssetBytes == 0)
        #expect(fetched.accounting.skippedGeometryBytes == expectedSkipped)
        #expect(fetched.accounting.totalFetchedBytes == expectedUSDA + expectedMetadata + expectedThumbnail)
        #expect(fetched.accounting.fetchedPaths == [
            "packaging.json",
            ".metadata/metadata.json",
            "payloads/base.usda",
            "Physics/physics.usda",
            "Newton/enabled.usda",
            ".thumbs/256x256/dishwasher_01.png",
        ])
        #expect(fetched.accounting.skippedPaths == [
            "payloads/geometries.usd",
            "textures/albedo_4k.png",
            "textures/roughness_4k.png",
        ])

        let urls = transport.capturedURLs()
        #expect(urls.count == 6)
        #expect(!urls.contains { $0.contains("geometries.usd") })
        #expect(!urls.contains { $0.contains("textures/") })

        let encoded = try JSONEncoder().encode(fetched.accounting)
        let decoded = try JSONDecoder().decode(SimReadyByteAccounting.self, from: encoded)
        #expect(decoded == fetched.accounting)
    }

    @Test("Gracefully skips optional packaging, metadata, physics, newton, and thumbnail 404s without fabricating skipped bytes")
    func gracefullySkipsOptional404Layers() async throws {
        let fixture = DishwasherFixture()
        let baseOnlyTransport = MockSimReadyTransport { request, _, _ in
            let url = request.url?.absoluteString ?? ""
            if url.hasSuffix("/payloads/base.usda") {
                return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: Data(fixture.baseUSDA.utf8))
            }
            return CorpusStreamResponse(statusCode: 404, finalURL: request.url, data: Data())
        }
        let adapter = SimReadyOpenUSDAdapter(transport: baseOnlyTransport)
        let fetched = try await adapter.fetchAsset(at: fixture.assetPath)
        let expectedManifest = try SimReadyUSDAParser.parse(
            assetID: fixture.assetPath,
            baseUSDA: fixture.baseUSDA,
            physicsUSDA: nil,
            newtonUSDA: nil,
            metadataJSON: nil
        )

        #expect(fetched.manifest == expectedManifest)
        #expect(fetched.thumbnailData == nil)
        #expect(fetched.accounting.usdaLayerBytes == fixture.baseUSDA.utf8.count)
        #expect(fetched.accounting.metadataBytes == 0)
        #expect(fetched.accounting.thumbnailBytes == 0)
        #expect(fetched.accounting.referencedAssetBytes == 0)
        #expect(fetched.accounting.skippedGeometryBytes == 0)
        #expect(fetched.accounting.totalFetchedBytes == fixture.baseUSDA.utf8.count)
        #expect(fetched.accounting.fetchedPaths == ["payloads/base.usda"])
        #expect(fetched.accounting.skippedPaths.isEmpty)
    }
}

extension W42SimReadyTransportTests {
    @Test("Rejects non-allowlisted hosts, empty allowlists, private redirects, and HTTP 3xx responses")
    func rejectsSSRFNonAllowlistedAndEmptyAllowedHosts() async {
        let fixture = DishwasherFixture()
        let neverCalled = MockSimReadyTransport { request, _, _ in
            CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: Data())
        }

        let wrongHostAdapter = SimReadyOpenUSDAdapter(
            transport: neverCalled,
            options: SimReadyStreamOptions(allowedHosts: ["example.org"])
        )
        do {
            _ = try await wrongHostAdapter.fetchAsset(at: fixture.assetPath)
            Issue.record("Expected non-allowlisted host rejection")
        } catch {
            #expect(error.httpStatus == 400)
            #expect(error.localizedDescription.contains("ssrf_host_not_allowlisted"))
        }

        let emptyHostAdapter = SimReadyOpenUSDAdapter(
            transport: neverCalled,
            options: SimReadyStreamOptions(allowedHosts: [])
        )
        do {
            _ = try await emptyHostAdapter.fetchAsset(at: fixture.assetPath)
            Issue.record("Expected fail-closed empty allowedHosts rejection")
        } catch {
            #expect(error.httpStatus == 400)
            #expect(error.localizedDescription.contains("ssrf_empty_allowed_hosts"))
        }
        #expect(neverCalled.capturedURLs().isEmpty)

        let privateRedirectTransport = MockSimReadyTransport { _, _, _ in
            CorpusStreamResponse(
                statusCode: 200,
                finalURL: URL(string: "https://127.0.0.1/secret"),
                data: Data(fixture.baseUSDA.utf8)
            )
        }
        let redirectAdapter = SimReadyOpenUSDAdapter(transport: privateRedirectTransport)
        do {
            _ = try await redirectAdapter.fetchAsset(at: fixture.assetPath)
            Issue.record("Expected private finalURL SSRF rejection")
        } catch {
            #expect(error.httpStatus == 400)
            #expect(error.localizedDescription.contains("ssrf_private_host"))
        }

        let raw302Transport = MockSimReadyTransport { request, _, _ in
            CorpusStreamResponse(statusCode: 302, finalURL: request.url, data: Data())
        }
        let raw302Adapter = SimReadyOpenUSDAdapter(transport: raw302Transport)
        do {
            _ = try await raw302Adapter.fetchAsset(at: fixture.assetPath)
            Issue.record("Expected raw HTTP 302 rejection")
        } catch {
            #expect(error.httpStatus == 400)
            #expect(error.localizedDescription.contains("ssrf_redirect_blocked"))
        }
    }

    @Test(
        "Rejects unsafe assetPath traversal, scheme injection, NUL bytes, and control characters before transport",
        arguments: [
            "",
            "   ",
            "../secret",
            "appliances/../secret",
            "/etc/passwd",
            "appliances/dishwasher/",
            "appliances//dishwasher",
            "./dishwasher",
            "~root/dishwasher",
            "file:///etc/passwd",
            "https://evil.example/dishwasher",
            "appliances/dish\0washer",
            "appliances/dish\nwasher",
            "appliances/dish\rwasher",
            "appliances/dish\twasher",
            "appliances\\dishwasher",
            "appliances/%2e%2e/secret",
            "appliances/dishwasher?raw=1",
            "appliances/dishwasher#frag",
            "user@appliances/dishwasher",
        ]
    )
    func rejectsUnsafeAssetPathsBeforeTransport(unsafePath: String) async {
        let transport = MockSimReadyTransport { request, _, _ in
            CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: Data())
        }
        let adapter = SimReadyOpenUSDAdapter(transport: transport)
        do {
            _ = try await adapter.fetchAsset(at: unsafePath)
            Issue.record("Expected unsafe assetPath rejection for \(unsafePath.debugDescription)")
        } catch {
            #expect(error.httpStatus == 400)
        }
        #expect(transport.capturedURLs().isEmpty)
    }

    @Test("Rejects unsafe datasetRepo and revision values before issuing transport requests")
    func rejectsUnsafeRepoAndRevisionOptions() async {
        let transport = MockSimReadyTransport { request, _, _ in
            CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: Data())
        }
        let badRepo = SimReadyOpenUSDAdapter(
            transport: transport,
            options: SimReadyStreamOptions(datasetRepo: "../evil/repo")
        )
        do {
            _ = try await badRepo.fetchAsset(at: "appliances/dishwasher_01")
            Issue.record("Expected unsafe datasetRepo rejection")
        } catch {
            #expect(error.httpStatus == 400)
        }

        let badRev = SimReadyOpenUSDAdapter(
            transport: transport,
            options: SimReadyStreamOptions(revision: "main?download=1")
        )
        do {
            _ = try await badRev.fetchAsset(at: "appliances/dishwasher_01")
            Issue.record("Expected unsafe revision rejection")
        } catch {
            #expect(error.httpStatus == 400)
        }
        #expect(transport.capturedURLs().isEmpty)
    }
}

extension W42SimReadyTransportTests {
    @Test("Fails on missing required payloads/base.usda 404 and corrupt non-UTF-8 base.usda")
    func failsOnMissingOrCorruptRequiredBaseUSDA() async {
        let fixture = DishwasherFixture()
        let missingBaseTransport = MockSimReadyTransport { request, _, _ in
            let url = request.url?.absoluteString ?? ""
            if url.hasSuffix("/packaging.json") {
                return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: fixture.packagingJSON)
            }
            return CorpusStreamResponse(statusCode: 404, finalURL: request.url, data: Data())
        }
        let missingAdapter = SimReadyOpenUSDAdapter(transport: missingBaseTransport)
        do {
            _ = try await missingAdapter.fetchAsset(at: fixture.assetPath)
            Issue.record("Expected 404 failure for missing required payloads/base.usda")
        } catch {
            #expect(error.httpStatus == 404)
            #expect(error.localizedDescription.contains("payloads/base.usda"))
        }

        let corruptBaseTransport = MockSimReadyTransport { request, _, _ in
            let url = request.url?.absoluteString ?? ""
            if url.hasSuffix("/payloads/base.usda") {
                return CorpusStreamResponse(
                    statusCode: 200,
                    finalURL: request.url,
                    data: Data([0xFF, 0xFE, 0x80, 0x81])
                )
            }
            return CorpusStreamResponse(statusCode: 404, finalURL: request.url, data: Data())
        }
        let corruptAdapter = SimReadyOpenUSDAdapter(transport: corruptBaseTransport)
        do {
            _ = try await corruptAdapter.fetchAsset(at: fixture.assetPath)
            Issue.record("Expected invalid UTF-8 base.usda rejection")
        } catch {
            #expect(error.httpStatus == 500)
            #expect(error.localizedDescription.contains("simready_invalid_utf8_usda"))
        }
    }

    @Test("listEligibleMetadataPaths enforces includeThumbnail, includeGeometryUSD, map format, unsafe path rejection, and transfer limits")
    func listEligibleMetadataPathsAndBudgetEnforcement() async throws {
        let fixture = DishwasherFixture()
        let routes = fixture.routeTable()
        let transport = MockSimReadyTransport { request, _, _ in
            let url = request.url?.absoluteString ?? ""
            if let body = routes[url] {
                return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: body)
            }
            return CorpusStreamResponse(statusCode: 404, finalURL: request.url, data: Data())
        }

        let noThumbAdapter = SimReadyOpenUSDAdapter(
            transport: transport,
            options: SimReadyStreamOptions(includeThumbnail: false, includeGeometryUSD: false)
        )
        let resolvedURL = try noThumbAdapter.resolveURL(assetPath: fixture.assetPath, relativePath: "payloads/base.usda")
        #expect(resolvedURL.absoluteString == "https://huggingface.co/datasets/nvidia/simready-assets/resolve/main/appliances/dishwasher_01/payloads/base.usda")

        let noThumbPlan = try noThumbAdapter.listEligibleMetadataPaths(from: fixture.packagingJSON)
        #expect(!noThumbPlan.fetch.contains(".thumbs/256x256/dishwasher_01.png"))
        #expect(noThumbPlan.skipped.contains(".thumbs/256x256/dishwasher_01.png"))
        #expect(noThumbPlan.skippedBytes == 16 + 18_432_000 + 6_291_456 + 4_194_304)

        let withGeomAdapter = SimReadyOpenUSDAdapter(
            transport: transport,
            options: SimReadyStreamOptions(includeThumbnail: false, includeGeometryUSD: true)
        )
        let withGeomPlan = try withGeomAdapter.listEligibleMetadataPaths(from: fixture.packagingJSON)
        #expect(withGeomPlan.fetch.contains("payloads/geometries.usd"))
        #expect(!withGeomPlan.skipped.contains("payloads/geometries.usd"))
        let geomFetched = try await withGeomAdapter.fetchAsset(at: fixture.assetPath)
        #expect(geomFetched.thumbnailData == nil)
        #expect(geomFetched.accounting.referencedAssetBytes == fixture.geometryStub.count)
        #expect(geomFetched.accounting.fetchedPaths.contains("payloads/geometries.usd"))

        let mapPackaging = Data(#"{"files":{"payloads/base.usda":300,"geometries.usd":9000}}"#.utf8)
        let mapPlan = try noThumbAdapter.listEligibleMetadataPaths(from: mapPackaging)
        #expect(mapPlan.fetch == ["payloads/base.usda"])
        #expect(mapPlan.skipped == ["geometries.usd"])
        #expect(mapPlan.skippedBytes == 9000)

        let traversalPackaging = Data(#"{"files":[{"path":"../escape.usda","size":10}]}"#.utf8)
        #expect(throws: BasaltError.self) {
            _ = try noThumbAdapter.listEligibleMetadataPaths(from: traversalPackaging)
        }

        let negativeSizePackaging = Data(#"{"files":[{"path":"geometries.usd","size":-1}]}"#.utf8)
        #expect(throws: BasaltError.self) {
            _ = try noThumbAdapter.listEligibleMetadataPaths(from: negativeSizePackaging)
        }

        let tightLimitAdapter = SimReadyOpenUSDAdapter(
            transport: transport,
            options: SimReadyStreamOptions(limits: CorpusTransferLimits(maxTransferBytes: 256))
        )
        do {
            _ = try await tightLimitAdapter.fetchAsset(at: fixture.assetPath)
            Issue.record("Expected transfer limit rejection when response exceeds maxTransferBytes")
        } catch {
            #expect(error.httpStatus == 413)
        }
    }
}

extension W42SimReadyTransportTests {
    @Test
    func accountsForMissingBodiesAndStopsAtExactBudget() async throws {
        let fixture = DishwasherFixture()
        let data = Data(fixture.baseUSDA.utf8)
        let transport = MockSimReadyTransport { request, limits, _ in
            if request.url?.lastPathComponent == "base.usda" {
                #expect(limits.maxTransferBytes == data.count)
                return CorpusStreamResponse(statusCode: 200, finalURL: request.url, data: data)
            }
            return CorpusStreamResponse(statusCode: 404, finalURL: request.url, data: Data([1, 2, 3]))
        }
        let limit = data.count + 6
        let adapter = SimReadyOpenUSDAdapter(
            transport: transport, options: SimReadyStreamOptions(limits: CorpusTransferLimits(maxTransferBytes: limit))
        )
        let asset = try await adapter.fetchAsset(at: fixture.assetPath)
        #expect(asset.accounting.totalFetchedBytes == limit)
        #expect(asset.accounting.missingResponseBytes == 6)
        #expect(asset.accounting.usdaLayerBytes == data.count)
        #expect(asset.accounting.fetchedPaths == ["payloads/base.usda"])
        #expect(transport.capturedURLs().count == 3)
        let encoded = try JSONEncoder().encode(asset.accounting)
        #expect(try JSONDecoder().decode(SimReadyByteAccounting.self, from: encoded) == asset.accounting)
    }

    @Test
    func oversizedMissingBodyRejectsBeforeNextRequest() async {
        let fixture = DishwasherFixture()
        let transport = MockSimReadyTransport { request, _, _ in
            CorpusStreamResponse(statusCode: 404, finalURL: request.url, data: Data([1, 2, 3]))
        }
        let adapter = SimReadyOpenUSDAdapter(
            transport: transport, options: SimReadyStreamOptions(limits: CorpusTransferLimits(maxTransferBytes: 5))
        )
        do {
            _ = try await adapter.fetchAsset(at: fixture.assetPath)
            Issue.record("Expected an aggregate byte limit rejection")
        } catch {
            #expect(error.httpStatus == 413)
        }
        #expect(transport.capturedURLs().count == 2)
    }

    @Test
    func inconsistentCategoryOverflowDoesNotCommit() throws {
        var ledger = SimReadyByteAccounting(metadataBytes: Int.max)
        ledger.totalFetchedBytes = 4
        let original = ledger
        do {
            try ledger.recordFetched(path: "packaging.json", bytes: 1, kind: .metadata)
            Issue.record("Expected byte counter overflow")
        } catch {
            #expect(error.httpStatus == 413)
        }
        #expect(ledger == original)
    }
}
