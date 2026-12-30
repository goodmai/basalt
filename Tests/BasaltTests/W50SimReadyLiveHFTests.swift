@testable import BasaltCore
@testable import BasaltInference
import Foundation
import Synchronization
import Testing

private final class W50MockSimReadyTransport: CorpusByteStreamTransport {
    private let recordedURLs = Mutex<[String]>([])
    private let routes: [String: Data]

    init(routes: [String: Data]) {
        self.routes = routes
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
        if let data = routes[url.absoluteString] {
            return CorpusStreamResponse(statusCode: 200, finalURL: url, data: data)
        }
        return CorpusStreamResponse(statusCode: 404, finalURL: url, data: Data())
    }

    func capturedURLs() -> [String] {
        recordedURLs.withLock { $0 }
    }
}

@Suite("W50 Real-World NVIDIA SimReady Live HF Parsing, Articulation, and BOM Verification (#1810)")
struct W50SimReadyLiveHFTests {
    @Test("Parses verbatim NVIDIA dishwasher USDA with unbounded inf limits, pxr fallback mass, Wikidata arrays, child-mesh joints, and excluded helper scopes")
    func parsesRealDishwasherUSDAAndResolvesChildMeshJointsAndSemantics() throws {
        let manifest = try SimReadyUSDAParser.parse(
            assetID: LiveDishwasherFixtures.assetPath,
            baseUSDA: LiveDishwasherFixtures.baseUSDA,
            physicsUSDA: LiveDishwasherFixtures.physicsUSDA,
            newtonUSDA: LiveDishwasherFixtures.newtonUSDA,
            metadataJSON: nil
        )

        #expect(manifest.upAxis == .z && manifest.metersPerUnit == 1.0)
        #expect(manifest.parts.map(\.primPath) == [
            "/RootNode/Geometry/basket_01_obj_00",
            "/RootNode/Geometry/blade_01_obj_00",
            "/RootNode/Geometry/body_01_obj_00",
            "/RootNode/Geometry/door_01_obj_00",
            "/RootNode/Geometry/rack_01_obj_00",
            "/RootNode/Geometry/rack_02_obj_00",
        ])

        let byPath = Dictionary(manifest.parts.map { ($0.primPath, $0) }, uniquingKeysWith: { _, latest in latest })
        let body = try #require(byPath["/RootNode/Geometry/body_01_obj_00"])
        let door = try #require(byPath["/RootNode/Geometry/door_01_obj_00"])
        let basket = try #require(byPath["/RootNode/Geometry/basket_01_obj_00"])
        let rack1 = try #require(byPath["/RootNode/Geometry/rack_01_obj_00"])

        #expect(abs((body.massKg ?? 0) - 104.19427) < 1e-6)
        #expect(abs((door.massKg ?? 0) - 30.26621) < 1e-6)
        #expect(abs((basket.massKg ?? 0) - 1.425005900838311) < 1e-9)
        #expect(abs((rack1.massKg ?? 0) - 8.624048105067589) < 1e-9)
        #expect(body.material == SimReadyPhysicsMaterial(staticFriction: 0.3, dynamicFriction: 0.3, restitution: 0.1))
        #expect(basket.material == SimReadyPhysicsMaterial(staticFriction: 0.4, dynamicFriction: 0.4, restitution: 0.4))
        for part in manifest.parts {
            #expect(part.semanticClass == "dishwasher" && part.wikidataID == "Q186263")
        }

        let jointsByID = Dictionary(manifest.joints.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        #expect(manifest.joints.count == 5)
        let doorJoint = try #require(jointsByID["/RootNode/Joints/joint_door_01_joint_00"])
        #expect(doorJoint.parentPrimPath == "/RootNode/Geometry/body_01_obj_00")
        #expect(doorJoint.childPrimPath == "/RootNode/Geometry/door_01_obj_00")
        #expect(doorJoint.lowerLimit == 0.0 && doorJoint.upperLimit == 90.0)

        let bladeJoint = try #require(jointsByID["/RootNode/Joints/joint_blade_01_joint_00"])
        #expect(bladeJoint.lowerLimit == nil && bladeJoint.upperLimit == nil)
        let basketJoint = try #require(jointsByID["/RootNode/Joints/joint_basket_01_joint_00"])
        #expect(basketJoint.kind == .fixed && basketJoint.parentPrimPath == "/RootNode/Geometry/rack_02_obj_00")
    }

    @Test("Compiles verbatim NVIDIA dishwasher neutral and articulated midpoint poses to valid Sculta scenes")
    func compilesRealDishwasherNeutralAndArticulatedMidpointPosesToSculta() throws {
        let manifest = try SimReadyUSDAParser.parse(
            assetID: LiveDishwasherFixtures.assetPath,
            baseUSDA: LiveDishwasherFixtures.baseUSDA,
            physicsUSDA: LiveDishwasherFixtures.physicsUSDA,
            newtonUSDA: LiveDishwasherFixtures.newtonUSDA,
            metadataJSON: nil
        )
        let neutral = try SimReadyScultaCompiler.compile(manifest, pose: .neutral)
        let midpointPose = SimReadyArticulationPose(jointValues: [
            "/RootNode/Joints/joint_door_01_joint_00": 45.0,
            "/RootNode/Joints/joint_blade_01_joint_00": 1.57,
            "/RootNode/Joints/joint_rack_01_joint_00": 0.144815,
            "/RootNode/Joints/joint_rack_02_joint_00": 0.175,
        ])
        let articulated = try SimReadyScultaCompiler.compile(manifest, pose: midpointPose)

        let neutralPlan = try ScultaScene.parse(neutral.scultaJSON)
        let articulatedPlan = try ScultaScene.parse(articulated.scultaJSON)
        #expect(neutralPlan.parts.count == 6 && articulatedPlan.parts.count == 6)
        #expect(neutral.sidecar.partToPrim == articulated.sidecar.partToPrim)

        let primToIndex = Dictionary(neutral.sidecar.partToPrim.map { ($1, $0) }, uniquingKeysWith: { _, latest in latest })
        let bodyIdx = try #require(primToIndex["/RootNode/Geometry/body_01_obj_00"])
        let rack1Idx = try #require(primToIndex["/RootNode/Geometry/rack_01_obj_00"])
        let rack2Idx = try #require(primToIndex["/RootNode/Geometry/rack_02_obj_00"])
        let basketIdx = try #require(primToIndex["/RootNode/Geometry/basket_01_obj_00"])

        #expect(articulatedPlan.parts[bodyIdx].center == neutralPlan.parts[bodyIdx].center)
        #expect(articulatedPlan.parts[rack1Idx].center.x - neutralPlan.parts[rack1Idx].center.x == 145)
        #expect(articulatedPlan.parts[rack2Idx].center.x - neutralPlan.parts[rack2Idx].center.x == 175)
        #expect(articulatedPlan.parts[basketIdx].center.x - neutralPlan.parts[basketIdx].center.x == 175)
        #expect(articulated.scultaSource != neutral.scultaSource)
    }

    @Test("Inherits over child-mesh mass and physics material onto parent Xform and excludes nested guide Xforms")
    func inheritsOverChildMeshPhysicsAndExcludesNestedGuideXforms() throws {
        let manifest = try SimReadyUSDAParser.parse(
            assetID: "charcoal_stove_excerpt",
            baseUSDA: LiveDishwasherFixtures.charcoalStoveBase,
            physicsUSDA: LiveDishwasherFixtures.charcoalStovePhysics,
            newtonUSDA: nil,
            metadataJSON: nil
        )
        #expect(manifest.parts.map(\.primPath) == [
            "/RootNode/Geometry/casserole_01_obj_00",
            "/RootNode/Geometry/handle_01_obj_00",
        ])
        #expect(manifest.parts[0].massKg == 24.9)
        #expect(manifest.parts[0].material == SimReadyPhysicsMaterial(staticFriction: 0.35, dynamicFriction: 0.3, restitution: 0.1))
        #expect(manifest.parts[1].massKg == 0.85)
        #expect(manifest.parts[1].material == SimReadyPhysicsMaterial(staticFriction: 0.55, dynamicFriction: 0.45, restitution: 0.05))
        #expect(manifest.parts[0].semanticClass == "brazier" && manifest.parts[0].wikidataID == "Q1409660")
        let joint = try #require(manifest.joints.first)
        #expect(joint.parentPrimPath == "/RootNode/Geometry/casserole_01_obj_00")
        #expect(joint.childPrimPath == "/RootNode/Geometry/handle_01_obj_00")
    }
}

extension W50SimReadyLiveHFTests {
    @Test("Rejects non-finite floats on mass, friction, extents, scale, and invalid unbounded infinity signs")
    func rejectsNonFiniteMassAndInvalidInfinitySigns() {
        let invalidCases = [
            "#usda 1.0\ndef Cube \"B\" { float physics:mass = inf }\n",
            "#usda 1.0\ndef Cube \"B\" { float physics:mass = -inf }\n",
            "#usda 1.0\ndef Cube \"B\" { float physics:mass = nan }\n",
            "#usda 1.0\ndef Cube \"B\" { custom double pxr:usd:physics_mass = inf }\n",
            "#usda 1.0\ndef Cube \"B\" { custom double pxr:usd:physics_mass = nan }\n",
            "#usda 1.0\ndef Cube \"B\" { float physics:staticFriction = inf }\n",
            "#usda 1.0\ndef Cube \"B\" { float newton:rollingFriction = -0.1 }\n",
            "#usda 1.0\ndef Cube \"B\" { float3[] extent = [(-inf, 0, 0), (1, 1, 1)] }\n",
            "#usda 1.0\ndef Cube \"B\" { float3 xformOp:scale = (inf, 1, 1) }\n",
            "#usda 1.0\ndef Cube \"B\" { double3 xformOp:translate = (0, -inf, 0) }\n",
            "#usda 1.0\ndef Cube \"B\" { float physics:restitution = inf }\n",
            "#usda 1.0\n(metersPerUnit = inf)\ndef Cube \"B\" {}\n",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; float physics:lowerLimit = inf }\n",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; float physics:upperLimit = -inf }\n",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; float physics:lowerLimit = nan }\n",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; float physics:breakForce = -inf }\n",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; float physics:breakTorque = nan }\n",
        ]
        for badUSDA in invalidCases {
            #expect(throws: BasaltError.self) {
                _ = try SimReadyUSDAParser.parse(
                    assetID: "invalid_non_finite", baseUSDA: badUSDA, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: nil
                )
            }
        }
    }

    @Test("Fetches real NVIDIA live HF layout with BOM SHA-256 verification under liveNVIDIA and auto modes")
    func fetchesLiveNVIDIALayoutVerifiesBOMSHA256AndSkipsBinaryGeometry() async throws {
        let live = LiveDishwasherFixtures.makeLiveRoutes()
        for layout: SimReadyPackageLayout in [.liveNVIDIA, .auto] {
            let transport = W50MockSimReadyTransport(routes: live.routes)
            let adapter = SimReadyOpenUSDAdapter(
                transport: transport,
                options: SimReadyStreamOptions().withPackageLayout(layout)
            )
            let fetched = try await adapter.fetchAsset(at: LiveDishwasherFixtures.assetPath)
            #expect(fetched.manifest.parts.count == 6 && fetched.manifest.joints.count == 5)
            #expect(fetched.thumbnailData == LiveDishwasherFixtures.thumbnailPNG)
            #expect(fetched.verifiedBOMDigests == live.digests)
            #expect(fetched.accounting.fetchedPaths == [
                "com.nvidia.simready.packaging.json",
                ".metadata/com.nvidia.simready.packaging.bom.json",
                "simready_usd/payloads/base.usda",
                "simready_usd/payloads/Physics/physics.usda",
                "simready_usd/payloads/Newton/enabled.usda",
                "simready_usd/.thumbs/256x256/sm_appliance_dishwasher_a01_01.usd.png",
            ])
            #expect(fetched.accounting.skippedGeometryBytes == 21_123 + 91_000 + 20_673_810 + 78_836_162)
            #expect(!transport.capturedURLs().contains { $0.contains("geometries.usd") || $0.contains("Textures/") })
            #expect(transport.capturedURLs().count == 6)

            let plan = try adapter.listEligibleMetadataPaths(from: live.bomData)
            #expect(plan.fetch.contains("simready_usd/payloads/base.usda"))
            #expect(plan.fetch.contains("simready_usd/.thumbs/256x256/sm_appliance_dishwasher_a01_01.usd.png"))
            #expect(plan.skipped.contains("simready_usd/payloads/geometries.usd"))
            #expect(plan.skipped.contains("simready_usd/Textures/.thumbs/256x256/t_metal_chrome_a01_tile_alb.png.png"))
        }
    }

    @Test("Fails closed on tampered BOM or USDA SHA-256 digests, malformed hashes, and traversal BOM names")
    func failsClosedOnTamperedBOMAndTraversalNames() async {
        let tamperedCases: [([String: Data], String)] = [
            (LiveDishwasherFixtures.makeLiveRoutes(tamperBase: true).routes, "simready_bom_sha256_mismatch"),
            (LiveDishwasherFixtures.makeLiveRoutes(tamperBOM: true).routes, "simready_bom_sha256_mismatch"),
            (LiveDishwasherFixtures.makeLiveRoutes(badBOMDigestFormat: true).routes, "simready_invalid_bom_sha256_format"),
            (LiveDishwasherFixtures.makeLiveRoutes(bomFilename: "../escape.json").routes, "simready_invalid_bom_filename"),
        ]
        for (routes, expectedToken) in tamperedCases {
            let adapter = SimReadyOpenUSDAdapter(
                transport: W50MockSimReadyTransport(routes: routes),
                options: .liveNVIDIA
            )
            do {
                _ = try await adapter.fetchAsset(at: LiveDishwasherFixtures.assetPath)
                Issue.record("Expected failure containing \(expectedToken)")
            } catch {
                #expect(error.localizedDescription.contains(expectedToken))
            }
        }
    }

    @Test("Auto package layout falls back cleanly to legacy layout when NVIDIA packaging is absent")
    func autoPackageLayoutFallsBackToLegacy() async throws {
        let legacyPrefix = "https://huggingface.co/datasets/nvidia/simready-assets/resolve/main/legacy/box_01/"
        let legacyRoutes: [String: Data] = [
            "\(legacyPrefix)packaging.json": Data(#"{"files":[{"path":"payloads/base.usda","size":64}]}"#.utf8),
            "\(legacyPrefix)payloads/base.usda": Data("#usda 1.0\ndef Cube \"Box\" { double size = 1.0 }\n".utf8),
        ]
        let autoLegacy = SimReadyOpenUSDAdapter(
            transport: W50MockSimReadyTransport(routes: legacyRoutes),
            options: SimReadyStreamOptions().withPackageLayout(.auto).withVerifyBOMHashes(false)
        )
        let fetched = try await autoLegacy.fetchAsset(at: "legacy/box_01")
        #expect(fetched.manifest.parts.map(\.primPath) == ["/Box"])
        #expect(fetched.verifiedBOMDigests.isEmpty)
        #expect(SimReadyPackageLayout.allCases == [.legacy, .liveNVIDIA, .auto])
    }
}
