import BasaltCore
import Foundation
import Testing

private enum SimReadyTestFixtures {
    static let dishwasherBase = """
    #usda 1.0
    (
        defaultPrim = "appliance_dishwasher_a01"
        metersPerUnit = 0.01
        upAxis = "Z"
        doc = \"\"\"NVIDIA SimReady Dishwasher\"\"\"
        subLayers = [
            @./appliance_dishwasher_a01_physics.usda@,
            @./appliance_dishwasher_a01_newton.usda@
        ]
    )
    def Xform "appliance_dishwasher_a01" (
        kind = "assembly"
    )
    {
        def Mesh "Body"
        {
            float3[] extent = [(-30, -30, 0), (30, 30, 85)]
            double3 xformOp:translate = (0, 0, 0)
            float3 xformOp:scale = (1, 1, 1)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }
        def Cube "Door"
        {
            float3[] extent = [(-30, -2, -37.5), (30, 2, 37.5)]
            double3 xformOp:translate = (0, -32, 42.5)
        }
        def Cylinder "Handle"
        {
            double radius = 1.5
            double height = 40
            uniform token axis = "X"
            double3 xformOp:translate = (0, -35, 76)
        }
        def Sphere "StatusDial"
        {
            double radius = 2.0
            double3 xformOp:translate = (20, -34, 80)
        }
    }
    """

    static let dishwasherPhysics = """
    #usda 1.0
    (
        metersPerUnit = 0.01
        upAxis = "Z"
    )
    over "appliance_dishwasher_a01"
    {
        def Material "StainlessSteel" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {
            float physics:staticFriction = 0.45
            float physics:dynamicFriction = 0.35
            float physics:restitution = 0.08
        }
        over "Body" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        )
        {
            float physics:mass = 42.5
            rel material:binding:physics = </appliance_dishwasher_a01/StainlessSteel>
        }
        over "Door" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        )
        {
            float physics:mass = 6.2
            rel material:binding:physics = </appliance_dishwasher_a01/StainlessSteel>
        }
        def PhysicsRevoluteJoint "DoorHinge"
        {
            rel physics:body0 = </appliance_dishwasher_a01/Body>
            rel physics:body1 = </appliance_dishwasher_a01/Door>
            uniform token physics:axis = "X"
            float physics:lowerLimit = 0.0
            float physics:upperLimit = 90.0
            point3f physics:localPos0 = (0, -30, 5)
        }
    }
    """

    static let dishwasherNewton = """
    #usda 1.0
    over "appliance_dishwasher_a01"
    {
        over "StainlessSteel" (
            prepend apiSchemas = ["NewtonMaterialAPI"]
        )
        {
            float newton:staticFriction = 0.62
            float newton:dynamicFriction = 0.48
            float newton:restitution = 0.03
        }
        over "Door" (
            prepend apiSchemas = ["NewtonMaterialAPI"]
        )
        {
            float newton:restitution = 0.01
        }
    }
    """

    static let dishwasherMetadata = Data("""
    {
        "asset_id": "appliance_dishwasher_a01",
        "semantic:class": "dishwasher",
        "wikidata": "Q186263",
        "prims": {
            "/appliance_dishwasher_a01/Door": {
                "semantic:class": "dishwasher_door",
                "wikidata": "Q36794"
            }
        }
    }
    """.utf8)

    static let yUpTable = """
    #usda 1.0
    (
        upAxis = "Y"
        metersPerUnit = 1
    )
    def Xform "Table"
    {
        double3 xformOp:translate = (1.0, 0.5, 0.0)
        float3 xformOp:scale = (2.0, 1.0, 1.0)
        rel material:binding
        def Cube "Top" (
            customData = {
                string semantic:class = "table_top"
                string wikidata = "Q14748"
            }
        )
        {
            double size = 0.5
            double3 xformOp:translate = (0.25, 0.2, 0.0)
            float physics:mass = 12.0
            float physics:staticFriction = 0.5
            float physics:dynamicFriction = 0.4
            float physics:restitution = 0.1
        }
        def Mesh "LegMesh"
        {
            point3f[] points = [(-0.05, -0.5, -0.05), (0.05, 0.0, 0.05)]
        }
        def PhysicsFixedJoint "AnchorToFloor"
        {
            rel physics:body1 = </Table/Top>
            point3f physics:localPos0 = (0.0, -0.5, 0.0)
        }
    }
    """

    static let prismaticCabinet = """
    #usda 1.0
    (
        upAxis = "Z"
        metersPerUnit = 0.01
    )
    def Xform "Cabinet"
    {
        def Xform "Frame"
        {
            float physics:mass = 25.0
            def Mesh "FrameGeo"
            {
                float3[] extent = [(-40, -30, 0), (40, 30, 90)]
            }
        }
        def Xform "TopDrawer"
        {
            double3 xformOp:translate = (0, 0, 70)
            float physics:mass = 3.5
            def Mesh "DrawerBox"
            {
                float3[] extent = [(-36, -28, -8), (36, 28, 8)]
            }
        }
        def PhysicsPrismaticJoint "DrawerSlide"
        {
            prepend rel physics:body0 = [</Cabinet/Frame>]
            prepend rel physics:body1 = [</Cabinet/TopDrawer>]
            float3 physics:axis = (0, 3, 4)
            float physics:lowerLimit = 0.0
            float physics:upperLimit = 45.0
            point3f physics:localPos0 = (0, -28, 70)
        }
    }
    """
}

@Suite("NVIDIA SimReady OpenUSD #usda 1.0 parser and scene manifest value core (#1810)")
struct W42SimReadyUSDAParserTests {
    private static func approxEqual(_ lhs: SIMD3<Double>, _ rhs: SIMD3<Double>, tolerance: Double = 1e-9) -> Bool {
        abs(lhs.x - rhs.x) <= tolerance && abs(lhs.y - rhs.y) <= tolerance && abs(lhs.z - rhs.z) <= tolerance
    }

    private static func expectInvalidRequest(_ body: () throws -> some Any) {
        do {
            _ = try body()
            Issue.record("Expected BasaltError.invalidRequestStructure to be thrown")
        } catch let error as BasaltError {
            if case .invalidRequestStructure = error { return }
            Issue.record("Expected invalidRequestStructure, got \(error)")
        } catch {
            Issue.record("Expected BasaltError, got \(error)")
        }
    }

    @Test("Parses SimReady dishwasher asset parts, mass, Newton material overrides, and Wikidata Q186263")
    func parsesSimReadyDishwasherPartsAndPhysics() throws {
        let manifest = try SimReadyUSDAParser.parse(
            assetID: "appliance_dishwasher_a01",
            baseUSDA: SimReadyTestFixtures.dishwasherBase,
            physicsUSDA: SimReadyTestFixtures.dishwasherPhysics,
            newtonUSDA: SimReadyTestFixtures.dishwasherNewton,
            metadataJSON: SimReadyTestFixtures.dishwasherMetadata
        )

        #expect(manifest.assetID == "appliance_dishwasher_a01")
        #expect(manifest.upAxis == .z)
        #expect(abs(manifest.metersPerUnit - 0.01) < 1e-12)
        #expect(manifest.parts.map(\.partIndex) == [0, 1, 2, 3])
        #expect(manifest.parts.map(\.primPath) == [
            "/appliance_dishwasher_a01/Body",
            "/appliance_dishwasher_a01/Door",
            "/appliance_dishwasher_a01/Handle",
            "/appliance_dishwasher_a01/StatusDial",
        ])

        let body = manifest.parts[0]
        #expect(body.primitiveHint == .box)
        #expect(Self.approxEqual(body.sizeMeters, SIMD3(0.60, 0.60, 0.85)))
        #expect(Self.approxEqual(body.centerMeters, SIMD3(0.0, 0.0, 0.425)))
        #expect(body.massKg == 42.5)
        #expect(body.material == SimReadyPhysicsMaterial(staticFriction: 0.62, dynamicFriction: 0.48, restitution: 0.03))
        #expect(body.semanticClass == "dishwasher" && body.wikidataID == "Q186263")

        let door = manifest.parts[1]
        #expect(door.primitiveHint == .box && door.massKg == 6.2)
        #expect(Self.approxEqual(door.sizeMeters, SIMD3(0.60, 0.04, 0.75)))
        #expect(Self.approxEqual(door.centerMeters, SIMD3(0.0, -0.32, 0.425)))
        #expect(door.material == SimReadyPhysicsMaterial(staticFriction: 0.62, dynamicFriction: 0.48, restitution: 0.01))
        #expect(door.semanticClass == "dishwasher_door" && door.wikidataID == "Q36794")

        #expect(manifest.parts[2].primitiveHint == .cylinder)
        #expect(Self.approxEqual(manifest.parts[2].sizeMeters, SIMD3(0.40, 0.03, 0.03)))
        #expect(manifest.parts[3].primitiveHint == .ellipsoid)
        #expect(Self.approxEqual(manifest.parts[3].sizeMeters, SIMD3(0.04, 0.04, 0.04)))
    }

    @Test("Parses SimReady dishwasher revolute door joint and source file byte counts")
    func parsesSimReadyDishwasherJointAndBytes() throws {
        let manifest = try SimReadyUSDAParser.parse(
            assetID: "appliance_dishwasher_a01",
            baseUSDA: SimReadyTestFixtures.dishwasherBase,
            physicsUSDA: SimReadyTestFixtures.dishwasherPhysics,
            newtonUSDA: SimReadyTestFixtures.dishwasherNewton,
            metadataJSON: SimReadyTestFixtures.dishwasherMetadata
        )

        let joint = try #require(manifest.joints.first)
        #expect(manifest.joints.count == 1)
        #expect(joint.id == "/appliance_dishwasher_a01/DoorHinge")
        #expect(joint.kind == .revolute)
        #expect(joint.parentPrimPath == "/appliance_dishwasher_a01/Body")
        #expect(joint.childPrimPath == "/appliance_dishwasher_a01/Door")
        #expect(Self.approxEqual(joint.axis, SIMD3(1.0, 0.0, 0.0)))
        #expect(joint.lowerLimit == 0.0 && joint.upperLimit == 90.0)
        #expect(Self.approxEqual(joint.localAnchor, SIMD3(0.0, -0.30, 0.05)))
        #expect(manifest.sourceFileBytes == [
            "base": SimReadyTestFixtures.dishwasherBase.utf8.count,
            "physics": SimReadyTestFixtures.dishwasherPhysics.utf8.count,
            "newton": SimReadyTestFixtures.dishwasherNewton.utf8.count,
            "metadata": SimReadyTestFixtures.dishwasherMetadata.count,
        ])
    }

    @Test("Parses Y-up asset with metersPerUnit 1, parent transforms, points AABB, inline customData, and fixed joint")
    func parsesYUpAssetAndFixedJoint() throws {
        let manifest = try SimReadyUSDAParser.parse(
            assetID: "furniture_table_01",
            baseUSDA: SimReadyTestFixtures.yUpTable,
            physicsUSDA: nil,
            newtonUSDA: nil,
            metadataJSON: nil
        )

        #expect(manifest.upAxis == .y && manifest.metersPerUnit == 1.0)
        #expect(manifest.parts.map(\.primPath) == ["/Table/LegMesh", "/Table/Top"])

        let leg = manifest.parts[0]
        #expect(Self.approxEqual(leg.sizeMeters, SIMD3(0.20, 0.50, 0.10)))
        #expect(Self.approxEqual(leg.centerMeters, SIMD3(1.0, 0.25, 0.0)))

        let top = manifest.parts[1]
        #expect(Self.approxEqual(top.sizeMeters, SIMD3(1.0, 0.5, 0.5)))
        #expect(Self.approxEqual(top.centerMeters, SIMD3(1.5, 0.7, 0.0)))
        #expect(top.massKg == 12.0 && top.semanticClass == "table_top" && top.wikidataID == "Q14748")

        let joint = try #require(manifest.joints.first)
        #expect(joint.kind == .fixed && joint.parentPrimPath.isEmpty && joint.childPrimPath == "/Table/Top")
        #expect(Self.approxEqual(joint.axis, .zero))
        #expect(Self.approxEqual(joint.localAnchor, SIMD3(0.0, -0.5, 0.0)))
    }
}

extension W42SimReadyUSDAParserTests {
    @Test("Parses prismatic drawer joint with normalized vector axis, unit-scaled limits, and Xform child bounds")
    func parsesPrismaticDrawerJointAndXformAggregation() throws {
        let manifest = try SimReadyUSDAParser.parse(
            assetID: "cabinet_drawer_01",
            baseUSDA: SimReadyTestFixtures.prismaticCabinet,
            physicsUSDA: nil,
            newtonUSDA: nil,
            metadataJSON: nil
        )

        let slide = try #require(manifest.joints.first)
        #expect(slide.kind == .prismatic)
        #expect(slide.parentPrimPath == "/Cabinet/Frame")
        #expect(slide.childPrimPath == "/Cabinet/TopDrawer")
        #expect(Self.approxEqual(slide.axis, SIMD3(0.0, 0.6, 0.8)))
        #expect(abs((slide.lowerLimit ?? -1.0) - 0.0) < 1e-9)
        #expect(abs((slide.upperLimit ?? -1.0) - 0.45) < 1e-9)
        #expect(Self.approxEqual(slide.localAnchor, SIMD3(0.0, -0.28, 0.70)))

        let frame = try #require(manifest.parts.first { $0.primPath == "/Cabinet/Frame" })
        #expect(Self.approxEqual(frame.sizeMeters, SIMD3(0.80, 0.60, 0.90)))
        #expect(Self.approxEqual(frame.centerMeters, SIMD3(0.0, 0.0, 0.45)))
        #expect(frame.massKg == 25.0)
    }

    @Test("Preserves deterministic sorted partIndex to primPath mapping and lossless Codable round-trip")
    func stablePartIndexAndCodableRoundTrip() throws {
        let orderA = """
        #usda 1.0
        (upAxis = "Z"; metersPerUnit = 1.0)
        def Xform "Root" {
            def Cube "Zebra" { double size = 1.0 }
            def Sphere "Alpha" { double radius = 0.5 }
            def Cylinder "Middle" { double radius = 0.25; double height = 1.0 }
        }
        """
        let orderB = """
        #usda 1.0
        (upAxis = "Z"; metersPerUnit = 1.0)
        def Xform "Root" {
            def Cylinder "Middle" { double radius = 0.25; double height = 1.0 }
            def Cube "Zebra" { double size = 1.0 }
            def Sphere "Alpha" { double radius = 0.5 }
        }
        """

        let manifestA = try SimReadyUSDAParser.parse(assetID: "order_test", baseUSDA: orderA, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: nil)
        let manifestB = try SimReadyUSDAParser.parse(assetID: "order_test", baseUSDA: orderB, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: nil)

        #expect(manifestA.parts == manifestB.parts)
        #expect(manifestA.parts.map(\.partIndex) == [0, 1, 2])
        #expect(manifestA.parts.map(\.primPath) == ["/Root/Alpha", "/Root/Middle", "/Root/Zebra"])
        #expect(manifestA.parts.map(\.primitiveHint) == [.ellipsoid, .cylinder, .box])

        let encoded = try JSONEncoder().encode(manifestA)
        let decoded = try JSONDecoder().decode(SimReadySceneManifest.self, from: encoded)
        #expect(decoded == manifestA)
    }

    @Test("Handles duplicate keys in metadataJSON safely without trapping and rejects malformed or overly deep metadata JSON")
    func handlesDuplicateMetadataKeysAndRejectsMalformedJSON() throws {
        let base = "#usda 1.0\ndef Cube \"Body\" { double size = 1.0 }\n"
        let dupJSON = Data("""
        {
            "semantic:class": "old_class",
            "semantic:class": "appliance",
            "wikidata": "Q1",
            "wikidata": "Q186263",
            "/Body": { "semantic:class": "override_first" },
            "/Body": { "semantic:class": "dishwasher", "wikidata": ["Q186263"] }
        }
        """.utf8)

        let manifest = try SimReadyUSDAParser.parse(assetID: "dup_meta", baseUSDA: base, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: dupJSON)
        let body = try #require(manifest.parts.first)
        #expect(body.semanticClass == "dishwasher" && body.wikidataID == "Q186263")

        Self.expectInvalidRequest {
            try SimReadyUSDAParser.parse(assetID: "bad_json", baseUSDA: base, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: Data("[1,2]".utf8))
        }
        Self.expectInvalidRequest {
            try SimReadyUSDAParser.parse(assetID: "bad_json", baseUSDA: base, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: Data("{broken".utf8))
        }
        let deepJSON = Data((String(repeating: "{\"a\":", count: 33) + "1" + String(repeating: "}", count: 33)).utf8)
        Self.expectInvalidRequest {
            try SimReadyUSDAParser.parse(assetID: "deep_json", baseUSDA: base, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: deepJSON)
        }
    }

    @Test("Accepts exact maxNestingDepth 32 and rejects nesting depth 33")
    func enforcesNestingDepthLimit() throws {
        func buildNested(depth: Int) -> String {
            var usda = "#usda 1.0\n"
            for i in 1 ... depth { usda += "def Xform \"L\(i)\" {\n" }
            usda += "float3[] extent = [(-1, -1, -1), (1, 1, 1)]\n"
            for _ in 1 ... depth { usda += "}\n" }
            return usda
        }

        let atLimit = try SimReadyUSDAParser.parse(
            assetID: "depth_32",
            baseUSDA: buildNested(depth: SimReadyUSDAParser.maxNestingDepth),
            physicsUSDA: nil,
            newtonUSDA: nil,
            metadataJSON: nil
        )
        #expect(atLimit.parts.count == 1)

        Self.expectInvalidRequest {
            try SimReadyUSDAParser.parse(
                assetID: "depth_33",
                baseUSDA: buildNested(depth: SimReadyUSDAParser.maxNestingDepth + 1),
                physicsUSDA: nil,
                newtonUSDA: nil,
                metadataJSON: nil
            )
        }
    }
}

extension W42SimReadyUSDAParserTests {
    @Test("Rejects oversized inputs exceeding maxInputBytes across single or combined files")
    func rejectsOversizedInputs() {
        let oversized = "#usda 1.0\n" + String(repeating: " ", count: SimReadyUSDAParser.maxInputBytes)
        Self.expectInvalidRequest {
            try SimReadyUSDAParser.parse(assetID: "too_big", baseUSDA: oversized, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: nil)
        }

        let halfPlus = "#usda 1.0\n" + String(repeating: " ", count: SimReadyUSDAParser.maxInputBytes / 2 + 128)
        Self.expectInvalidRequest {
            try SimReadyUSDAParser.parse(assetID: "combined_big", baseUSDA: halfPlus, physicsUSDA: halfPlus, newtonUSDA: nil, metadataJSON: nil)
        }
    }

    @Test("Rejects non-finite float tokens in USDA properties", arguments: ["nan", "NaN", "-nan", "inf", "-inf", "Infinity", "1e400"])
    func rejectsNonFiniteFloats(badFloat: String) {
        let usda = "#usda 1.0\ndef Cube \"Body\" { float physics:mass = \(badFloat) }\n"
        Self.expectInvalidRequest {
            try SimReadyUSDAParser.parse(assetID: "nan_test", baseUSDA: usda, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: nil)
        }
    }

    @Test("Rejects inverted joint limits, missing body1, self-joint, and invalid joint axis")
    func rejectsInvalidJoints() {
        let cases = [
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; float physics:lowerLimit = 90; float physics:upperLimit = 10 }",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsPrismaticJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; float physics:lowerLimit = 0.5; float physics:upperLimit = 0.1 }",
            "#usda 1.0\ndef Cube \"A\" {}\ndef PhysicsPrismaticJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </A> }",
            "#usda 1.0\ndef Cube \"A\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A> }",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; uniform token physics:axis = \"W\" }",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"B\" {}\ndef PhysicsRevoluteJoint \"J\" { rel physics:body0 = </A>; rel physics:body1 = </B>; float3 physics:axis = (0, 0, 0) }",
        ]
        for badUSDA in cases {
            Self.expectInvalidRequest {
                try SimReadyUSDAParser.parse(assetID: "bad_joint", baseUSDA: badUSDA, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: nil)
            }
        }
    }

    @Test("Rejects invalid headers, empty assetID, bad metersPerUnit/upAxis, inverted extent, negative physics, and duplicate defs")
    func rejectsInvalidHeadersBoundsAndPhysics() {
        Self.expectInvalidRequest {
            try SimReadyUSDAParser.parse(assetID: "   ", baseUSDA: "#usda 1.0\ndef Cube \"A\" {}\n", physicsUSDA: nil, newtonUSDA: nil, metadataJSON: nil)
        }
        let cases = [
            "def Cube \"A\" {}\n",
            "#usda 2.0\ndef Cube \"A\" {}\n",
            "#usda 1.0\n( metersPerUnit = -0.01 )\ndef Cube \"A\" {}\n",
            "#usda 1.0\n( metersPerUnit = 0 )\ndef Cube \"A\" {}\n",
            "#usda 1.0\n( upAxis = \"X\" )\ndef Cube \"A\" {}\n",
            "#usda 1.0\ndef Cube \"A\" { float3[] extent = [(1, 0, 0), (-1, 1, 1)] }\n",
            "#usda 1.0\ndef Cube \"A\" { float physics:mass = -2.0 }\n",
            "#usda 1.0\ndef Cube \"A\" { float physics:staticFriction = -0.1 }\n",
            "#usda 1.0\ndef Cube \"A\" { float physics:restitution = 1.5 }\n",
            "#usda 1.0\ndef Cube \"A\" {}\ndef Cube \"A\" {}\n",
            "#usda 1.0\ndef Cube \"A\" {\n",
            "#usda 1.0\ndef Cube \"A\" {}\u{0000}\n",
        ]
        for badUSDA in cases {
            Self.expectInvalidRequest {
                try SimReadyUSDAParser.parse(assetID: "bad_usda", baseUSDA: badUSDA, physicsUSDA: nil, newtonUSDA: nil, metadataJSON: nil)
            }
        }
    }

    @Test("Public value types and Option 1 fluent builders round-trip losslessly via Codable")
    func publicValueTypesCodableRoundTrip() throws {
        let material = SimReadyPhysicsMaterial(staticFriction: 0.6, dynamicFriction: 0.4, restitution: 0.05)
        let node = SimReadyPrimNode(
            primPath: "/World/Door",
            partIndex: 0,
            primitiveHint: .box,
            sizeMeters: SIMD3(0.6, 0.04, 0.8),
            centerMeters: SIMD3(0.0, -0.3, 0.4)
        ).withPhysics(massKg: 6.5, material: material)
            .withSemantics(semanticClass: "door", wikidataID: "Q36794")
        let joint = SimReadyJointSpec(
            id: "/World/Hinge",
            kind: .revolute,
            parentPrimPath: "/World/Body",
            childPrimPath: "/World/Door",
            axis: SIMD3(1, 0, 0),
            localAnchor: SIMD3(0, -0.3, 0.05)
        ).withLimits(lower: 0, upper: 90)
        let manifest = SimReadySceneManifest(
            assetID: "roundtrip_asset",
            upAxis: .z,
            metersPerUnit: 0.01,
            parts: [node],
            joints: [joint],
            sourceFileBytes: ["base": 128]
        )

        #expect(SimReadyUpAxis.allCases == [.y, .z])
        #expect(SimReadyJointKind.allCases == [.revolute, .prismatic, .fixed])
        let data = try JSONEncoder().encode(manifest)
        let decoded = try JSONDecoder().decode(SimReadySceneManifest.self, from: data)
        #expect(decoded == manifest)
    }
}
