import Foundation
import Testing
@testable import BasaltCore

@Suite("W42 SimReady to Sculta Articulated Compiler and Physics Sidecar Tests")
struct W42SimReadyScultaCompilerTests {
    static let steelMaterial = SimReadyPhysicsMaterial(staticFriction: 0.62, dynamicFriction: 0.45, restitution: 0.12)
    static let doorMaterial = SimReadyPhysicsMaterial(staticFriction: 0.55, dynamicFriction: 0.40, restitution: 0.15)
    static let woodMaterial = SimReadyPhysicsMaterial(staticFriction: 0.50, dynamicFriction: 0.35, restitution: 0.10)

    static func makeDishwasherManifest() -> SimReadySceneManifest {
        let body = SimReadyPrimNode(
            primPath: "/World/Dishwasher/Body", partIndex: 0, primitiveHint: .box,
            sizeMeters: SIMD3(0.60, 0.85, 0.60), centerMeters: SIMD3(0.0, 0.425, 0.0)
        ).withPhysics(massKg: 42.0, material: steelMaterial).withSemantics(semanticClass: "dishwasher_body", wikidataID: "Q186263")
        let door = SimReadyPrimNode(
            primPath: "/World/Dishwasher/Door", partIndex: 1, primitiveHint: .box,
            sizeMeters: SIMD3(0.58, 0.72, 0.05), centerMeters: SIMD3(0.0, 0.41, 0.325)
        ).withPhysics(massKg: 6.5, material: doorMaterial).withSemantics(semanticClass: "dishwasher_door", wikidataID: nil)
        let handle = SimReadyPrimNode(
            primPath: "/World/Dishwasher/Handle", partIndex: 2, primitiveHint: .cylinder,
            sizeMeters: SIMD3(0.42, 0.03, 0.04), centerMeters: SIMD3(0.0, 0.70, 0.365)
        ).withPhysics(massKg: 0.4, material: steelMaterial)
        let hinge = SimReadyJointSpec(
            id: "door_hinge", kind: .revolute,
            parentPrimPath: "/World/Dishwasher/Body", childPrimPath: "/World/Dishwasher/Door",
            axis: SIMD3(1.0, 0.0, 0.0), localAnchor: SIMD3(0.0, 0.05, 0.325)
        ).withLimits(lower: 0.0, upper: Double.pi / 2.0)
        let mount = SimReadyJointSpec(
            id: "handle_mount", kind: .fixed,
            parentPrimPath: "/World/Dishwasher/Door", childPrimPath: "/World/Dishwasher/Handle",
            axis: .zero, localAnchor: .zero
        )
        return SimReadySceneManifest(
            assetID: "simready_dishwasher_01", upAxis: .y, metersPerUnit: 1.0,
            parts: [body, door, handle], joints: [hinge, mount], sourceFileBytes: ["dishwasher.usd": 8192]
        )
    }

    static func makeDrawerManifest() -> SimReadySceneManifest {
        let carcass = SimReadyPrimNode(
            primPath: "/World/Cabinet/Carcass", partIndex: 0, primitiveHint: .box,
            sizeMeters: SIMD3(0.60, 0.55, 0.80), centerMeters: SIMD3(0.0, 0.0, 0.40)
        ).withPhysics(massKg: 28.0, material: woodMaterial)
        let drawer = SimReadyPrimNode(
            primPath: "/World/Cabinet/Drawer", partIndex: 1, primitiveHint: .box,
            sizeMeters: SIMD3(0.54, 0.50, 0.18), centerMeters: SIMD3(0.0, -0.02, 0.65)
        ).withPhysics(massKg: 4.2, material: doorMaterial)
        let slide = SimReadyJointSpec(
            id: "drawer_slide", kind: .prismatic,
            parentPrimPath: "/World/Cabinet/Carcass", childPrimPath: "/World/Cabinet/Drawer",
            axis: SIMD3(0.0, -1.0, 0.0), localAnchor: .zero
        ).withLimits(lower: 0.0, upper: 0.40)
        return SimReadySceneManifest(
            assetID: "simready_cabinet_drawer_01", upAxis: .z, metersPerUnit: 0.01,
            parts: [carcass, drawer], joints: [slide], sourceFileBytes: ["cabinet.usda": 4096]
        )
    }

    @Test("Rendered Sculta geometry round-trips through ScultaScene separately from articulated physics sidecar")
    func separateGeometryAndSidecarRoundTrips() throws {
        let manifest = Self.makeDishwasherManifest()
        let bundle = try SimReadyScultaCompiler.compile(manifest, pose: .neutral)

        let reparsedPlan = try ScultaScene.parse(bundle.scultaJSON)
        let expectedPlan = try PartGroundCore.toScultaPlan(bundle.program)
        #expect(reparsedPlan == expectedPlan)
        #expect(try ScultaScene.render(bundle.scultaJSON) == bundle.scultaSource)
        #expect(reparsedPlan.parts.count == 3)
        for part in reparsedPlan.parts {
            #expect((1...1000).contains(part.size.x))
            #expect((1...1000).contains(part.size.y))
            #expect((1...1000).contains(part.size.z))
            #expect((-10_000...10_000).contains(part.center.x))
            #expect((-10_000...10_000).contains(part.center.y))
            #expect((0...10_000).contains(part.center.z))
        }

        let sidecarData = try SimReadyScultaCompiler.encodeSidecarJSON(bundle.sidecar)
        let sidecarText = String(decoding: sidecarData, as: UTF8.self)
        #expect(sidecarText.contains("/World/Dishwasher/Door"))
        #expect(!sidecarText.contains("\\/World\\/"))
        let decoded = try SimReadyScultaCompiler.decodeSidecarJSON(sidecarData)
        #expect(decoded == bundle.sidecar)
        #expect(decoded.assetID == manifest.assetID)
        #expect(decoded.upAxis == .y)
        #expect(decoded.metersPerUnit == 1.0)
        #expect(decoded.partToPrim == [0: "/World/Dishwasher/Body", 1: "/World/Dishwasher/Door", 2: "/World/Dishwasher/Handle"])
        #expect(decoded.joints == manifest.joints)
        #expect(decoded.massesKg["/World/Dishwasher/Body"] == 42.0)
        #expect(decoded.massesKg["/World/Dishwasher/Door"] == 6.5)
        #expect(decoded.materials["/World/Dishwasher/Door"] == Self.doorMaterial)
        #expect(decoded.scaleFactorToMM == 1000.0)
    }
}

extension W42SimReadyScultaCompilerTests {
    @Test("Revolute dishwasher door shifts child and rigid handle across two poses while parent body and physics sidecar stay invariant")
    func twoPoseRevoluteDishwasherArticulation() throws {
        let manifest = Self.makeDishwasherManifest()
        let closedPose = SimReadyArticulationPose(jointValues: ["door_hinge": 0.0])
        let openPose = SimReadyArticulationPose(jointValues: ["door_hinge": Double.pi / 3.0])

        let closed = try SimReadyScultaCompiler.compile(manifest, pose: closedPose)
        let open = try SimReadyScultaCompiler.compile(manifest, pose: openPose)

        #expect(closed.sidecar.partToPrim == open.sidecar.partToPrim)
        #expect(closed.program.parts.map(\.id) == ["part0", "part1", "part2"])
        #expect(open.program.parts.map(\.id) == ["part0", "part1", "part2"])

        let closedPlan = try ScultaScene.parse(closed.scultaJSON)
        let openPlan = try ScultaScene.parse(open.scultaJSON)
        #expect(openPlan.parts[0].center == closedPlan.parts[0].center)
        #expect(closedPlan.parts[0].center == SIMD3(0, 0, 425))
        #expect(closedPlan.parts[1].center == SIMD3(0, -325, 410))
        #expect(openPlan.parts[1].center == SIMD3(0, -637, 230))
        #expect(openPlan.parts[1].center != closedPlan.parts[1].center)
        #expect(openPlan.parts[2].center == SIMD3(0, -908, 340))
        #expect(openPlan.parts[2].center != closedPlan.parts[2].center)

        let openSidecar = try SimReadyScultaCompiler.decodeSidecarJSON(
            try SimReadyScultaCompiler.encodeSidecarJSON(open.sidecar)
        )
        #expect(openSidecar.joints == manifest.joints)
        #expect(openSidecar.massesKg == closed.sidecar.massesKg)
        #expect(openSidecar.materials == closed.sidecar.materials)
        #expect(openSidecar.pose == openPose)
    }

    @Test("Prismatic drawer slides 250 mm along axis across two poses while cabinet body and sidecar physics stay fixed")
    func twoPosePrismaticDrawerArticulation() throws {
        let manifest = Self.makeDrawerManifest()
        let closedPose = SimReadyArticulationPose(jointValues: ["drawer_slide": 0.0])
        let openPose = SimReadyArticulationPose(jointValues: ["drawer_slide": 0.25])

        let closed = try SimReadyScultaCompiler.compile(manifest, pose: closedPose)
        let open = try SimReadyScultaCompiler.compile(manifest, pose: openPose)

        #expect(closed.sidecar.partToPrim == open.sidecar.partToPrim)
        #expect(closed.sidecar.partToPrim == [0: "/World/Cabinet/Carcass", 1: "/World/Cabinet/Drawer"])

        let closedPlan = try ScultaScene.parse(closed.scultaJSON)
        let openPlan = try ScultaScene.parse(open.scultaJSON)
        #expect(openPlan.parts[0].center == closedPlan.parts[0].center)
        #expect(closedPlan.parts[0].center == SIMD3(0, 0, 400))
        #expect(closedPlan.parts[1].center == SIMD3(0, -20, 650))
        #expect(openPlan.parts[1].center == SIMD3(0, -270, 650))

        let roundTripped = try SimReadyScultaCompiler.decodeSidecarJSON(
            try SimReadyScultaCompiler.encodeSidecarJSON(open.sidecar)
        )
        #expect(roundTripped.joints == manifest.joints)
        #expect(roundTripped.metersPerUnit == 0.01)
        #expect(roundTripped.massesKg == ["/World/Cabinet/Carcass": 28.0, "/World/Cabinet/Drawer": 4.2])
        #expect(roundTripped.materials["/World/Cabinet/Carcass"] == Self.woodMaterial)
        #expect(roundTripped.materials["/World/Cabinet/Drawer"] == Self.doorMaterial)
        #expect(roundTripped.pose == openPose)
    }

    @Test("Y-up scenes normalize centers, axes, and extents to Z-up with deterministic part ordering")
    func yUpNormalizationToZUp() throws {
        let base = SimReadyPrimNode(
            primPath: "/World/Rig/Base", partIndex: 0, primitiveHint: .box,
            sizeMeters: SIMD3(0.40, 0.80, 0.20), centerMeters: SIMD3(0.10, 0.50, 0.30)
        )
        let slider = SimReadyPrimNode(
            primPath: "/World/Rig/Slider", partIndex: 1, primitiveHint: .ellipsoid,
            sizeMeters: SIMD3(0.10, 0.20, 0.30), centerMeters: SIMD3(0.10, 0.50, 0.30)
        )
        let rail = SimReadyJointSpec(
            id: "z_rail", kind: .prismatic,
            parentPrimPath: "/World/Rig/Base", childPrimPath: "/World/Rig/Slider",
            axis: SIMD3(0.0, 0.0, 2.0), localAnchor: .zero
        ).withLimits(lower: 0.0, upper: 0.5)
        let yUpManifest = SimReadySceneManifest(
            assetID: "yup_rig", upAxis: .y, metersPerUnit: 1.0,
            parts: [slider, base], joints: [rail], sourceFileBytes: [:]
        )

        let moved = try SimReadyScultaCompiler.compile(
            yUpManifest,
            pose: SimReadyArticulationPose(jointValues: ["z_rail": 0.15])
        )
        let plan = try ScultaScene.parse(moved.scultaJSON)
        #expect(plan.parts[0].size == SIMD3(400, 200, 800))
        #expect(plan.parts[0].center == SIMD3(100, -300, 500))
        #expect(plan.parts[1].size == SIMD3(100, 300, 200))
        #expect(plan.parts[1].center == SIMD3(100, -450, 500))
        #expect(moved.sidecar.upAxis == .y)
    }

    @Test("Oversized meters assemblies ground to z >= 0 and uniformly scale into Sculta mm bounds")
    func groundingAndUniformFitScaling() throws {
        let tallWardrobe = SimReadySceneManifest(
            assetID: "tall_wardrobe", upAxis: .z, metersPerUnit: 1.0,
            parts: [
                SimReadyPrimNode(
                    primPath: "/World/Wardrobe", partIndex: 0, primitiveHint: .box,
                    sizeMeters: SIMD3(1.0, 0.6, 2.0), centerMeters: SIMD3(0.0, 0.0, 0.0)
                ),
            ],
            joints: [], sourceFileBytes: [:]
        )
        let scaled = try SimReadyScultaCompiler.compile(tallWardrobe)
        let scaledPlan = try ScultaScene.parse(scaled.scultaJSON)
        #expect(abs(scaled.sidecar.scaleFactorToMM - 500.0) < 1e-12)
        #expect(scaledPlan.parts[0].size == SIMD3(500, 300, 1000))
        #expect(scaledPlan.parts[0].center == SIMD3(0, 0, 500))
    }
}

extension W42SimReadyScultaCompilerTests {
    static func makeCubeNode(_ primPath: String, index: Int, x: Double = 0.0) -> SimReadyPrimNode {
        SimReadyPrimNode(
            primPath: primPath, partIndex: index, primitiveHint: .box,
            sizeMeters: SIMD3(0.2, 0.2, 0.2), centerMeters: SIMD3(x, 0.0, 0.1)
        )
    }

    @Test("Validator rejects cyclic joint graphs and self-loops before flattening")
    func rejectsCyclicJointGraphs() {
        let a = Self.makeCubeNode("/World/A", index: 0)
        let b = Self.makeCubeNode("/World/B", index: 1, x: 0.3)
        let ab = SimReadyJointSpec(id: "ab", kind: .revolute, parentPrimPath: "/World/A", childPrimPath: "/World/B", axis: SIMD3(0, 0, 1), localAnchor: .zero)
        let ba = SimReadyJointSpec(id: "ba", kind: .revolute, parentPrimPath: "/World/B", childPrimPath: "/World/A", axis: SIMD3(0, 0, 1), localAnchor: .zero)
        let aa = SimReadyJointSpec(id: "aa", kind: .revolute, parentPrimPath: "/World/A", childPrimPath: "/World/A", axis: SIMD3(0, 0, 1), localAnchor: .zero)

        let cyclic = SimReadySceneManifest(assetID: "cyclic", upAxis: .z, metersPerUnit: 1.0, parts: [a, b], joints: [ab, ba], sourceFileBytes: [:])
        let selfLoop = SimReadySceneManifest(assetID: "self_loop", upAxis: .z, metersPerUnit: 1.0, parts: [a], joints: [aa], sourceFileBytes: [:])
        #expect(throws: BasaltError.self) { try SimReadyScultaCompiler.compile(cyclic) }
        #expect(throws: BasaltError.self) { try SimReadyScultaCompiler.validateArticulatedScene(selfLoop) }
    }

    @Test("Validator rejects missing parent or child prims and duplicate child joints before flattening")
    func rejectsMissingPrimReferences() {
        let a = Self.makeCubeNode("/World/A", index: 0)
        let b = Self.makeCubeNode("/World/B", index: 1, x: 0.3)
        let c = Self.makeCubeNode("/World/C", index: 2, x: 0.6)
        let cases: [SimReadySceneManifest] = [
            SimReadySceneManifest(
                assetID: "missing_child", upAxis: .z, metersPerUnit: 1.0, parts: [a],
                joints: [SimReadyJointSpec(id: "ghost", kind: .prismatic, parentPrimPath: "/World/A", childPrimPath: "/World/Ghost", axis: SIMD3(1, 0, 0), localAnchor: .zero)],
                sourceFileBytes: [:]
            ),
            SimReadySceneManifest(
                assetID: "missing_parent", upAxis: .z, metersPerUnit: 1.0, parts: [a],
                joints: [SimReadyJointSpec(id: "orphan", kind: .prismatic, parentPrimPath: "/World/Missing", childPrimPath: "/World/A", axis: SIMD3(1, 0, 0), localAnchor: .zero)],
                sourceFileBytes: [:]
            ),
            SimReadySceneManifest(
                assetID: "dual_parent", upAxis: .z, metersPerUnit: 1.0, parts: [a, b, c],
                joints: [
                    SimReadyJointSpec(id: "ac", kind: .fixed, parentPrimPath: "/World/A", childPrimPath: "/World/C", axis: .zero, localAnchor: .zero),
                    SimReadyJointSpec(id: "bc", kind: .fixed, parentPrimPath: "/World/B", childPrimPath: "/World/C", axis: .zero, localAnchor: .zero),
                ],
                sourceFileBytes: [:]
            ),
        ]
        for manifest in cases {
            #expect(throws: BasaltError.self) { try SimReadyScultaCompiler.validateArticulatedScene(manifest) }
        }
    }

    @Test("Validator rejects out-of-limit poses, non-finite values, unknown joints, and fixed joint actuation")
    func rejectsInvalidPoses() {
        let dishwasher = Self.makeDishwasherManifest()
        let drawer = Self.makeDrawerManifest()
        let invalidDishwasherPoses: [SimReadyArticulationPose] = [
            SimReadyArticulationPose(jointValues: ["door_hinge": -0.01]),
            SimReadyArticulationPose(jointValues: ["door_hinge": Double.pi]),
            SimReadyArticulationPose(jointValues: ["door_hinge": .nan]),
            SimReadyArticulationPose(jointValues: ["door_hinge": .infinity]),
            SimReadyArticulationPose(jointValues: ["unknown_joint": 0.1]),
            SimReadyArticulationPose(jointValues: ["handle_mount": 0.05]),
        ]
        for pose in invalidDishwasherPoses {
            #expect(throws: BasaltError.self) { try SimReadyScultaCompiler.compile(dishwasher, pose: pose) }
        }
        #expect(throws: BasaltError.self) {
            try SimReadyScultaCompiler.validateArticulatedScene(drawer, pose: SimReadyArticulationPose(jointValues: ["drawer_slide": 0.45]))
        }
        #expect(throws: BasaltError.self) {
            try SimReadyScultaCompiler.validateArticulatedScene(drawer, pose: SimReadyArticulationPose(jointValues: ["drawer_slide": -0.05]))
        }
    }
}

extension W42SimReadyScultaCompilerTests {
    @Test("Validator refuses empty and oversized part counts over 32")
    func rejectsPartCountBounds() {
        let emptyManifest = SimReadySceneManifest(assetID: "empty_scene", upAxis: .z, metersPerUnit: 1.0, parts: [], joints: [], sourceFileBytes: [:])
        #expect(throws: BasaltError.self) { try SimReadyScultaCompiler.validateArticulatedScene(emptyManifest) }

        var thirtyThreeParts: [SimReadyPrimNode] = []
        for idx in 0..<33 {
            thirtyThreeParts.append(Self.makeCubeNode("/World/Part\(idx)", index: idx, x: Double(idx) * 0.1))
        }
        let oversized = SimReadySceneManifest(assetID: "too_many_parts", upAxis: .z, metersPerUnit: 1.0, parts: thirtyThreeParts, joints: [], sourceFileBytes: [:])
        #expect(throws: BasaltError.self) { try SimReadyScultaCompiler.compile(oversized) }
    }

    @Test("Validator rejects zero joint axes, non-positive scale, duplicate indices, inverted limits, and malformed sidecar JSON")
    func rejectsInvalidMetadataAndMalformedSidecar() {
        let p0 = Self.makeCubeNode("/World/P0", index: 0)
        let p1 = Self.makeCubeNode("/World/P1", index: 1, x: 0.2)
        let badAxis = SimReadyJointSpec(id: "bad_axis", kind: .revolute, parentPrimPath: p0.primPath, childPrimPath: p1.primPath, axis: .zero, localAnchor: .zero)
        let badLim = SimReadyJointSpec(id: "bad_lim", kind: .prismatic, parentPrimPath: p0.primPath, childPrimPath: p1.primPath, axis: SIMD3(1, 0, 0), localAnchor: .zero).withLimits(lower: 0.5, upper: 0.1)
        let badManifests: [SimReadySceneManifest] = [
            SimReadySceneManifest(assetID: "zero_axis", upAxis: .z, metersPerUnit: 1.0, parts: [p0, p1], joints: [badAxis], sourceFileBytes: [:]),
            SimReadySceneManifest(assetID: "bad_unit", upAxis: .z, metersPerUnit: 0.0, parts: [p0], joints: [], sourceFileBytes: [:]),
            SimReadySceneManifest(assetID: "dup_index", upAxis: .z, metersPerUnit: 1.0, parts: [p0, Self.makeCubeNode("/World/Other", index: 0, x: 0.2)], joints: [], sourceFileBytes: [:]),
            SimReadySceneManifest(assetID: "inverted_limits", upAxis: .z, metersPerUnit: 1.0, parts: [p0, p1], joints: [badLim], sourceFileBytes: [:]),
        ]
        for manifest in badManifests {
            #expect(throws: BasaltError.self) { try SimReadyScultaCompiler.validateArticulatedScene(manifest) }
        }
        #expect(throws: BasaltError.self) { try SimReadyScultaCompiler.decodeSidecarJSON(Data("not-json".utf8)) }
    }
}
