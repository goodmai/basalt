import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("W49WorldCutsceneAndL10nTests")
struct W49WorldCutsceneAndL10nTests {
    static let sampleBaseUSDA = """
    #usda 1.0
    (
        upAxis = "Y"
        metersPerUnit = 1.0
    )
    def Xform "World" {
        def Cube "Crate" (
            customData = {
                string "semantic:class" = "industrial_crate"
            }
        ) {
            double size = 0.6
            double3 xformOp:translate = (0.0, 0.3, 0.0)
        }
    }
    """

    static let samplePhysicsUSDA = """
    #usda 1.0
    over "World" {
        over "Crate" {
            float physics:mass = 14.5
            float physics:staticFriction = 0.58
            float physics:dynamicFriction = 0.42
            float physics:restitution = 0.08
        }
    }
    """

    static func makeApp(allowedRoots: [URL]) -> Application<RouterResponder<BasicRequestContext>> {
        let router = Router(context: BasicRequestContext.self)
        WorldAndCutsceneController(allowedRoots: allowedRoots).add(to: router.group("/v1"))
        return Application(router: router)
    }

    static func makeTempDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("w49-world-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func makeLumaFrames(width: Int, height: Int, frameCount: Int, roiDelta: Double) -> [[Double]] {
        let halfY = height / 2
        return (0 ..< frameCount).map { frameIdx in
            var pixels = [Double](repeating: 0.2, count: width * height)
            for y in 0 ..< height {
                let delta = y >= halfY ? roiDelta : 0.0
                let value = 0.2 + Double(frameIdx) * delta
                for x in 0 ..< width { pixels[y * width + x] = value }
            }
            return pixels
        }
    }

    @Test("POST /v1/world/simready/inspect validates contained OpenUSD paths, inline USDA, and manifests into Sculta summaries")
    func simReadyInspectValidPathsInlineAndManifest() async throws {
        let rootDir = try Self.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: rootDir) }
        let baseURL = rootDir.appendingPathComponent("crate.usda")
        let physURL = rootDir.appendingPathComponent("crate_physics.usda")
        let metaURL = rootDir.appendingPathComponent("crate_meta.json")
        try Data(Self.sampleBaseUSDA.utf8).write(to: baseURL)
        try Data(Self.samplePhysicsUSDA.utf8).write(to: physURL)
        try Data(#"{"semantic:class":"industrial_crate","wikidata":"Q12345"}"#.utf8).write(to: metaURL)

        let app = Self.makeApp(allowedRoots: [rootDir])
        let headers: HTTPFields = [.contentType: "application/json"]

        try await app.test(.router) { client in
            var pathReq = SimReadyInspectRequest()
            pathReq.assetID = "simready_crate_disk"
            pathReq.baseUSDAPath = baseURL.path
            pathReq.physicsUSDAPath = physURL.path
            pathReq.metadataJSONPath = metaURL.path
            let pathBytes = try JSONEncoder().encode(pathReq)
            try await client.execute(uri: "/v1/world/simready/inspect", method: .post, headers: headers, body: ByteBuffer(bytes: pathBytes)) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(SimReadyInspectResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.assetID == "simready_crate_disk" && body.inputMode == .path)
                #expect(body.upAxis == .y && body.partCount == 1 && body.jointCount == 0)
                #expect(Swift.abs(body.totalMassKg - 14.5) < 1e-9)
                #expect(body.scultaSource.contains("units(\"mm\")"))
                #expect(body.scultaJSONBytes > 0 && body.partToPrim["0"] == "/World/Crate")
            }

            var inlineReq = SimReadyInspectRequest()
            inlineReq.assetID = "simready_crate_inline"
            inlineReq.baseUSDA = Self.sampleBaseUSDA
            let inlineBytes = try JSONEncoder().encode(inlineReq)
            try await client.execute(uri: "/v1/world/simready/inspect", method: .post, headers: headers, body: ByteBuffer(bytes: inlineBytes)) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(SimReadyInspectResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.assetID == "simready_crate_inline" && body.inputMode == .inline && body.partCount == 1)
            }

            let manifest = try SimReadyUSDAParser.parse(
                assetID: "simready_crate_manifest",
                baseUSDA: Self.sampleBaseUSDA,
                physicsUSDA: Self.samplePhysicsUSDA,
                newtonUSDA: nil,
                metadataJSON: nil
            )
            var manifestReq = SimReadyInspectRequest()
            manifestReq.manifest = manifest
            let manifestBytes = try JSONEncoder().encode(manifestReq)
            try await client.execute(uri: "/v1/world/simready/inspect", method: .post, headers: headers, body: ByteBuffer(bytes: manifestBytes)) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(SimReadyInspectResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.assetID == "simready_crate_manifest" && body.inputMode == .manifest)
            }
        }
    }

    @Test("POST /v1/world/simready/inspect fails closed on path escape, symlink, FIFO, empty allowlist, malformed JSON, and oversized body")
    func simReadyInspectFailClosedContainmentAndMalformedRejections() async throws {
        let allowedDir = try Self.makeTempDirectory()
        let outsideDir = try Self.makeTempDirectory()
        defer {
            try? FileManager.default.removeItem(at: allowedDir)
            try? FileManager.default.removeItem(at: outsideDir)
        }
        let secretURL = outsideDir.appendingPathComponent("outside.usda")
        try Data(Self.sampleBaseUSDA.utf8).write(to: secretURL)
        let escapeLink = allowedDir.appendingPathComponent("escape.usda")
        try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: secretURL)
        let fifoURL = allowedDir.appendingPathComponent("pipe.usda")
        #expect(Darwin.mkfifo(fifoURL.path, S_IRUSR | S_IWUSR) == 0)

        let app = Self.makeApp(allowedRoots: [allowedDir])
        let emptyRootApp = Self.makeApp(allowedRoots: [])
        let headers: HTTPFields = [.contentType: "application/json"]
        let traversalPath = "\(allowedDir.path)/../\(outsideDir.lastPathComponent)/outside.usda"

        try await app.test(.router) { client in
            for badPath in [secretURL.path, escapeLink.path, traversalPath, fifoURL.path] {
                var req = SimReadyInspectRequest()
                req.assetID = "escape_test"
                req.baseUSDAPath = badPath
                let bytes = try JSONEncoder().encode(req)
                try await client.execute(uri: "/v1/world/simready/inspect", method: .post, headers: headers, body: ByteBuffer(bytes: bytes)) { res in
                    #expect(res.status == .badRequest, "Expected 400 for unsafe path \(badPath)")
                }
            }
            let malformed = ByteBuffer(string: #"{"asset_id": "bad", "base_usda":"#)
            try await client.execute(uri: "/v1/world/simready/inspect", method: .post, headers: headers, body: malformed) { res in
                #expect(res.status == .badRequest)
            }
            let dupKeys = ByteBuffer(string: #"{"asset_id":"a","asset_id":"b","base_usda":"# + "\"#usda 1.0\"}")
            try await client.execute(uri: "/v1/world/simready/inspect", method: .post, headers: headers, body: dupKeys) { res in
                #expect(res.status == .badRequest)
            }
            let oversized = ByteBuffer(repeating: UInt8(ascii: " "), count: WorldAndCutsceneController.bodyLimit + 32)
            try await client.execute(uri: "/v1/world/simready/inspect", method: .post, headers: headers, body: oversized) { res in
                #expect(res.status == .contentTooLarge)
            }
        }

        let validInside = allowedDir.appendingPathComponent("inside.usda")
        try Data(Self.sampleBaseUSDA.utf8).write(to: validInside)
        try await emptyRootApp.test(.router) { client in
            var req = SimReadyInspectRequest()
            req.assetID = "empty_roots"
            req.baseUSDAPath = validInside.path
            let bytes = try JSONEncoder().encode(req)
            try await client.execute(uri: "/v1/world/simready/inspect", method: .post, headers: headers, body: ByteBuffer(bytes: bytes)) { res in
                #expect(res.status == .badRequest)
            }
        }
    }
}

extension W49WorldCutsceneAndL10nTests {
    @Test("POST /v1/world/jepa/step executes deterministic continuous, discrete, and candidate-ranked policy steps with SelectiveDecodingGate")
    func jepaStepDeterministicPolicyEvaluation() async throws {
        let app = Self.makeApp(allowedRoots: [])
        let headers: HTTPFields = [.contentType: "application/json"]

        try await app.test(.router) { client in
            let reqA = WorldJEPAStepRequest(currentLatent: [0.5, -0.25, 0.75, 0.1]) {
                $0.previousLatent = [0.5, -0.25, 0.75, 0.1]
                $0.action = [2.5, -2.5]
                $0.actionMode = .continuous
                $0.actionBound = 1.0
                $0.stepScale = 0.3
                $0.emaMomentum = 0.9
            }
            let bytesA = try JSONEncoder().encode(reqA)
            var firstPredicted: [Double] = []
            try await client.execute(uri: "/v1/world/jepa/step", method: .post, headers: headers, body: ByteBuffer(bytes: bytesA)) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(WorldJEPAStepResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.selectedActionIndex == 0 && body.projectedAction == [1.0, -1.0])
                #expect(body.latentDim == 4 && body.actionDim == 2 && body.actionMode == .continuous)
                #expect(body.predictedLatent.allSatisfy { $0.isFinite } && body.emaLatent?.count == 4)
                #expect(body.selectiveDecoding.shouldDecode)
                firstPredicted = body.predictedLatent
            }
            try await client.execute(uri: "/v1/world/jepa/step", method: .post, headers: headers, body: ByteBuffer(bytes: bytesA)) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(WorldJEPAStepResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.predictedLatent == firstPredicted)
            }

            let discreteReq = WorldJEPAStepRequest(currentLatent: [0.5, -0.25, 0.75, 0.1]) {
                $0.goalLatent = firstPredicted
                $0.candidateActions = [[0.0, 0.0], [1.0, -1.0], [1.0, -1.0]]
                $0.actionMode = .continuous
                $0.stepScale = 0.3
            }
            let discreteBytes = try JSONEncoder().encode(discreteReq)
            try await client.execute(uri: "/v1/world/jepa/step", method: .post, headers: headers, body: ByteBuffer(bytes: discreteBytes)) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(WorldJEPAStepResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.selectedActionIndex == 1)
                #expect(body.candidateEnergies.count == 3)
                #expect((body.selectedEnergy ?? 1.0) < 1e-12)
                #expect((body.smoothL1ToGoal ?? 1.0) < 1e-12)
            }

            let simplexReq = WorldJEPAStepRequest(currentLatent: [0.2, 0.4, -0.1]) {
                $0.action = [1.0, 2.0, 0.0]
                $0.actionMode = .discrete
            }
            let simplexBytes = try JSONEncoder().encode(simplexReq)
            try await client.execute(uri: "/v1/world/jepa/step", method: .post, headers: headers, body: ByteBuffer(bytes: simplexBytes)) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(WorldJEPAStepResponse.self, from: Data(res.body.readableBytesView))
                let sum = body.projectedAction.reduce(0.0, +)
                #expect(Swift.abs(sum - 1.0) < 1e-12 && body.projectedAction.allSatisfy { $0 > 0.0 })
            }
        }
    }

    @Test("POST /v1/world/jepa/step rejects malformed JSON, empty latents, dimension mismatch, and invalid hyperparameters")
    func jepaStepValidationRejections() async throws {
        let app = Self.makeApp(allowedRoots: [])
        let headers: HTTPFields = [.contentType: "application/json"]
        let invalidPayloads: [String] = [
            #"{not-json"#,
            #"{"current_latent":[],"action":[0.5]}"#,
            #"{"current_latent":[0.1,0.2]}"#,
            #"{"current_latent":[0.1,0.2],"action":[0.5],"candidate_actions":[[0.5]]}"#,
            #"{"current_latent":[0.1,0.2],"previous_latent":[0.1],"action":[0.5]}"#,
            #"{"current_latent":[0.1,0.2],"candidate_actions":[[0.1],[0.2]]}"#,
            #"{"current_latent":[0.1,0.2],"action":[0.5],"step_scale":0.0}"#,
            #"{"current_latent":[0.1,0.2],"action":[0.5],"ema_momentum":1.5}"#,
        ]
        try await app.test(.router) { client in
            for raw in invalidPayloads {
                try await client.execute(uri: "/v1/world/jepa/step", method: .post, headers: headers, body: ByteBuffer(string: raw)) { res in
                    #expect(res.status == .badRequest, "Expected 400 for payload \(raw)")
                }
            }
        }
    }
}

extension W49WorldCutsceneAndL10nTests {
    @Test("POST /v1/video/cutscene/gate evaluates ROI ocean_MAE frames, retry seed schedule, and 5K->1080p mastering plan")
    func cutsceneGateAcceptAndRetryPaths() async throws {
        let app = Self.makeApp(allowedRoots: [])
        let headers: HTTPFields = [.contentType: "application/json"]
        let oceanROI = CutsceneNormalizedRect(x: 0.0, y: 0.5, width: 1.0, height: 0.5)
        let policy = CutsceneMotionGatePolicy(minMAE: 0.012, maxMAE: 0.18, roi: oceanROI, maxRetries: 2, seedStride: 1_009)

        try await app.test(.router) { client in
            let framesReq = CutsceneGateRequest {
                $0.baseSeed = 100
                $0.policy = policy
                $0.frames = Self.makeLumaFrames(width: 8, height: 6, frameCount: 4, roiDelta: 0.06)
                $0.frameWidth = 8
                $0.frameHeight = 6
                $0.mastering = .ultraSharp4x1080p
            }
            let framesBytes = try JSONEncoder().encode(framesReq)
            try await client.execute(uri: "/v1/video/cutscene/gate", method: .post, headers: headers, body: ByteBuffer(bytes: framesBytes)) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(CutsceneGateResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.decision == .accept && body.accepted && body.masteringFullCoverage)
                let plan = try #require(body.masteringPlan)
                #expect(plan.upscaledDimensions == VideoDimensions(width: 5_120, height: 2_880))
                #expect(plan.targetDimensions == VideoDimensions(width: 1_920, height: 1_080))
                #expect(plan.tiles.count == 4 && plan.ffmpegCodecArguments.first == "-nostdin")
            }

            let retryReq = CutsceneGateRequest {
                $0.baseSeed = 100
                $0.policy = policy
                $0.oceanMAESamples = [0.002]
            }
            try await client.execute(uri: "/v1/video/cutscene/gate", method: .post, headers: headers, body: ByteBuffer(bytes: try JSONEncoder().encode(retryReq))) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(CutsceneGateResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.decision == .retry && !body.accepted && body.masteringPlan == nil)
                #expect(body.nextAttempt == 1 && body.nextSeed == 1_109 && body.remainingRetries == 2)
            }
        }
    }

    @Test("POST /v1/video/cutscene/gate fails closed on exhausted out-of-range MAE, negative MAE, invalid policy/mastering, and malformed JSON")
    func cutsceneGateExhaustedAndInvalidRejections() async throws {
        let app = Self.makeApp(allowedRoots: [])
        let headers: HTTPFields = [.contentType: "application/json"]
        let policy = CutsceneMotionGatePolicy(minMAE: 0.012, maxMAE: 0.18, maxRetries: 2, seedStride: 1_009)

        try await app.test(.router) { client in
            let exhaustedReq = CutsceneGateRequest {
                $0.baseSeed = 100
                $0.policy = policy
                $0.oceanMAESamples = [0.001, 0.35, 0.42]
            }
            try await client.execute(uri: "/v1/video/cutscene/gate", method: .post, headers: headers, body: ByteBuffer(bytes: try JSONEncoder().encode(exhaustedReq))) { res in
                #expect(res.status == .ok)
                let body = try JSONDecoder().decode(CutsceneGateResponse.self, from: Data(res.body.readableBytesView))
                #expect(body.decision == .rejectExhausted && !body.accepted && body.masteringPlan == nil && !body.masteringFullCoverage)
                #expect(body.attempts.count == 3 && body.remainingRetries == 0)
            }

            let badSamplesReq = CutsceneGateRequest {
                $0.policy = policy
                $0.oceanMAESamples = [-0.05]
            }
            let oddTargetMaster = CutsceneGateRequest {
                $0.oceanMAESamples = [0.05]
                $0.mastering = CutsceneMasteringTileConfig(target: VideoDimensions(width: 1_921, height: 1_080))
            }
            let badPolicyReq = CutsceneGateRequest {
                $0.policy = CutsceneMotionGatePolicy(minMAE: 0.3, maxMAE: 0.1)
                $0.oceanMAESamples = [0.2]
            }
            for invalid in [badSamplesReq, oddTargetMaster, badPolicyReq] {
                let data = try JSONEncoder().encode(invalid)
                try await client.execute(uri: "/v1/video/cutscene/gate", method: .post, headers: headers, body: ByteBuffer(bytes: data)) { res in
                    #expect(res.status == .badRequest)
                }
            }
            try await client.execute(uri: "/v1/video/cutscene/gate", method: .post, headers: headers, body: ByteBuffer(string: "{bad-json")) { res in
                #expect(res.status == .badRequest)
            }
        }
    }
}

extension W49WorldCutsceneAndL10nTests {
    @Test("W49FeatureBadgeCatalog covers all six Wave 49 features with 100% internal EN/RU parity and Codable round-trip")
    func w49FeatureBadgeCatalogCompletenessAndParity() throws {
        try W49FeatureBadgeCatalog.verifyParity()
        let expectedIDs: [W49FeatureID] = [
            .caleCartridges,
            .microJevGuardrail,
            .m1fEpistemicSensor,
            .lastKVRetention,
            .prefillTailBridge,
            .monograph10ComposeV24,
        ]
        #expect(W49FeatureBadgeCatalog.features.map(\.feature) == expectedIDs)
        #expect(W49FeatureBadgeCatalog.allLocalizationKeys.count == 24)
        #expect(Set(W49FeatureBadgeCatalog.enStrings.keys) == Set(W49FeatureBadgeCatalog.ruStrings.keys))

        for feature in expectedIDs {
            let entry = W49FeatureBadgeCatalog.descriptor(for: feature)
            #expect(entry.id == feature.rawValue && !entry.symbolName.isEmpty && entry.memoryTier.nominalGB >= 16)
            for text in entry.localizedTexts {
                #expect(W49FeatureBadgeCatalog.localized(text.key, locale: .en) == text.en)
                #expect(W49FeatureBadgeCatalog.localized(text.key, locale: .ru) == text.ru)
                #expect(!text.en.isEmpty && !text.ru.isEmpty && text.en != text.ru)
                #expect(Self.containsCyrillic(text.ru))
            }
        }

        #expect(W49FeatureBadgeCatalog.resolve(identifier: "cale-cartridges")?.feature == .caleCartridges)
        #expect(W49FeatureBadgeCatalog.resolve(identifier: "micro_jev")?.feature == .microJevGuardrail)
        #expect(W49FeatureBadgeCatalog.resolve(identifier: "m1f")?.feature == .m1fEpistemicSensor)
        #expect(W49FeatureBadgeCatalog.resolve(identifier: "lastkv")?.feature == .lastKVRetention)
        #expect(W49FeatureBadgeCatalog.resolve(identifier: "prefill-tail")?.feature == .prefillTailBridge)
        #expect(W49FeatureBadgeCatalog.resolve(identifier: "compose-v2.4")?.feature == .monograph10ComposeV24)
        #expect(W49FeatureBadgeCatalog.resolve(identifier: "   ") == nil)
        #expect(W49FeatureBadgeCatalog.resolve(identifier: "org/unrelated-model") == nil)

        let encoded = try JSONEncoder().encode(W49FeatureBadgeCatalog.features)
        let decoded = try JSONDecoder().decode([W49FeatureBadgeDescriptor].self, from: encoded)
        #expect(decoded == W49FeatureBadgeCatalog.features)
    }

    @Test("Every W49FeatureBadgeCatalog key exists identically across EN and RU Localizable.strings with valid syntax and zero duplicates")
    func w49CatalogMatchesLocalizableStringsParity() throws {
        let enTable = try Self.loadStringsTable(locale: "en")
        let ruTable = try Self.loadStringsTable(locale: "ru")
        let enParsed = try Self.parseOrderedKeys(locale: "en")
        let ruParsed = try Self.parseOrderedKeys(locale: "ru")

        #expect(enParsed.invalidLines.isEmpty)
        #expect(ruParsed.invalidLines.isEmpty)
        #expect(enParsed.duplicates.isEmpty)
        #expect(ruParsed.duplicates.isEmpty)
        #expect(Set(enTable.keys) == Set(ruTable.keys))

        for entry in W49FeatureBadgeCatalog.features {
            for text in entry.localizedTexts {
                let enValue = try #require(enTable[text.key], "Missing EN Localizable.strings key: \(text.key)")
                let ruValue = try #require(ruTable[text.key], "Missing RU Localizable.strings key: \(text.key)")
                #expect(enValue == text.en)
                #expect(ruValue == text.ru)
                #expect(enValue != ruValue && Self.containsCyrillic(ruValue))
            }
        }
    }

    @Test("W49FeatureBadgeCatalog stays pure BasaltCore without MLX or BasaltInference imports")
    func w49CatalogRemainsPureValueCore() throws {
        let sourceURL = Self.repoRoot.appending(path: "Sources/BasaltCore/UI/W49FeatureBadgeCatalog.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)
        let imports = source
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { $0.hasPrefix("import ") }
        #expect(imports == ["import Foundation"])
    }

    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func stringsURL(locale: String) -> URL {
        repoRoot.appending(path: "Localization/\(locale).lproj/Localizable.strings")
    }

    private static func loadStringsTable(locale: String) throws -> [String: String] {
        try #require(NSDictionary(contentsOf: stringsURL(locale: locale)) as? [String: String])
    }

    private static func parseOrderedKeys(locale: String) throws -> (keys: [String], duplicates: [String], invalidLines: [Int]) {
        let raw = try String(contentsOf: stringsURL(locale: locale), encoding: .utf8)
        let regex = try NSRegularExpression(pattern: #"^"((?:[^"\\]|\\.)*)"\s*=\s*"(?:[^"\\]|\\.)*";$"#)
        var seen: Set<String> = []
        var keys: [String] = []
        var duplicates: [String] = []
        var invalidLines: [Int] = []
        for (idx, line) in raw.components(separatedBy: .newlines).enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            let range = NSRange(trimmed.startIndex..., in: trimmed)
            guard let match = regex.firstMatch(in: trimmed, range: range),
                  let keyRange = Range(match.range(at: 1), in: trimmed) else {
                invalidLines.append(idx + 1)
                continue
            }
            let key = String(trimmed[keyRange])
            keys.append(key)
            if !seen.insert(key).inserted { duplicates.append(key) }
        }
        return (keys, duplicates, invalidLines)
    }

    private static func containsCyrillic(_ value: String) -> Bool {
        value.unicodeScalars.contains { (0x0400 ... 0x04FF).contains($0.value) }
    }
}
