import Foundation
import Testing
@testable import BasaltCore

@Suite("PHOTON Turbo run manifest validation (#1351)")
struct PHOTONTurboRunManifest1351Tests {
    private struct ManifestJSONSpec {
        var schemaVersion: Int = 1
        var stage: String = "stage3_rho1_decode"
        var globalStep: Int = 6
        var ceLoss: String = "4.82"
        var syncURI: String = "\"file:///tmp/diloco_sync\""
        var executionMode: String = "synthetic"
        var synthetic: Bool = true
        var fp8Backend: String = "disabled"
    }

    private static func makeValidJSON(_ spec: ManifestJSONSpec = .init()) -> Data {
        let json = """
        {
          "schema_version": \(spec.schemaVersion),
          "run_id": "test-turbo-1351",
          "role": "trainer",
          "execution_mode": "\(spec.executionMode)",
          "synthetic": \(spec.synthetic),
          "stage": "\(spec.stage)",
          "completed_stages": ["stage1_codec_warmup", "stage2_latent_jepa", "stage3_rho1_decode"],
          "global_step": \(spec.globalStep),
          "diloco_inner_steps": 2,
          "diloco_sync_count": 3,
          "diloco_sync_uri": \(spec.syncURI),
          "fp8_requested": true,
          "fp8_backend": "\(spec.fp8Backend)",
          "loss_backend": "python_reference",
          "ce_loss": \(spec.ceLoss),
          "kl_loss": 0.41,
          "jepa_loss": 0.02,
          "total_loss": 5.23,
          "rho1_keep_fraction": 0.5,
          "boundary_protected": true,
          "softcap": 30.0,
          "top_k": 64,
          "parity_max_abs_diff": 0.00012,
          "heartbeat_step": 6,
          "timestamp_utc": "2026-12-24T10:37:59Z"
        }
        """
        return Data(json.utf8)
    }

    private static func decodeManifest(_ data: Data) throws -> PHOTONTurboRunManifest {
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(
            positiveInfinity: "Infinity",
            negativeInfinity: "-Infinity",
            nan: "NaN"
        )
        return try decoder.decode(PHOTONTurboRunManifest.self, from: data)
    }

    @Test("Decodes and validates Python-format trainer manifest JSON cleanly")
    func decodesAndValidatesValidManifest() throws {
        let manifest = try Self.decodeManifest(Self.makeValidJSON()).validated()
        #expect(manifest.schemaVersion == 1)
        #expect(manifest.runID == "test-turbo-1351")
        #expect(manifest.role == .trainer)
        #expect(manifest.stage == .stage3Rho1Decode)
        #expect(manifest.completedStages == [.stage1CodecWarmup, .stage2LatentJEPA, .stage3Rho1Decode])
        #expect(manifest.dilocoSyncCount == 3)
        #expect(manifest.fp8Backend == .disabled)
        #expect(manifest.executionMode == .synthetic)
        #expect(manifest.synthetic)
        #expect(manifest.lossBackend == .pythonReference)
        #expect(manifest.boundaryProtected)
        #expect(manifest.topK == 64)
    }

    @Test("Accepts sidecar manifest with null sync URI and null parity metric")
    func decodesAndValidatesSidecarManifest() throws {
        let json = """
        {
          "schema_version": 1,
          "run_id": "test-sidecar-1351",
          "role": "teacher-eval-worker",
          "execution_mode": "production",
          "synthetic": false,
          "stage": "stage0_teacher_cache",
          "completed_stages": ["stage0_teacher_cache"],
          "global_step": 2,
          "diloco_inner_steps": 50,
          "diloco_sync_count": 0,
          "diloco_sync_uri": null,
          "fp8_requested": false,
          "fp8_backend": "disabled",
          "loss_backend": "triton_tiled",
          "ce_loss": 2.1,
          "kl_loss": 0.0,
          "jepa_loss": 0.0,
          "total_loss": 2.1,
          "rho1_keep_fraction": 0.0,
          "boundary_protected": false,
          "softcap": 30.0,
          "top_k": 64,
          "parity_max_abs_diff": null,
          "heartbeat_step": 2,
          "timestamp_utc": "2026-12-24T10:37:59Z"
        }
        """
        let manifest = try Self.decodeManifest(Data(json.utf8)).validated()
        #expect(manifest.role == .teacherEvalWorker)
        #expect(manifest.dilocoSyncURI == nil)
        #expect(manifest.parityMaxAbsDiff == nil)
        #expect(manifest.lossBackend == .tritonTiled)
    }

    @Test("Rejects schema mismatch, negative steps, non-finite losses, and unknown stage")
    func rejectsInvalidManifestFields() throws {
        let badSchema = try Self.decodeManifest(Self.makeValidJSON(.init(schemaVersion: 2)))
        #expect(throws: BasaltError.self) {
            try badSchema.validated()
        }

        let negativeStep = try Self.decodeManifest(Self.makeValidJSON(.init(globalStep: -1)))
        #expect(throws: BasaltError.self) {
            try negativeStep.validated()
        }

        let nanLoss = try Self.decodeManifest(Self.makeValidJSON(.init(ceLoss: "\"NaN\"")))
        #expect(throws: BasaltError.self) {
            try nanLoss.validated()
        }

        let infLoss = try Self.decodeManifest(Self.makeValidJSON(.init(ceLoss: "\"Infinity\"")))
        #expect(throws: BasaltError.self) {
            try infLoss.validated()
        }

        #expect(throws: (any Error).self) {
            try Self.decodeManifest(Self.makeValidJSON(.init(stage: "stage9_unknown")))
        }

        #expect(throws: BasaltError.self) {
            try Self.decodeManifest(Self.makeValidJSON(.init(executionMode: "production", synthetic: true))).validated()
        }
        #expect(throws: BasaltError.self) {
            try Self.decodeManifest(Self.makeValidJSON(.init(executionMode: "synthetic", synthetic: true, fp8Backend: "transformer_engine"))).validated()
        }
        #expect(throws: BasaltError.self) {
            try Self.decodeManifest(Self.makeValidJSON(.init(syncURI: "\"https://sync.example.com/v1\"", executionMode: "synthetic", synthetic: true))).validated()
        }

        let mutations: [(String, Any)] = [
            ("run_id", " "),
            ("timestamp_utc", ""),
            ("top_k", 0),
            ("rho1_keep_fraction", 1.5),
            ("softcap", -1.0),
            ("parity_max_abs_diff", -0.1),
            ("diloco_inner_steps", -1),
        ]
        for (key, value) in mutations {
            var obj = try #require(JSONSerialization.jsonObject(with: Self.makeValidJSON()) as? [String: Any])
            obj[key] = value
            let data = try JSONSerialization.data(withJSONObject: obj)
            let manifest = try Self.decodeManifest(data)
            #expect(throws: BasaltError.self) {
                try manifest.validated()
            }
        }
    }

    @Test(
        "Allows only file, https, and loopback http sync URIs",
        arguments: [
            "file:///tmp/diloco_sync",
            "https://sync.example.com/v1",
            "http://127.0.0.1:8080/sync",
            "http://localhost:9000/sync",
            "http://[::1]:9000/sync",
        ]
    )
    func acceptsSafeSyncURIs(uri: String) throws {
        try PHOTONTurboRunManifest.validateSyncURI(uri)
    }

    @Test(
        "Rejects unsafe or malformed DiLoCo sync URIs",
        arguments: [
            "",
            "ftp://example.com/sync",
            "s3://bucket/prefix",
            "http://example.com/sync",
            "http://localhost.evil.com/sync",
            "file://remote-host/tmp/sync",
            "file:relative/path",
            "file:///tmp/../etc/passwd",
            "https://user:pass@example.com/sync",
            "http://localhost@evil.com/sync",
            "https://example.com/sync?redirect=1",
            "https://example.com/sync#frag",
            "https://example.com/a\\b",
            "https://example.com/a b",
        ]
    )
    func rejectsUnsafeSyncURIs(uri: String) throws {
        let quoted = String(decoding: try JSONEncoder().encode(uri), as: UTF8.self)
        let manifest = try Self.decodeManifest(Self.makeValidJSON(.init(syncURI: quoted)))
        #expect(throws: BasaltError.self) {
            try manifest.validated()
        }
    }
}
