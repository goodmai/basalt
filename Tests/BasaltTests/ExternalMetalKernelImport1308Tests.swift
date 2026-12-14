import ArgumentParser
import Foundation
import Metal
import MLX
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private enum ExternalKernel1308Fixtures {
    static let rmsScaleSource = """
        uint row = threadgroup_position_in_grid.y;
        uint col = thread_position_in_threadgroup.x;
        uint cols = uint(x_shape[1]);
        float val = float(x[row * cols + col]);
        threadgroup float shared_sq[8];
        shared_sq[col] = val * val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_sq = 0.0f;
        for (uint i = 0; i < cols; ++i) {
            sum_sq += shared_sq[i];
        }
        float inv_rms = rsqrt(sum_sq / float(cols) + 1e-5f);
        y[row * cols + col] = val * inv_rms * float(weight[col]);
        """

    static let buggyRmsScaleSource = """
        uint row = threadgroup_position_in_grid.y;
        uint col = thread_position_in_threadgroup.x;
        uint cols = uint(x_shape[1]);
        float val = float(x[row * cols + col]);
        threadgroup float shared_sq[8];
        shared_sq[col] = val * val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_sq = 0.0f;
        for (uint i = 0; i < cols; ++i) {
            sum_sq += shared_sq[i];
        }
        float inv_rms = rsqrt(sum_sq / float(cols) + 1e-5f);
        y[row * cols + col] = val * inv_rms * float(weight[col]) * 2.5f;
        """

    static func makeManifest(
        kernelName: String = "x2m_rms_scale_f32",
        sourceRelativePath: String = "kernels/rms_scale.metal",
        sourceSHA256: String,
        tolerance: Double = 1e-4
    ) -> ExternalKernelBundleManifest {
        ExternalKernelBundleManifest(
            kernelName: kernelName,
            sourceRelativePath: sourceRelativePath,
            sourceSHA256: sourceSHA256,
            inputSpecs: [
                ExternalKernelTensorSpec(name: "x", dtype: .float32, shape: [2, 8]),
                ExternalKernelTensorSpec(name: "weight", dtype: .float32, shape: [8], isConstant: false),
            ],
            outputSpecs: [
                ExternalKernelTensorSpec(name: "y", dtype: .float32, shape: [2, 8]),
            ],
            dispatch: ExternalKernelDispatchSpec(
                grid: [8, 2, 1],
                threadgroup: [8, 1, 1],
                sharedMemoryBytes: 32,
                ensureRowContiguous: true
            )
        ).withMetadata(
            tolerance: tolerance,
            provenance: ExternalKernelProvenance(
                sourceISA: .tritonTTIR,
                sourceCommit: "feedface",
                transpilerVersion: "0.2.0",
                oracleMaxAbsError: 1e-6,
                dj12ConstantPtrTemplate: false,
                dj18FastMathSanitized: true
            )
        )
    }

    static func makeTempBundle(
        source: String = rmsScaleSource,
        sourceRelativePath: String = "kernels/rms_scale.metal",
        overrideSHA256: String? = nil,
        tolerance: Double = 1e-4
    ) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "basalt-ext-kernel-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let sourceURL = root.appending(path: sourceRelativePath)
        try FileManager.default.createDirectory(
            at: sourceURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data(source.utf8).write(to: sourceURL)
        let digest = overrideSHA256 ?? ExternalKernelBundleLoader.sha256Hex(of: source)
        let manifest = makeManifest(
            sourceRelativePath: sourceRelativePath,
            sourceSHA256: digest,
            tolerance: tolerance
        )
        let manifestData = try manifest.canonicalJSONData()
        try manifestData.write(to: root.appending(path: "manifest.json"))
        return root
    }
}

@Suite("External Metal Kernel Import, DJ-16 Loader & #228 Admission (#1308)")
struct ExternalMetalKernelImport1308Tests {
    @Test("Manifest round-trips canonical JSON and bridges to ExternalMetalKernelManifest")
    func manifestRoundTripAndBridge() throws {
        let digest = ExternalKernelBundleLoader.sha256Hex(of: ExternalKernel1308Fixtures.rmsScaleSource)
        let manifest = ExternalKernel1308Fixtures.makeManifest(sourceSHA256: digest)
        let encoded = try manifest.canonicalJSONData()
        let decoded = try ExternalKernelBundleManifest.decode(fromCanonicalJSON: encoded)
        #expect(decoded == manifest)

        let irManifest = manifest.toIRManifest(metalStandard: KernelLoweredTarget.metal32.rawValue, verified: true)
        #expect(irManifest.kernelName == manifest.kernelName)
        #expect(irManifest.verified)
        #expect(irManifest.matchesSourceDigest(Data(ExternalKernel1308Fixtures.rmsScaleSource.utf8)))
    }

    @Test("Loader succeeds on valid bundle and rejects tampered .metal SHA-256 digest")
    func loaderVerifiesAndRejectsTamper() throws {
        let bundleDir = try ExternalKernel1308Fixtures.makeTempBundle()
        defer { try? FileManager.default.removeItem(at: bundleDir) }

        let loaded = try ExternalKernelBundleLoader.load(from: bundleDir)
        #expect(loaded.manifest.kernelName == "x2m_rms_scale_f32")
        #expect(loaded.digestHex == loaded.manifest.sourceSHA256)

        let sourceFile = bundleDir.appending(path: "kernels/rms_scale.metal")
        try Data((ExternalKernel1308Fixtures.rmsScaleSource + "\n").utf8).write(to: sourceFile)

        #expect(throws: BasaltError.self) {
            _ = try ExternalKernelBundleLoader.load(from: bundleDir)
        }
    }

    @Test("DJ-16 loader rejects path traversal, leaf symlink escapes, and intermediate symlink directories")
    func dj16RejectsTraversalAndSymlinks() throws {
        let bundleDir = try ExternalKernel1308Fixtures.makeTempBundle()
        let outsideDir = FileManager.default.temporaryDirectory
            .appending(path: "basalt-ext-outside-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: bundleDir)
            try? FileManager.default.removeItem(at: outsideDir)
        }
        try FileManager.default.createDirectory(at: outsideDir, withIntermediateDirectories: true)
        let secretFile = outsideDir.appending(path: "secret.metal")
        try Data(ExternalKernel1308Fixtures.rmsScaleSource.utf8).write(to: secretFile)
        let digest = ExternalKernelBundleLoader.sha256Hex(of: ExternalKernel1308Fixtures.rmsScaleSource)

        let traversalManifest = ExternalKernel1308Fixtures.makeManifest(
            sourceRelativePath: "../secret.metal",
            sourceSHA256: digest
        )
        let traversalJSON = try JSONEncoder().encode(traversalManifest)
        try traversalJSON.write(to: bundleDir.appending(path: "manifest.json"))
        #expect(throws: BasaltError.self) {
            _ = try ExternalKernelBundleLoader.load(from: bundleDir)
        }

        let leafLinkRel = "kernels/escape_leaf.metal"
        try FileManager.default.createSymbolicLink(
            at: bundleDir.appending(path: leafLinkRel),
            withDestinationURL: secretFile
        )
        let leafManifest = ExternalKernel1308Fixtures.makeManifest(
            sourceRelativePath: leafLinkRel,
            sourceSHA256: digest
        )
        try leafManifest.canonicalJSONData().write(to: bundleDir.appending(path: "manifest.json"))
        #expect(throws: BasaltError.self) {
            _ = try ExternalKernelBundleLoader.load(from: bundleDir)
        }

        try FileManager.default.createSymbolicLink(
            at: bundleDir.appending(path: "linked_dir"),
            withDestinationURL: outsideDir
        )
        let dirManifest = ExternalKernel1308Fixtures.makeManifest(
            sourceRelativePath: "linked_dir/secret.metal",
            sourceSHA256: digest
        )
        try dirManifest.canonicalJSONData().write(to: bundleDir.appending(path: "manifest.json"))
        #expect(throws: BasaltError.self) {
            _ = try ExternalKernelBundleLoader.load(from: bundleDir)
        }
    }

    @Test("Live GPU MLXFast.metalKernel passes #228 admission against stock MLX reference")
    func liveGPUAdmissionPasses() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let bundleDir = try ExternalKernel1308Fixtures.makeTempBundle()
        defer { try? FileManager.default.removeItem(at: bundleDir) }

        let loaded = try ExternalKernelBundleLoader.load(from: bundleDir)
        let x = MLXRandom.normal([2, 8], key: MLXRandom.key(1308)).asType(.float32)
        let weight = (MLXRandom.normal([8], key: MLXRandom.key(1309)) + Float(1.0)).asType(.float32)
        eval(x, weight)

        let receipt = try ExternalMetalKernelAdmission.admit(bundle: loaded, inputs: [x, weight]) { args in
            let xIn = args[0].asType(.float32)
            let wIn = args[1].asType(.float32)
            let invRms = MLX.rsqrt(MLX.mean(xIn * xIn, axis: -1, keepDims: true) + Float(1e-5))
            return [xIn * invRms * wIn]
        }
        #expect(receipt.passed)
        #expect(receipt.allFinite)
        #expect(receipt.outputShapes == [[2, 8]])
        #expect(receipt.outputDTypes == ["float32"])
        #expect(receipt.maxAbsDiff <= loaded.manifest.tolerance)
    }

    @Test("Intentional buggy kernel fails #228 admission with tolerance mismatch and broken MSL fails compile")
    func buggyAndBrokenKernelsRejected() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let buggyDir = try ExternalKernel1308Fixtures.makeTempBundle(
            source: ExternalKernel1308Fixtures.buggyRmsScaleSource,
            tolerance: 1e-4
        )
        let brokenDir = try ExternalKernel1308Fixtures.makeTempBundle(
            source: "this_is_not_valid_metal_syntax(;;;"
        )
        defer {
            try? FileManager.default.removeItem(at: buggyDir)
            try? FileManager.default.removeItem(at: brokenDir)
        }

        let buggyLoaded = try ExternalKernelBundleLoader.load(from: buggyDir)
        let x = MLXRandom.normal([2, 8], key: MLXRandom.key(42)).asType(.float32)
        let weight = MLXArray.ones([8], dtype: .float32)
        eval(x, weight)

        let reference: ([MLXArray]) -> [MLXArray] = { args in
            let xIn = args[0].asType(.float32)
            let wIn = args[1].asType(.float32)
            let invRms = MLX.rsqrt(MLX.mean(xIn * xIn, axis: -1, keepDims: true) + Float(1e-5))
            return [xIn * invRms * wIn]
        }

        let evalReceipt = try ExternalMetalKernelAdmission.evaluate(
            bundle: buggyLoaded,
            inputs: [x, weight],
            reference: reference
        )
        #expect(!evalReceipt.passed)
        #expect(evalReceipt.maxAbsDiff > buggyLoaded.manifest.tolerance)
        #expect(evalReceipt.failureReason != nil)

        #expect(throws: BasaltError.self) {
            _ = try ExternalMetalKernelAdmission.admit(
                bundle: buggyLoaded,
                inputs: [x, weight],
                reference: reference
            )
        }

        let brokenLoaded = try ExternalKernelBundleLoader.load(from: brokenDir)
        #expect(throws: BasaltError.self) {
            _ = try ExternalMetalKernelAdmission.admit(
                bundle: brokenLoaded,
                inputs: [x, weight],
                reference: reference
            )
        }
    }

    @Test("KernelsCommand ArgumentParser parses and executes --dry-run and live smoke import")
    func kernelsCommandParseAndExecute() throws {
        let bundleDir = try ExternalKernel1308Fixtures.makeTempBundle()
        defer { try? FileManager.default.removeItem(at: bundleDir) }

        let parsedDry = try #require(
            try BasaltCLI.parseAsRoot(["kernels", "import", bundleDir.path, "--dry-run", "--json"]) as? KernelsCommand.Import
        )
        #expect(parsedDry.bundle == bundleDir.path)
        #expect(parsedDry.dryRun)
        #expect(parsedDry.json)

        let dryReceipt = try KernelsCommand.Import.executeImport(bundlePath: parsedDry.bundle, dryRun: true)
        #expect(dryReceipt.passed)
        #expect(dryReceipt.dryRun)
        #expect(dryReceipt.deviceName == "dry-run")

        let encoded = try KernelsCommand.Import.encodeJSON(dryReceipt)
        let decoded = try JSONDecoder().decode(ExternalKernelAdmissionReceipt.self, from: encoded)
        #expect(decoded == dryReceipt)
        #expect(KernelsCommand.Import.formatSummary(dryReceipt).contains("[PASS]"))

        if MTLCreateSystemDefaultDevice() != nil {
            let parsedLive = try #require(
                try KernelsCommand.parseAsRoot(["import", bundleDir.path]) as? KernelsCommand.Import
            )
            #expect(!parsedLive.dryRun)
            let liveReceipt = try KernelsCommand.Import.executeImport(bundlePath: parsedLive.bundle, dryRun: false)
            #expect(liveReceipt.passed)
            #expect(!liveReceipt.dryRun)
            #expect(liveReceipt.allFinite)
        }

        #expect(throws: (any Error).self) {
            _ = try BasaltCLI.parseAsRoot(["kernels", "import", "   "])
        }
    }
}
