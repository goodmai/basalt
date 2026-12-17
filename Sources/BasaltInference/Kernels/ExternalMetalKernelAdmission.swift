import BasaltCore
import Foundation
import Metal
import MLX

public struct ExternalKernelAdmissionReceipt: Codable, Sendable, Equatable {
    public let kernelName: String
    public let sourceSHA256: String
    public let passed: Bool
    public let dryRun: Bool
    public let maxAbsDiff: Double
    public let tolerance: Double
    public var outputShapes: [[Int]] = []
    public var outputDTypes: [String] = []
    public var allFinite: Bool = true
    public var deviceName: String = ""
    public var failureReason: String?

    public init(
        kernelName: String,
        sourceSHA256: String,
        passed: Bool,
        dryRun: Bool,
        maxAbsDiff: Double,
        tolerance: Double
    ) {
        self.kernelName = kernelName
        self.sourceSHA256 = sourceSHA256
        self.passed = passed
        self.dryRun = dryRun
        self.maxAbsDiff = maxAbsDiff
        self.tolerance = tolerance
    }

    public func withDetails(
        outputShapes: [[Int]]? = nil,
        outputDTypes: [String]? = nil,
        allFinite: Bool? = nil,
        deviceName: String? = nil,
        failureReason: String? = nil
    ) -> ExternalKernelAdmissionReceipt {
        var copy = self
        if let outputShapes { copy.outputShapes = outputShapes }
        if let outputDTypes { copy.outputDTypes = outputDTypes }
        if let allFinite { copy.allFinite = allFinite }
        if let deviceName { copy.deviceName = deviceName }
        if let failureReason { copy.failureReason = failureReason }
        return copy
    }
}

public enum ExternalMetalKernelAdmission {
    public static let maxSmokeElements: Int64 = 16_777_216

    public static func mlxDType(for irType: KernelIRDType, path: String) throws(BasaltError) -> DType {
        switch irType {
        case .bool: return .bool
        case .int32: return .int32
        case .int64: return .int64
        case .uint32: return .uint32
        case .float16: return .float16
        case .bfloat16: return .bfloat16
        case .float32: return .float32
        case .fp8E4M3, .e8m0: return .uint8
        case .float64, .fp4E2M1:
            throw .modelConfigurationInvalid(
                path: path,
                reason: "unsupported MLX Metal kernel dtype '\(irType.rawValue)'"
            )
        }
    }

    public static func templateArguments(
        from specs: [ExternalKernelTemplateArgSpec],
        path: String
    ) throws(BasaltError) -> [(String, any KernelTemplateArg)] {
        var result: [(String, any KernelTemplateArg)] = []
        result.reserveCapacity(specs.count)
        for spec in specs {
            switch spec.kind {
            case .dtype:
                guard let dt = spec.dtypeValue else {
                    throw .modelConfigurationInvalid(path: path, reason: "template arg '\(spec.name)' missing dtypeValue")
                }
                result.append((spec.name, try mlxDType(for: dt, path: path)))
            case .int:
                guard let iv = spec.intValue else {
                    throw .modelConfigurationInvalid(path: path, reason: "template arg '\(spec.name)' missing intValue")
                }
                result.append((spec.name, iv))
            case .bool:
                guard let bv = spec.boolValue else {
                    throw .modelConfigurationInvalid(path: path, reason: "template arg '\(spec.name)' missing boolValue")
                }
                result.append((spec.name, bv))
            }
        }
        return result
    }

    @discardableResult
    public static func admit(
        bundle: LoadedExternalKernelBundle,
        inputs: [MLXArray],
        template: [(String, any KernelTemplateArg)]? = nil,
        reference: ([MLXArray]) throws -> [MLXArray]
    ) throws(BasaltError) -> ExternalKernelAdmissionReceipt {
        let receipt = try evaluate(bundle: bundle, inputs: inputs, template: template, reference: reference)
        if !receipt.passed {
            throw .modelProbeFailed(
                path: bundle.sourceURL.path,
                check: "228_parity",
                reason: receipt.failureReason ?? "kernel admission parity check failed"
            )
        }
        return receipt
    }

    public static func evaluate(
        bundle: LoadedExternalKernelBundle,
        inputs: [MLXArray],
        template: [(String, any KernelTemplateArg)]? = nil,
        reference: ([MLXArray]) throws -> [MLXArray]
    ) throws(BasaltError) -> ExternalKernelAdmissionReceipt {
        let manifest = bundle.manifest
        try manifest.validate()
        let deviceName = try requireGPUDeviceName()
        try validateInputs(inputs, against: manifest.inputSpecs, path: bundle.sourceURL.path)
        let outDTypes = try resolveOutputDTypes(manifest.outputSpecs, path: bundle.sourceURL.path)
        let resolvedTemplate = try resolveTemplate(template, from: manifest, path: bundle.sourceURL.path)
        let (actualOutputs, refOutputs) = try executeKernelAndReference(
            bundle: bundle,
            inputs: inputs,
            template: resolvedTemplate,
            outputDTypes: outDTypes,
            reference: reference
        )
        return compareOutputs(
            bundle: bundle,
            actualOutputs: actualOutputs,
            refOutputs: refOutputs,
            expectedDTypes: outDTypes,
            deviceName: deviceName
        )
    }

    public static func smokeVerify(bundle: LoadedExternalKernelBundle) throws(BasaltError) -> ExternalKernelAdmissionReceipt {
        let manifest = bundle.manifest
        try manifest.validate()
        let deviceName = try requireGPUDeviceName()
        if isStandaloneMetalLibrary(bundle.metalSource) {
            return try compileStandaloneLibrary(bundle: bundle, deviceName: deviceName)
        }
        let inputs = try synthesizeSmokeInputs(manifest.inputSpecs, path: bundle.sourceURL.path)
        let outDTypes = try resolveOutputDTypes(manifest.outputSpecs, path: bundle.sourceURL.path)
        let resolvedTemplate = try resolveTemplate(nil, from: manifest, path: bundle.sourceURL.path)
        let (outputs, _) = try executeKernelAndReference(
            bundle: bundle,
            inputs: inputs,
            template: resolvedTemplate,
            outputDTypes: outDTypes,
            reference: { _ in [] }
        )
        return verifySmokeOutputs(
            bundle: bundle,
            outputs: outputs,
            expectedDTypes: outDTypes,
            deviceName: deviceName
        )
    }

    private static func resolveOutputDTypes(
        _ specs: [ExternalKernelTensorSpec],
        path: String
    ) throws(BasaltError) -> [DType] {
        var result: [DType] = []
        result.reserveCapacity(specs.count)
        for spec in specs {
            result.append(try mlxDType(for: spec.dtype, path: path))
        }
        return result
    }
}

extension ExternalMetalKernelAdmission {
    private static func requireGPUDeviceName() throws(BasaltError) -> String {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw .inferenceHardwareFailure(reason: "Metal GPU device unavailable for #228 kernel admission")
        }
        return device.name
    }

    private static func isStandaloneMetalLibrary(_ source: String) -> Bool {
        source.contains("kernel void") || source.contains("#include <metal_stdlib>")
    }

    private static func resolveTemplate(
        _ override: [(String, any KernelTemplateArg)]?,
        from manifest: ExternalKernelBundleManifest,
        path: String
    ) throws(BasaltError) -> [(String, any KernelTemplateArg)]? {
        if let override {
            return override.isEmpty ? nil : override
        }
        let mapped = try templateArguments(from: manifest.dispatch.templateArgs, path: path)
        return mapped.isEmpty ? nil : mapped
    }

    private static func validateInputs(
        _ inputs: [MLXArray],
        against specs: [ExternalKernelTensorSpec],
        path: String
    ) throws(BasaltError) {
        guard inputs.count == specs.count else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "expected \(specs.count) inputs, got \(inputs.count)"
            )
        }
        for (idx, (input, spec)) in zip(inputs, specs).enumerated() {
            let expectedDType = try mlxDType(for: spec.dtype, path: path)
            guard input.shape == spec.shape else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "input[\(idx)] '\(spec.name)' expected shape \(spec.shape), got \(input.shape)"
                )
            }
            guard input.dtype == expectedDType else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "input[\(idx)] '\(spec.name)' expected dtype \(expectedDType), got \(input.dtype)"
                )
            }
        }
    }

    private static func executeKernelAndReference(
        bundle: LoadedExternalKernelBundle,
        inputs: [MLXArray],
        template: [(String, any KernelTemplateArg)]?,
        outputDTypes: [DType],
        reference: ([MLXArray]) throws -> [MLXArray]
    ) throws(BasaltError) -> ([MLXArray], [MLXArray]) {
        let manifest = bundle.manifest
        let grid = manifest.dispatch.grid
        let tg = manifest.dispatch.threadgroup
        BasaltMetalMSLDumper.dumpIfConfigured(
            kernelName: manifest.kernelName,
            header: manifest.headerSource ?? "",
            source: bundle.metalSource
        )
        let kernel = MLXFast.metalKernel(
            name: manifest.kernelName,
            inputNames: manifest.inputSpecs.map(\.name),
            outputNames: manifest.outputSpecs.map(\.name),
            source: bundle.metalSource,
            header: manifest.headerSource ?? "",
            ensureRowContiguous: manifest.dispatch.ensureRowContiguous,
            atomicOutputs: manifest.dispatch.atomicOutputs
        )
        do {
            return try Device.withDefaultDevice(.gpu) {
                try withError {
                    let actual = kernel(
                        inputs,
                        template: template,
                        grid: (grid[0], grid[1], grid[2]),
                        threadGroup: (tg[0], tg[1], tg[2]),
                        outputShapes: manifest.outputSpecs.map(\.shape),
                        outputDTypes: outputDTypes
                    )
                    let ref = try reference(inputs)
                    eval(actual + ref)
                    return (actual, ref)
                }
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceHardwareFailure(
                reason: "Metal kernel '\(manifest.kernelName)' compile/eval failed: \(error.localizedDescription)"
            )
        }
    }

    private static func compileStandaloneLibrary(
        bundle: LoadedExternalKernelBundle,
        deviceName: String
    ) throws(BasaltError) -> ExternalKernelAdmissionReceipt {
        let manifest = bundle.manifest
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw .inferenceHardwareFailure(reason: "Metal GPU device unavailable")
        }
        do {
            let library = try BasaltMetalSafety.compileSafeLibrary(device: device, source: bundle.metalSource)
            let fn = library.makeFunction(name: manifest.kernelName)
            let hasEntry = fn != nil
            if let fn {
                let pso = try device.makeComputePipelineState(function: fn)
                let tgThreads = manifest.dispatch.threadgroup.reduce(1, *)
                try BasaltMetalSafety.validateFits(pso: pso, threads: tgThreads, context: manifest.kernelName)
            }
            let reason = hasEntry ? nil : "entry function '\(manifest.kernelName)' not found in Metal library"
            return ExternalKernelAdmissionReceipt(
                kernelName: manifest.kernelName,
                sourceSHA256: bundle.digestHex,
                passed: hasEntry,
                dryRun: false,
                maxAbsDiff: 0.0,
                tolerance: manifest.tolerance
            ).withDetails(
                outputShapes: manifest.outputSpecs.map(\.shape),
                outputDTypes: manifest.outputSpecs.map { $0.dtype.rawValue },
                allFinite: true,
                deviceName: deviceName,
                failureReason: reason
            )
        } catch {
            throw .inferenceHardwareFailure(
                reason: "Metal library compile failed for '\(manifest.kernelName)': \(error.localizedDescription)"
            )
        }
    }
}

extension ExternalMetalKernelAdmission {

    private static func synthesizeSmokeInputs(
        _ specs: [ExternalKernelTensorSpec],
        path: String
    ) throws(BasaltError) -> [MLXArray] {
        var arrays: [MLXArray] = []
        arrays.reserveCapacity(specs.count)
        for spec in specs {
            let count = spec.shape.reduce(Int64(1)) { acc, dim in
                let (next, overflow) = acc.multipliedReportingOverflow(by: Int64(dim))
                return overflow ? Int64.max : next
            }
            guard count > 0, count <= maxSmokeElements else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "smoke input '\(spec.name)' element count exceeds \(maxSmokeElements)"
                )
            }
            let dt = try mlxDType(for: spec.dtype, path: path)
            arrays.append(MLXArray.ones(spec.shape, dtype: dt))
        }
        return arrays
    }

    private static func isFiniteArray(_ array: MLXArray) -> Bool {
        guard array.dtype.isFloatingPoint else { return true }
        return !isNaN(array).any().item(Bool.self) && !isInf(array).any().item(Bool.self)
    }

    private static func compareSingleOutput(
        index: Int,
        spec: ExternalKernelTensorSpec,
        actual: MLXArray,
        ref: MLXArray,
        expectedDType: DType
    ) -> (failure: String?, allFinite: Bool, diff: Double) {
        if actual.shape != spec.shape || ref.shape != spec.shape {
            return ("output[\(index)] '\(spec.name)' shape mismatch: kernel=\(actual.shape) ref=\(ref.shape) expected=\(spec.shape)", true, 0.0)
        }
        if actual.dtype != expectedDType || ref.dtype != expectedDType {
            return ("output[\(index)] '\(spec.name)' dtype mismatch: kernel=\(actual.dtype) ref=\(ref.dtype) expected=\(expectedDType)", true, 0.0)
        }
        if !isFiniteArray(actual) || !isFiniteArray(ref) {
            return ("output[\(index)] '\(spec.name)' produced non-finite values", false, 0.0)
        }
        let diff = Double(MLX.abs(actual.asType(.float32) - ref.asType(.float32)).max().item(Float.self))
        if !diff.isFinite {
            return ("output[\(index)] '\(spec.name)' diff is non-finite", false, 0.0)
        }
        return (nil, true, diff)
    }

    private static func compareOutputs(
        bundle: LoadedExternalKernelBundle,
        actualOutputs: [MLXArray],
        refOutputs: [MLXArray],
        expectedDTypes: [DType],
        deviceName: String
    ) -> ExternalKernelAdmissionReceipt {
        let manifest = bundle.manifest
        let shapes = actualOutputs.map(\.shape)
        let dtypes = actualOutputs.map { "\($0.dtype)" }
        var failure: String?
        if actualOutputs.count != manifest.outputSpecs.count || refOutputs.count != manifest.outputSpecs.count {
            failure = "output count mismatch: kernel=\(actualOutputs.count) ref=\(refOutputs.count) expected=\(manifest.outputSpecs.count)"
        }
        var maxDiff = 0.0
        var allFinite = true
        for idx in manifest.outputSpecs.indices where failure == nil {
            let step = compareSingleOutput(
                index: idx,
                spec: manifest.outputSpecs[idx],
                actual: actualOutputs[idx],
                ref: refOutputs[idx],
                expectedDType: expectedDTypes[idx]
            )
            failure = step.failure
            allFinite = allFinite && step.allFinite
            maxDiff = max(maxDiff, step.diff)
        }
        if failure == nil && maxDiff > manifest.tolerance {
            failure = "maxAbsDiff \(maxDiff) exceeds tolerance \(manifest.tolerance)"
        }
        return ExternalKernelAdmissionReceipt(
            kernelName: manifest.kernelName,
            sourceSHA256: bundle.digestHex,
            passed: failure == nil,
            dryRun: false,
            maxAbsDiff: maxDiff,
            tolerance: manifest.tolerance
        ).withDetails(
            outputShapes: shapes,
            outputDTypes: dtypes,
            allFinite: allFinite,
            deviceName: deviceName,
            failureReason: failure
        )
    }

    private static func verifySmokeOutputs(
        bundle: LoadedExternalKernelBundle,
        outputs: [MLXArray],
        expectedDTypes: [DType],
        deviceName: String
    ) -> ExternalKernelAdmissionReceipt {
        let manifest = bundle.manifest
        var failure: String?
        var allFinite = true
        if outputs.count != manifest.outputSpecs.count {
            failure = "output count mismatch: got \(outputs.count), expected \(manifest.outputSpecs.count)"
        } else {
            for idx in manifest.outputSpecs.indices {
                let spec = manifest.outputSpecs[idx]
                let actual = outputs[idx]
                if actual.shape != spec.shape {
                    failure = "output[\(idx)] '\(spec.name)' shape mismatch: got \(actual.shape), expected \(spec.shape)"
                    break
                }
                if actual.dtype != expectedDTypes[idx] {
                    failure = "output[\(idx)] '\(spec.name)' dtype mismatch: got \(actual.dtype), expected \(expectedDTypes[idx])"
                    break
                }
                if !isFiniteArray(actual) {
                    allFinite = false
                    failure = "output[\(idx)] '\(spec.name)' produced non-finite values"
                    break
                }
            }
        }
        return ExternalKernelAdmissionReceipt(
            kernelName: manifest.kernelName,
            sourceSHA256: bundle.digestHex,
            passed: failure == nil,
            dryRun: false,
            maxAbsDiff: 0.0,
            tolerance: manifest.tolerance
        ).withDetails(
            outputShapes: outputs.map(\.shape),
            outputDTypes: outputs.map { "\($0.dtype)" },
            allFinite: allFinite,
            deviceName: deviceName,
            failureReason: failure
        )
    }
}
