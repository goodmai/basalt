import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

public struct DiscoveredMoERouter: Sendable, Equatable {
    public var layerIndex: Int
    public var pathComponents: [String]
    public var numExperts: Int

    public var path: String { pathComponents.joined(separator: ".") }

    public init(layerIndex: Int, pathComponents: [String], numExperts: Int) {
        self.layerIndex = layerIndex
        self.pathComponents = pathComponents
        self.numExperts = numExperts
    }
}

package struct SoftDisableInstalledLayer {
    let layerIndex: Int
    let parentPath: [String]
    let childKey: String
    let fullPath: String
    let wrapperIdentity: ObjectIdentifier
    let weightIdentity: ObjectIdentifier
    let originalModule: Linear
    let maskState: SoftDisableLayerMaskState
}

public final class SoftDisableOverlaySession {
    public let overlayID: String
    public let plan: SoftDisablePlan
    public let installedAtEpochSeconds: Double
    public let baselineFingerprint: ParameterFingerprint
    public private(set) var isActive: Bool
    package let installedLayers: [SoftDisableInstalledLayer]

    package init(
        overlayID: String,
        plan: SoftDisablePlan,
        installedAtEpochSeconds: Double,
        baselineFingerprint: ParameterFingerprint,
        installedLayers: [SoftDisableInstalledLayer]
    ) {
        self.overlayID = overlayID
        self.plan = plan
        self.installedAtEpochSeconds = installedAtEpochSeconds
        self.baselineFingerprint = baselineFingerprint
        self.isActive = true
        self.installedLayers = installedLayers
    }

    package func markUndone() {
        isActive = false
    }
}

public enum SoftDisableOverlayManager {
    private static let routerParentNames: Set<String> = ["mlp", "block_sparse_moe", "feed_forward", "moe"]

    public static func discoverMoERouterPaths(in model: Module) -> [DiscoveredMoERouter] {
        var discovered: [DiscoveredMoERouter] = []
        for (path, module) in model.namedModules() {
            guard let linear = module as? Linear else { continue }
            let parts = path.split(separator: ".").map(String.init)
            guard parts.count >= 3, parts.last == "gate" else { continue }
            let parentName = parts[parts.count - 2]
            guard routerParentNames.contains(parentName) else { continue }
            guard let layerIndex = extractLayerIndex(from: parts) else { continue }
            let numExperts = linear.weight.dim(0)
            guard numExperts > 0 else { continue }
            discovered.append(DiscoveredMoERouter(layerIndex: layerIndex, pathComponents: parts, numExperts: numExperts))
        }
        return discovered.sorted { lhs, rhs in
            if lhs.layerIndex != rhs.layerIndex { return lhs.layerIndex < rhs.layerIndex }
            return lhs.path < rhs.path
        }
    }

    public static func install(
        _ rawPlan: SoftDisablePlan,
        on model: Module
    ) throws(SoftDisableError) -> SoftDisableOverlaySession {
        let plan = try rawPlan.validated()
        let routersByLayer = Dictionary(
            discoverMoERouterPaths(in: model).map { ($0.layerIndex, $0) },
            uniquingKeysWith: { first, _ in first }
        )
        let fingerprint = ParameterFingerprint.capture(of: model)
        var installed: [SoftDisableInstalledLayer] = []
        do {
            for spec in plan.layers {
                let entry = try installLayer(spec, routersByLayer: routersByLayer, on: model)
                installed.append(entry)
            }
            model.invalidateCompiledTraces()
            let mismatches = fingerprint.verify(against: model)
            if !mismatches.isEmpty {
                rollback(installed, on: model)
                let summary = mismatches.prefix(3).map { "\($0.name): \($0.reason)" }.joined(separator: "; ")
                throw SoftDisableError.weightMutationDetected(summary)
            }
            return SoftDisableOverlaySession(
                overlayID: plan.overlayID,
                plan: plan,
                installedAtEpochSeconds: Date().timeIntervalSince1970,
                baselineFingerprint: fingerprint,
                installedLayers: installed
            )
        } catch let error as SoftDisableError {
            rollback(installed, on: model)
            throw error
        } catch {
            rollback(installed, on: model)
            throw .collapseGuardTriggered("unexpected install failure: \(error.localizedDescription)")
        }
    }

    public static func undo(
        _ session: SoftDisableOverlaySession,
        on model: Module
    ) throws(SoftDisableError) {
        guard session.isActive else {
            throw .overlayNotFound(session.overlayID)
        }
        for entry in session.installedLayers {
            guard let live = resolveModule(pathComponents: entry.parentPath + [entry.childKey], in: model) as? Linear else {
                throw .liveModuleMismatch(path: entry.fullPath)
            }
            guard ObjectIdentifier(live) == entry.wrapperIdentity,
                  ObjectIdentifier(live.weight) == entry.weightIdentity
            else {
                throw .liveModuleMismatch(path: entry.fullPath)
            }
        }
        var restoredAny = false
        defer {
            if restoredAny { model.invalidateCompiledTraces() }
        }
        for entry in session.installedLayers.reversed() {
            guard let parent = resolveModule(pathComponents: entry.parentPath, in: model) else {
                throw .liveModuleMismatch(path: entry.fullPath)
            }
            do {
                try parent.update(
                    modules: ModuleChildren.unflattened([(entry.childKey, entry.originalModule as Module)]),
                    verify: .noUnusedKeys
                )
                restoredAny = true
            } catch {
                throw .liveModuleMismatch(path: "\(entry.fullPath): \(error.localizedDescription)")
            }
        }
        model.invalidateCompiledTraces()
        restoredAny = false
        session.markUndone()
        let mismatches = session.baselineFingerprint.verify(against: model)
        if !mismatches.isEmpty {
            let summary = mismatches.prefix(3).map { "\($0.name): \($0.reason)" }.joined(separator: "; ")
            throw .weightMutationDetected(summary)
        }
    }

    public static func activeSnapshot(
        of session: SoftDisableOverlaySession,
        on model: Module
    ) -> SoftDisableActiveOverlaySnapshot {
        let verified = session.isActive && session.baselineFingerprint.verify(against: model).isEmpty
        return SoftDisableActiveOverlaySnapshot(
            overlayID: session.overlayID,
            installedAtEpochSeconds: session.installedAtEpochSeconds,
            weightFingerprintHash: session.baselineFingerprint.aggregateHash,
            zeroWeightMutationVerified: verified,
            layers: session.installedLayers.map(\.maskState)
        )
    }
}

extension SoftDisableOverlayManager {
    package static func resolveModule(pathComponents: [String], in root: Module) -> Module? {
        var current: NestedItem<String, Module> = .value(root)
        for key in pathComponents {
            switch current {
            case .value(let module):
                guard let next = module.children()[key] else { return nil }
                current = next
            case .dictionary(let dict):
                guard let next = dict[key] else { return nil }
                current = next
            case .array(let items):
                guard let idx = Int(key), items.indices.contains(idx) else { return nil }
                current = items[idx]
            case .none:
                return nil
            }
        }
        guard case .value(let resolved) = current else { return nil }
        return resolved
    }

    private static func installLayer(
        _ spec: SoftDisableLayerSpec,
        routersByLayer: [Int: DiscoveredMoERouter],
        on model: Module
    ) throws(SoftDisableError) -> SoftDisableInstalledLayer {
        guard let discovered = routersByLayer[spec.layerIndex] else {
            throw .missingRouterModule(layer: spec.layerIndex)
        }
        guard discovered.numExperts == spec.numExperts else {
            throw .dimensionMismatch(expected: discovered.numExperts, actual: spec.numExperts, context: "layer \(spec.layerIndex) numExperts")
        }
        var parentPath = discovered.pathComponents
        guard let childKey = parentPath.popLast(),
              let parent = resolveModule(pathComponents: parentPath, in: model),
              let liveLinear = resolveModule(pathComponents: discovered.pathComponents, in: model) as? Linear
        else {
            throw .missingRouterModule(layer: spec.layerIndex)
        }
        if liveLinear is SoftDisableRouterLinear || liveLinear is SoftDisableQuantizedRouterLinear {
            throw .overlayAlreadyActive(path: discovered.path)
        }
        let config = SoftDisableRouterConfig(spec: spec)
        let wrapper: Linear = if let quantized = liveLinear as? QuantizedLinear {
            SoftDisableQuantizedRouterLinear(wrapping: quantized, config: config)
        } else {
            SoftDisableRouterLinear(wrapping: liveLinear, config: config)
        }
        do {
            try parent.update(modules: ModuleChildren.unflattened([(childKey, wrapper as Module)]), verify: .noUnusedKeys)
        } catch {
            throw .liveModuleMismatch(path: "\(discovered.path): \(error.localizedDescription)")
        }
        let maskState = SoftDisableLayerMaskState(
            geometry: SoftDisableRouterGeometry(
                layerIndex: spec.layerIndex,
                routerPath: discovered.path,
                numExperts: spec.numExperts,
                topK: spec.topK
            ),
            disabledExperts: spec.effectiveHardDisabledExperts,
            activeMode: spec.mode.modeLabel,
            trainedScalePolicy: spec.trainedScalePolicy,
            perExpertBiasSummary: config.perExpertBiasSummary
        )
        return SoftDisableInstalledLayer(
            layerIndex: spec.layerIndex,
            parentPath: parentPath,
            childKey: childKey,
            fullPath: discovered.path,
            wrapperIdentity: ObjectIdentifier(wrapper),
            weightIdentity: ObjectIdentifier(liveLinear.weight),
            originalModule: liveLinear,
            maskState: maskState
        )
    }

    private static func rollback(_ installed: [SoftDisableInstalledLayer], on model: Module) {
        guard !installed.isEmpty else { return }
        for entry in installed.reversed() {
            guard let parent = resolveModule(pathComponents: entry.parentPath, in: model) else { continue }
            _ = try? parent.update(
                modules: ModuleChildren.unflattened([(entry.childKey, entry.originalModule as Module)]),
                verify: .noUnusedKeys
            )
        }
        model.invalidateCompiledTraces()
    }

    private static func extractLayerIndex(from parts: [String]) -> Int? {
        for idx in 0 ..< (parts.count - 1) where parts[idx] == "layers" {
            if let layer = Int(parts[idx + 1]) { return layer }
        }
        return nil
    }
}
