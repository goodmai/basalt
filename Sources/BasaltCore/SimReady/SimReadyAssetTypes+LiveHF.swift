import Foundation

extension SimReadySceneAssembler {
    private static let excludedScopeNames: Set<String> = [
        "ReferencePrims",
        "Joints",
        "Materials",
        "PhysicsMaterials",
        "VisualMaterials",
        "Grasp",
    ]

    static func isInsideExcludedScope(_ primPath: String) -> Bool {
        for segment in primPath.split(separator: "/") {
            if excludedScopeNames.contains(String(segment)) { return true }
        }
        return false
    }

    static func isHiddenGuidePrim(_ prim: USDAPrimRecord) -> Bool {
        prim.purpose == "guide" || prim.visibility == "invisible"
    }

    static func hasGeometryScopeParts(under primPath: String, stage: USDAStageState) -> Bool {
        let geomPrefix = primPath + "/Geometry/"
        for child in stage.prims.values where child.hasDef && !child.isClass {
            guard child.primPath.hasPrefix(geomPrefix),
                  !isInsideExcludedScope(child.primPath),
                  !isHiddenGuidePrim(child) else { continue }
            if child.typeName == "Xform" || isGeometryType(child.typeName) {
                return true
            }
        }
        return false
    }

    static func isExcludedPartContainer(_ prim: USDAPrimRecord, stage: USDAStageState) -> Bool {
        if isInsideExcludedScope(prim.primPath) || isHiddenGuidePrim(prim) { return true }
        return hasGeometryScopeParts(under: prim.primPath, stage: stage)
    }

    static func resolveJointBodyPath(_ path: String, stage: USDAStageState) -> String {
        if let exact = stage.prims[path], exact.hasDef, !exact.isClass, !isInsideExcludedScope(path) {
            if isGeometryType(exact.typeName) { return path }
            if exact.typeName == "Xform", !isExcludedPartContainer(exact, stage: stage) {
                if !isEmptyMeshWrapperXform(exact, stage: stage) { return path }
            }
        }
        for ancestor in ancestorChain(of: path).dropLast().reversed() {
            guard let rec = stage.prims[ancestor], rec.hasDef, !rec.isClass, !isInsideExcludedScope(ancestor) else {
                continue
            }
            if isGeometryType(rec.typeName) { return ancestor }
            if rec.typeName == "Xform", !isExcludedPartContainer(rec, stage: stage) { return ancestor }
        }
        return path
    }

    private static func isEmptyMeshWrapperXform(_ prim: USDAPrimRecord, stage: USDAStageState) -> Bool {
        guard prim.effectiveMassKg == nil, prim.extent == nil, prim.scale == nil,
              prim.staticFriction == nil, prim.newtonStaticFriction == nil else {
            return false
        }
        guard let parentPath = nearestDefXformAncestor(of: prim.primPath, stage: stage),
              let parent = stage.prims[parentPath] else {
            return false
        }
        return parent.effectiveMassKg != nil || parent.extent != nil
    }
}

extension SimReadySceneAssembler {
    static func propagateOverChildPhysics(_ stage: inout USDAStageState) {
        var inheritedMass: [String: Double] = [:]
        var inheritedNewtonMass: [String: Double] = [:]
        var inheritedPxrMass: [String: Double] = [:]
        for path in stage.prims.keys.sorted() {
            guard let child = stage.prims[path], !child.hasDef, !child.isClass, !isInsideExcludedScope(path) else {
                continue
            }
            guard let parentPath = nearestDefXformAncestor(of: path, stage: stage),
                  var parent = stage.prims[parentPath] else { continue }
            if let m = child.newtonMassKg { inheritedNewtonMass[parentPath, default: 0.0] += m }
            if let m = child.massKg { inheritedMass[parentPath, default: 0.0] += m }
            if let m = child.pxrMassKg { inheritedPxrMass[parentPath, default: 0.0] += m }
            mergeChildPhysicsMaterials(from: child, into: &parent)
            stage.prims[parentPath] = parent
        }
        applyInheritedMasses(
            mass: inheritedMass,
            newtonMass: inheritedNewtonMass,
            pxrMass: inheritedPxrMass,
            into: &stage
        )
    }

    static func resolveInlineSemantics(for primPath: String, stage: USDAStageState) -> (String?, String?) {
        var semanticClass: String?
        var wikidataID: String?
        for ancestor in ancestorChain(of: primPath).reversed() {
            guard let rec = stage.prims[ancestor] else { continue }
            if semanticClass == nil, let cls = rec.semanticClass { semanticClass = cls }
            if wikidataID == nil, let wiki = rec.wikidataID { wikidataID = wiki }
            if semanticClass != nil, wikidataID != nil { break }
        }
        return (semanticClass, wikidataID)
    }

    static func resolveChildMaterialPrim(for primPath: String, stage: USDAStageState) -> USDAPrimRecord? {
        let prefix = primPath + "/"
        for path in stage.prims.keys.sorted() where path.hasPrefix(prefix) {
            guard let child = stage.prims[path], !child.isClass, !isInsideExcludedScope(path), !isHiddenGuidePrim(child) else {
                continue
            }
            if isGeometryType(child.typeName) || child.effectiveMassKg != nil || child.extent != nil || child.scale != nil {
                continue
            }
            if let target = child.physicsMaterialBinding ?? child.materialBinding, let mat = stage.prims[target] {
                return mat
            }
        }
        return nil
    }

    private static func nearestDefXformAncestor(of primPath: String, stage: USDAStageState) -> String? {
        for ancestor in ancestorChain(of: primPath).dropLast().reversed() {
            guard let rec = stage.prims[ancestor], rec.hasDef, !rec.isClass, rec.typeName == "Xform" else {
                continue
            }
            if !isExcludedPartContainer(rec, stage: stage) { return ancestor }
        }
        return nil
    }

    private static func mergeChildPhysicsMaterials(from child: USDAPrimRecord, into parent: inout USDAPrimRecord) {
        if parent.physicsMaterialBinding == nil { parent.physicsMaterialBinding = child.physicsMaterialBinding }
        if parent.materialBinding == nil { parent.materialBinding = child.materialBinding }
        if parent.staticFriction == nil { parent.staticFriction = child.staticFriction }
        if parent.dynamicFriction == nil { parent.dynamicFriction = child.dynamicFriction }
        if parent.restitution == nil { parent.restitution = child.restitution }
        if parent.newtonStaticFriction == nil { parent.newtonStaticFriction = child.newtonStaticFriction }
        if parent.newtonDynamicFriction == nil { parent.newtonDynamicFriction = child.newtonDynamicFriction }
        if parent.newtonRestitution == nil { parent.newtonRestitution = child.newtonRestitution }
    }

    private static func applyInheritedMasses(
        mass: [String: Double],
        newtonMass: [String: Double],
        pxrMass: [String: Double],
        into stage: inout USDAStageState
    ) {
        for (path, value) in newtonMass where value.isFinite {
            if var rec = stage.prims[path], rec.newtonMassKg == nil {
                rec.newtonMassKg = value
                stage.prims[path] = rec
            }
        }
        for (path, value) in mass where value.isFinite {
            if var rec = stage.prims[path], rec.massKg == nil {
                rec.massKg = value
                stage.prims[path] = rec
            }
        }
        for (path, value) in pxrMass where value.isFinite {
            if var rec = stage.prims[path], rec.pxrMassKg == nil {
                rec.pxrMassKg = value
                stage.prims[path] = rec
            }
        }
    }
}
