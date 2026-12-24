import BasaltCore
import Foundation
import MLX
import Testing
@testable import BasaltInference

@Suite("Frontier 2027 M8 Science MetaBench and Adapters Core Tests")
struct Frontier2027M8ScienceAdaptersCoreTests {
    @Test("MetaBenchGrounder validates strict ASCII formats across all six scientific namespaces")
    func metaBenchFormatValidationMatrix() {
        #expect(MetaBenchGrounder.isValidID("HMDB0000001", namespace: .hmdb))
        #expect(!MetaBenchGrounder.isValidID("HMDB00001", namespace: .hmdb))
        #expect(!MetaBenchGrounder.isValidID("hmdb0000001", namespace: .hmdb))
        #expect(MetaBenchGrounder.isValidID("CHEBI:15377", namespace: .chebi))
        #expect(!MetaBenchGrounder.isValidID("CHEBI:", namespace: .chebi))
        #expect(!MetaBenchGrounder.isValidID("chebi:15377", namespace: .chebi))
        #expect(MetaBenchGrounder.isValidID("C00031", namespace: .kegg))
        #expect(MetaBenchGrounder.isValidID("K00001", namespace: .kegg))
        #expect(!MetaBenchGrounder.isValidID("X00031", namespace: .kegg))
        #expect(!MetaBenchGrounder.isValidID("C0031", namespace: .kegg))
        #expect(MetaBenchGrounder.isValidID("2244", namespace: .pubchemCID))
        #expect(!MetaBenchGrounder.isValidID("0", namespace: .pubchemCID))
        #expect(!MetaBenchGrounder.isValidID("02244", namespace: .pubchemCID))
        #expect(!MetaBenchGrounder.isValidID("-2244", namespace: .pubchemCID))
        #expect(MetaBenchGrounder.isValidID("BSYNRYMUTXBXSQ-UHFFFAOYSA-N", namespace: .inchikey))
        #expect(!MetaBenchGrounder.isValidID("BSYNRYMUTXBXSQ-UHFFFAOYSA", namespace: .inchikey))
        #expect(MetaBenchGrounder.isValidID("P04637", namespace: .uniprot))
        #expect(MetaBenchGrounder.isValidID("A0A024R1R8", namespace: .uniprot))
        #expect(!MetaBenchGrounder.isValidID("P0A024R1R8", namespace: .uniprot))
        #expect(!MetaBenchGrounder.isValidID("P0463Z", namespace: .uniprot))
        #expect(MetaBenchGrounder.validateID("", namespace: .hmdb) == .emptyID)
        #expect(MetaBenchGrounder.validateID("HMDB\u{200B}0000001", namespace: .hmdb) == .controlOrInvisibleCharacter)
        #expect(MetaBenchGrounder.validateID("HMDB0000001\n", namespace: .hmdb) == .controlOrInvisibleCharacter)
        #expect(MetaBenchGrounder.validateID("HMDB\u{202E}0000001", namespace: .hmdb) == .controlOrInvisibleCharacter)
        #expect(MetaBenchGrounder.validateID("CHEBI:15377 ", namespace: .chebi) == .forbiddenWhitespace)
        #expect(MetaBenchGrounder.validateID("\u{0421}00031", namespace: .kegg) == .homoglyphOrNonASCII)
        #expect(MetaBenchGrounder.validateID("\u{FF28}MDB0000001", namespace: .hmdb) == .homoglyphOrNonASCII)
        #expect(MetaBenchGrounder.validateID(String(repeating: "A", count: 65), namespace: .inchikey) == .invalidFormat(namespace: .inchikey))
    }

    @Test("MetaBenchGrounder fails closed on empty or duplicate catalogs and reports tier accuracy")
    func metaBenchCatalogGuardsAndTiers() throws {
        #expect(throws: BasaltError.self) {
            _ = try MetaBenchGrounder.evaluate(catalog: [], predictions: [])
        }
        let dupCatalog = [
            MetaBenchCatalogEntry(id: "CHEBI:15377", namespace: .chebi, tier: .head),
            MetaBenchCatalogEntry(id: "CHEBI:15377", namespace: .chebi, tier: .torso),
        ]
        #expect(throws: BasaltError.self) {
            _ = try MetaBenchGrounder.evaluate(catalog: dupCatalog, predictions: [])
        }
        let catalog = [
            MetaBenchCatalogEntry(id: "HMDB0000001", namespace: .hmdb, tier: .head),
            MetaBenchCatalogEntry(id: "CHEBI:15377", namespace: .chebi, tier: .torso),
            MetaBenchCatalogEntry(id: "P04637", namespace: .uniprot, tier: .longTail),
            MetaBenchCatalogEntry(id: "2244", namespace: .pubchemCID, tier: .longTail),
        ]
        let predictions = [
            MetaBenchPrediction(expectedID: "HMDB0000001", predictedID: "HMDB0000001", expectedNamespace: .hmdb),
            MetaBenchPrediction(expectedID: "CHEBI:15377", predictedID: "CHEBI:99999", expectedNamespace: .chebi),
            MetaBenchPrediction(expectedID: "P04637", predictedID: "\u{0420}04637", expectedNamespace: .uniprot),
            MetaBenchPrediction(expectedID: "2244", predictedID: "2244", expectedNamespace: .pubchemCID, predictedNamespace: .kegg),
        ]
        let report = try MetaBenchGrounder.evaluate(catalog: catalog, predictions: predictions)
        #expect(report.overall.total == 4 && report.overall.correct == 1)
        #expect(report.overall.hallucinated == 2 && report.overall.invalidFormat == 1)
        #expect(abs(report.overall.accuracy - 0.25) < 1e-12)
        #expect(report.byTier[.head]?.accuracy == 1.0)
        #expect(report.byTier[.torso]?.hallucinated == 1)
        #expect(report.byTier[.longTail]?.invalidFormat == 1)
        #expect(report.byTier[.longTail]?.hallucinated == 1)
        #expect(report.perPredictionReasons == [nil, .unknownEntity, .homoglyphOrNonASCII, .namespaceMismatch])
        let emptyPredReport = try MetaBenchGrounder.evaluate(catalog: catalog, predictions: [])
        #expect(emptyPredReport.overall.total == 0 && emptyPredReport.overall.accuracy == 0.0)
    }

    @Test("ComplexMPNNCore bounds neighbor pre-allocation, breaks ties strictly, and keeps disjoint masks")
    func complexMPNNCoreGraphAndMasks() throws {
        let proteinMask = ComplexMPNNCore.validTokenMask(for: .protein)
        let rnaMask = ComplexMPNNCore.validTokenMask(for: .rna)
        let dnaMask = ComplexMPNNCore.validTokenMask(for: .dna)
        #expect(proteinMask.count == 28 && rnaMask.count == 28 && dnaMask.count == 28)
        for idx in 0 ..< 28 {
            let activeCount = [proteinMask[idx], rnaMask[idx], dnaMask[idx]].filter { $0 }.count
            #expect(activeCount == 1)
        }
        #expect(proteinMask[0 ..< 20].allSatisfy { $0 })
        #expect(rnaMask[20 ..< 24].allSatisfy { $0 })
        #expect(dnaMask[24 ..< 28].allSatisfy { $0 })
        let nodes = [
            ComplexNode(id: 0, chainID: "A", type: .protein, position: Vec3D(x: 0.0, y: 0.0, z: 0.0), tokenIndex: 0),
            ComplexNode(id: 1, chainID: "B", type: .rna, position: Vec3D(x: 1.0, y: 0.0, z: 0.0), tokenIndex: 20),
            ComplexNode(id: 2, chainID: "C", type: .dna, position: Vec3D(x: -1.0, y: 0.0, z: 0.0), tokenIndex: 24),
            ComplexNode(id: 3, chainID: "A", type: .protein, position: Vec3D(x: 0.0, y: 1.0, z: 0.0), tokenIndex: 1),
        ]
        let graph = try ComplexMPNNCore.buildInterfaceGraph(nodes: nodes, maxNeighbors: 2, cutoffDistance: 5.0, interfaceOnly: true)
        let fromZero = graph.edges.filter { $0.source == 0 }
        #expect(fromZero.count == 2)
        #expect(fromZero[0].target == 1 && fromZero[1].target == 2)
        let allInterface = fromZero.allSatisfy(\.isInterface)
        #expect(allInterface)
        #expect(throws: BasaltError.self) {
            let hugeNodes = Array(repeating: nodes[0], count: 1001)
            _ = try ComplexMPNNCore.buildInterfaceGraph(nodes: hugeNodes, maxNeighbors: 1000)
        }
        #expect(throws: BasaltError.self) {
            let badNode = ComplexNode(id: 9, chainID: "A", type: .protein, position: Vec3D(x: 0, y: 0, z: 0), tokenIndex: 20)
            _ = try ComplexMPNNCore.buildInterfaceGraph(nodes: [badNode], maxNeighbors: 1)
        }
        #expect(throws: BasaltError.self) {
            try ComplexMPNNCore.validateEdgeIndices([ComplexEdge(source: 0, target: 4, distance: 1.0, isInterface: false)], nodeCount: 4)
        }
    }

    @Test("FieldForgeCore wraps negative and signed-zero coordinates, rejects singular lattices, and computes min-image distance")
    func fieldForgeCoreTorusAndLattice() throws {
        let negZero = try FieldForgeCore.wrapFractional(-0.0)
        #expect(negZero == 0.0 && negZero.sign == .plus)
        let tinyNeg = try FieldForgeCore.wrapFractional(-1e-17)
        #expect(tinyNeg == 0.0 && tinyNeg.sign == .plus)
        #expect(abs(try FieldForgeCore.wrapFractional(-0.25) - 0.75) < 1e-15)
        #expect(abs(try FieldForgeCore.wrapFractional(-2.3) - 0.7) < 1e-14)
        #expect(try FieldForgeCore.wrapFractional(1.0) == 0.0)
        let singular = Lattice3x3(
            a: Vec3D(x: 1.0, y: 0.0, z: 0.0),
            b: Vec3D(x: 1.0, y: 0.0, z: 0.0),
            c: Vec3D(x: 0.0, y: 0.0, z: 1.0)
        )
        #expect(throws: BasaltError.self) {
            _ = try FieldForgeCore.latticeVolume(singular)
        }
        let minDist = try FieldForgeCore.minimumPeriodicDistance(
            from: Vec3D(x: 0.02, y: 0.5, z: 0.5),
            to: Vec3D(x: 0.98, y: 0.5, z: 0.5),
            lattice: .identity
        )
        #expect(abs(minDist - 0.04) < 1e-12)
        let stepped = try FieldForgeCore.stepFlow(
            positions: [Vec3D(x: 0.1, y: 0.0, z: 0.9)],
            velocities: [Vec3D(x: -1.3, y: -0.0, z: 2.2)],
            dt: 1.0,
            lattice: .identity
        )
        #expect(abs(stepped[0].x - 0.8) < 1e-12)
        #expect(stepped[0].y == 0.0 && stepped[0].y.sign == .plus)
        #expect(abs(stepped[0].z - 0.1) < 1e-12)
    }

    @Test("SARPCore computes FP64 advantages and collapses near-constant variance to exact zeros")
    func sarpCoreLossAndCollapse() throws {
        let collapsed = try SARPCore.computeLoss(policyLogProbs: [-1.0, -2.0, -0.5], searchScores: [5.0, 5.0, 5.0])
        #expect(collapsed.collapsedVariance)
        #expect(collapsed.normalizedAdvantages == [0.0, 0.0, 0.0])
        #expect(collapsed.loss == 0.0)
        let subFloor = try SARPCore.computeLoss(
            policyLogProbs: [-1.0, -2.0],
            searchScores: [1.0, 1.0 + 1e-9],
            config: try SARPConfig(stdFloor: 1e-6)
        )
        #expect(subFloor.collapsedVariance && subFloor.loss == 0.0)
        let active = try SARPCore.computeLoss(policyLogProbs: [-1.0, -3.0], searchScores: [0.0, 2.0])
        #expect(!active.collapsedVariance)
        #expect(abs(active.normalizedAdvantages[0] + 1.0) < 1e-12)
        #expect(abs(active.normalizedAdvantages[1] - 1.0) < 1e-12)
        #expect(abs(active.loss - 1.0) < 1e-12)
    }
}

@Suite("Frontier 2027 M8 Science MetaBench and Adapters MLX Tests", .serialized)
struct Frontier2027M8ScienceAdaptersMLXTests {
    @Test("ComplexMPNNMLX rejects out-of-bounds edges before gather and matches CPU reference across FP32, FP16, and BF16")
    func complexMPNNMLXBoundsAndDTypeParity() throws {
        let rawFeatures: [Float] = [1.0, -0.5, 0.25, 0.75, 0.5, 1.5, -1.0, 0.25]
        let rawWeight: [Float] = [0.5, -0.25, 1.0, 0.5, -0.5, 0.75, 0.25, -1.0]
        let rawBias: [Float] = [0.125, -0.25]
        let featuresBase = MLXArray(rawFeatures, [2, 4])
        let weightBase = MLXArray(rawWeight, [2, 4])
        let biasBase = MLXArray(rawBias, [2])
        #expect(throws: BasaltError.self) {
            _ = try ComplexMPNNMLX.messagePass(
                nodeFeatures: featuresBase,
                edges: [ComplexEdge(source: 0, target: 2, distance: 1.0, isInterface: true)],
                weight: weightBase
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try ComplexMPNNMLX.messagePass(
                nodeFeatures: featuresBase,
                edges: [ComplexEdge(source: -1, target: 0, distance: 1.0, isInterface: false)],
                weight: weightBase
            )
        }
        let edges = [
            ComplexEdge(source: 0, target: 1, distance: 1.0, isInterface: true),
            ComplexEdge(source: 1, target: 0, distance: 3.0, isInterface: true),
        ]
        for dtype: DType in [.float32, .float16, .bfloat16] {
            let f = featuresBase.asType(dtype)
            let w = weightBase.asType(dtype)
            let b = biasBase.asType(dtype)
            let actual = try ComplexMPNNMLX.messagePass(nodeFeatures: f, edges: edges, weight: w, bias: b)
            eval(actual)
            let expected = cpuReferenceMessagePass(
                features: f.asType(.float32).asArray(Float.self),
                weight: w.asType(.float32).asArray(Float.self),
                bias: b.asType(.float32).asArray(Float.self),
                edges: edges
            )
            let values = actual.asArray(Float.self)
            #expect(values.count == expected.count)
            for idx in expected.indices {
                #expect(abs(values[idx] - expected[idx]) <= 1e-4)
            }
        }
    }

    @Test("FieldForgeMLX rejects singular lattices, wraps negative velocities, and matches core across FP32, FP16, and BF16")
    func fieldForgeMLXWrapAndDTypeParity() throws {
        let singular = Lattice3x3(a: Vec3D(x: 1, y: 0, z: 0), b: Vec3D(x: 2, y: 0, z: 0), c: Vec3D(x: 0, y: 1, z: 0))
        let posBase = MLXArray([Float(0.125), Float(0.0), Float(0.875)], [1, 3])
        let velBase = MLXArray([Float(-1.25), Float(-0.0), Float(1.5)], [1, 3])
        #expect(throws: BasaltError.self) {
            _ = try FieldForgeMLX.flowStep(positions: posBase, velocities: velBase, dt: 1.0, lattice: singular)
        }
        for dtype: DType in [.float32, .float16, .bfloat16] {
            let p = posBase.asType(dtype)
            let v = velBase.asType(dtype)
            let actual = try FieldForgeMLX.flowStep(positions: p, velocities: v, dt: 1.0, lattice: .identity)
            eval(actual)
            let pHost = p.asType(.float32).asArray(Float.self)
            let vHost = v.asType(.float32).asArray(Float.self)
            let expected = try FieldForgeCore.stepFlow(
                positions: [Vec3D(x: Double(pHost[0]), y: Double(pHost[1]), z: Double(pHost[2]))],
                velocities: [Vec3D(x: Double(vHost[0]), y: Double(vHost[1]), z: Double(vHost[2]))],
                dt: 1.0,
                lattice: .identity
            )
            let out = actual.asArray(Float.self)
            #expect(out.allSatisfy { $0 >= 0.0 && $0 < 1.0 && $0.isFinite })
            #expect(out[1] == 0.0 && out[1].sign == .plus)
            #expect(abs(Double(out[0]) - expected[0].x) <= 1e-5)
            #expect(abs(Double(out[1]) - expected[0].y) <= 1e-5)
            #expect(abs(Double(out[2]) - expected[0].z) <= 1e-5)
        }
    }

    @Test("SARPMLX matches FP64 core across FP32, FP16, BF16 and detaches searchScores under valueAndGrad")
    func sarpMLXParityAndStopGradient() throws {
        let lpBase = MLXArray([Float(-1.5), Float(-0.5), Float(-2.0), Float(-1.0)], [4])
        let scBase = MLXArray([Float(0.25), Float(1.5), Float(-0.5), Float(2.0)], [4])
        for dtype: DType in [.float32, .float16, .bfloat16] {
            let lp = lpBase.asType(dtype)
            let sc = scBase.asType(dtype)
            let (loss, collapsed) = try SARPMLX.amortizedLoss(policyLogProbs: lp, searchScores: sc)
            let diffLoss = SARPMLX.differentiableAmortizedLoss(policyLogProbs: lp, searchScores: sc)
            eval(loss, diffLoss)
            let lpHost = lp.asType(.float32).asArray(Float.self).map(Double.init)
            let scHost = sc.asType(.float32).asArray(Float.self).map(Double.init)
            let ref = try SARPCore.computeLoss(policyLogProbs: lpHost, searchScores: scHost)
            #expect(collapsed == ref.collapsedVariance && !collapsed)
            #expect(abs(Double(loss.item(Float.self)) - ref.loss) <= 1e-5)
            #expect(abs(Double(diffLoss.item(Float.self)) - ref.loss) <= 1e-5)
        }
        let constScores = MLXArray([Float(3.0), Float(3.0), Float(3.0), Float(3.0)], [4])
        let (collapsedLoss, isCollapsed) = try SARPMLX.amortizedLoss(policyLogProbs: lpBase, searchScores: constScores)
        eval(collapsedLoss)
        #expect(isCollapsed && collapsedLoss.item(Float.self) == 0.0)
        let gradFn = valueAndGrad({ (args: [MLXArray]) -> [MLXArray] in
            [SARPMLX.differentiableAmortizedLoss(policyLogProbs: args[0], searchScores: args[1])]
        }, argumentNumbers: [0, 1])
        let (_, grads) = gradFn([lpBase, scBase])
        eval(grads[0], grads[1])
        let lpGrad = grads[0].asArray(Float.self)
        let scoreGrad = grads[1].asArray(Float.self)
        #expect(lpGrad.contains { abs($0) > 1e-4 })
        #expect(scoreGrad.allSatisfy { $0 == 0.0 })
        let skewed = Lattice3x3(a: Vec3D(x: 1, y: 0, z: 0), b: Vec3D(x: 10, y: 1, z: 0), c: Vec3D(x: 0, y: 0, z: 1))
        let minDist = try FieldForgeCore.minimumPeriodicDistance(from: Vec3D(x: 0, y: 0.4, z: 0), to: Vec3D(x: 0, y: 0, z: 0), lattice: skewed)
        #expect(abs(minDist - 0.4) < 1e-12)
        let triclinic = Lattice3x3(a: Vec3D(x: 1, y: 0, z: 0), b: Vec3D(x: 0.5, y: 1, z: 0), c: Vec3D(x: 0.5, y: 0.5, z: 0.1))
        let triDist = try FieldForgeCore.minimumPeriodicDistance(from: Vec3D(x: 0, y: 0, z: 0.5), to: Vec3D(x: 0, y: 0, z: 0), lattice: triclinic)
        #expect(triDist <= 0.6 && triDist >= 0.05)
    }

    private func cpuReferenceMessagePass(
        features: [Float],
        weight: [Float],
        bias: [Float],
        edges: [ComplexEdge]
    ) -> [Float] {
        var summed = Array(repeating: Double(0.0), count: 8)
        var counts = Array(repeating: Double(0.0), count: 2)
        for edge in edges {
            let w = 1.0 / (1.0 + edge.distance)
            for col in 0 ..< 4 {
                summed[edge.target * 4 + col] += Double(features[edge.source * 4 + col]) * w
            }
            counts[edge.target] += 1.0
        }
        var out = Array(repeating: Float(0.0), count: 4)
        for node in 0 ..< 2 {
            let denom = max(counts[node], 1.0)
            for o in 0 ..< 2 {
                var acc = Double(bias[o])
                for col in 0 ..< 4 {
                    acc += (summed[node * 4 + col] / denom) * Double(weight[o * 4 + col])
                }
                out[node * 2 + o] = Float(acc)
            }
        }
        return out
    }
}
