import Foundation
import MLX

public struct SKExpertDescriptor: Sendable, Equatable {
    public let offsetBytes: UInt64
    public let guCode: SKCode
    public let dnCode: SKCode
    public let dnOffsetBytes: UInt32
    public let bodyBytes: UInt32

    public init(offsetBytes: UInt64, guCode: SKCode, dnCode: SKCode, dnOffsetBytes: UInt32, bodyBytes: UInt32) {
        self.offsetBytes = offsetBytes
        self.guCode = guCode
        self.dnCode = dnCode
        self.dnOffsetBytes = dnOffsetBytes
        self.bodyBytes = bodyBytes
    }
}

public struct SKExpertWeightsInput: Sendable {
    public let gate: [Float]
    public let up: [Float]
    public let down: [Float]
    public let sxd: [Float]?
    public let guCode: SKCode
    public let dnCode: SKCode

    public init(gate: [Float], up: [Float], down: [Float], sxd: [Float]? = nil, guCode: SKCode, dnCode: SKCode) {
        self.gate = gate; self.up = up; self.down = down
        self.sxd = sxd; self.guCode = guCode; self.dnCode = dnCode
    }
}

public struct SKMoEGeometry: Sendable, Equatable {
    public let modelDim: Int
    public let hiddenDim: Int
    public let hasSxd: Bool
    public let applyFWHT128: Bool

    public init(modelDim: Int, hiddenDim: Int, hasSxd: Bool = true, applyFWHT128: Bool = true) {
        self.modelDim = modelDim; self.hiddenDim = hiddenDim
        self.hasSxd = hasSxd; self.applyFWHT128 = applyFWHT128
    }
}

public struct SKMoEWeightsPack: Sendable {
    public let blob: [UInt8]
    public let descriptors: [SKExpertDescriptor]
    public let modelDim: Int
    public let hiddenDim: Int
    public let hasSxd: Bool

    public static func pack(
        experts: [SKExpertWeightsInput],
        modelDim: Int,
        hiddenDim: Int,
        hasSxd: Bool
    ) -> SKMoEWeightsPack {
        precondition(modelDim > 0 && modelDim.isMultiple(of: 256))
        precondition(hiddenDim > 0 && hiddenDim.isMultiple(of: 256))
        var blob: [UInt8] = []
        var descriptors: [SKExpertDescriptor] = []
        for expert in experts {
            let off = UInt64(blob.count)
            if hasSxd {
                let sxdArr = expert.sxd ?? [Float](repeating: 1.0, count: hiddenDim)
                for v in sxdArr {
                    let bits = Float16(v).bitPattern
                    blob.append(UInt8(bits & 0xFF))
                    blob.append(UInt8(bits >> 8))
                }
            }
            let gateBytes = SKSuperblockCodec.encodeMatrix(expert.gate, rows: hiddenDim, cols: modelDim, code: expert.guCode)
            let upBytes = SKSuperblockCodec.encodeMatrix(expert.up, rows: hiddenDim, cols: modelDim, code: expert.guCode)
            blob.append(contentsOf: gateBytes)
            blob.append(contentsOf: upBytes)
            let dnOff = UInt32(blob.count - Int(off))
            let dnBytes = SKSuperblockCodec.encodeMatrix(expert.down, rows: modelDim, cols: hiddenDim, code: expert.dnCode)
            blob.append(contentsOf: dnBytes)
            let bodyBytes = UInt32(blob.count - Int(off))
            descriptors.append(SKExpertDescriptor(
                offsetBytes: off, guCode: expert.guCode, dnCode: expert.dnCode, dnOffsetBytes: dnOff, bodyBytes: bodyBytes))
        }
        return SKMoEWeightsPack(blob: blob, descriptors: descriptors, modelDim: modelDim, hiddenDim: hiddenDim, hasSxd: hasSxd)
    }

    public func descriptorArray() -> MLXArray {
        let words = descriptors.flatMap { d -> [UInt32] in
            [
                UInt32(d.offsetBytes & 0xFFFF_FFFF),
                UInt32(d.offsetBytes >> 32),
                UInt32(d.guCode.rawValue),
                UInt32(d.dnCode.rawValue),
                d.dnOffsetBytes,
            ]
        }
        return MLXArray(words, [descriptors.count, 5])
    }
}

public struct SKMoERequest {
    public let x: MLXArray
    public let expertIDs: MLXArray
    public let expertWeights: MLXArray
    public let weightsBlob: MLXArray
    public let descriptors: [SKExpertDescriptor]
    public let geometry: SKMoEGeometry

    public var modelDim: Int { geometry.modelDim }
    public var hiddenDim: Int { geometry.hiddenDim }
    public var hasSxd: Bool { geometry.hasSxd }
    public var applyFWHT128: Bool { geometry.applyFWHT128 }

    public init(
        x: MLXArray, expertIDs: MLXArray, expertWeights: MLXArray,
        weightsBlob: MLXArray, descriptors: [SKExpertDescriptor], geometry: SKMoEGeometry
    ) {
        self.x = x; self.expertIDs = expertIDs; self.expertWeights = expertWeights
        self.weightsBlob = weightsBlob; self.descriptors = descriptors; self.geometry = geometry
    }
}

public enum BasaltSKSuperblockMoEKernel {
    private static let gateUpKernel = MLXFast.metalKernel(
        name: "basalt_sk_moe_gu",
        inputNames: ["weights", "x", "expert_ids", "desc", "dims"],
        outputNames: ["hidden"],
        source: BasaltSKSuperblockMoEMSL.gateUpSwiGLUSource,
        header: BasaltSKSuperblockMoEMSL.header,
        ensureRowContiguous: true
    )

    private static let downCombineKernel = MLXFast.metalKernel(
        name: "basalt_sk_moe_down_combine",
        inputNames: ["weights", "hidden", "expert_ids", "expert_weights", "desc", "dims"],
        outputNames: ["out"],
        source: BasaltSKSuperblockMoEMSL.downCombineSource,
        header: BasaltSKSuperblockMoEMSL.header,
        ensureRowContiguous: true
    )

    public static func forward(_ req: SKMoERequest, useMetal: Bool = true) -> MLXArray {
        let tokens = req.x.dim(0)
        let topK = req.expertIDs.dim(1)
        guard tokens > 0, topK > 0, req.modelDim > 0, req.hiddenDim > 0 else {
            return MLXArray.zeros([max(0, tokens), max(0, req.modelDim)], dtype: req.x.dtype)
        }
        guard useMetal, Device.defaultDevice() == .gpu,
              req.modelDim.isMultiple(of: 256), req.hiddenDim.isMultiple(of: 256)
        else {
            return referenceForward(req)
        }
        let xRot = req.applyFWHT128 ? BasaltMetalSubstrate.fwht128(req.x.asType(.float32)) : req.x.asType(.float32)
        let pairs = tokens * topK
        let descArr = packDescriptorArray(req.descriptors)
        let guDims = MLXArray([
            UInt32(req.modelDim), UInt32(req.hiddenDim), UInt32(topK),
            req.hasSxd ? 1 : 0, req.applyFWHT128 ? 1 : 0, UInt32(req.descriptors.count), 0, 0,
        ])
        let hiddenBlocks = req.hiddenDim / 128
        let gx = (hiddenBlocks + 3) / 4
        let hidden = gateUpKernel(
            [padMin8U8(req.weightsBlob), contiguous(xRot), padMin8I32(req.expertIDs), padMin8U32(descArr), guDims],
            grid: (gx * 128, pairs, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[pairs, req.hiddenDim]],
            outputDTypes: [.float32]
        )[0]
        let dnDims = MLXArray([
            UInt32(req.modelDim), UInt32(req.hiddenDim), UInt32(topK), UInt32(req.descriptors.count), 0, 0, 0, 0,
        ])
        let outGroups = (req.modelDim + 3) / 4
        return downCombineKernel(
            [
                padMin8U8(req.weightsBlob), hidden, padMin8I32(req.expertIDs),
                padMin8F32(req.expertWeights), padMin8U32(descArr), dnDims,
            ],
            template: [("OutT", req.x.dtype)],
            grid: (outGroups * 128, tokens, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[tokens, req.modelDim]],
            outputDTypes: [req.x.dtype]
        )[0]
    }

    public static func referenceForward(_ req: SKMoERequest) -> MLXArray {
        let tokens = req.x.dim(0)
        let topK = req.expertIDs.dim(1)
        let (xArr, idsArr, wArr, blobArr) = evalInputs(req)
        let xHost = xArr.asArray(Float.self)
        let idsHost = idsArr.asArray(Int32.self)
        let wHost = wArr.asArray(Float.self)
        let blob = blobArr.asArray(UInt8.self)
        let xEff = req.applyFWHT128 ? BasaltMetalSubstrate.cpuHadamardBlock(xHost, scale: [1.0], blockSize: 128) : xHost
        var out = [Float](repeating: 0, count: tokens * req.modelDim)
        for t in 0 ..< tokens {
            let xSlice = Array(xEff[(t * req.modelDim) ..< ((t + 1) * req.modelDim)])
            for sl in 0 ..< topK {
                let p = t * topK + sl
                let eid = Int(idsHost[p])
                let score = wHost[p]
                guard eid >= 0, eid < req.descriptors.count, score.isFinite else { continue }
                let yExpert = evalSingleExpertCPU(
                    xSlice: xSlice, blob: blob, desc: req.descriptors[eid], req: req)
                for r in 0 ..< req.modelDim where yExpert[r].isFinite {
                    out[t * req.modelDim + r] += score * yExpert[r]
                }
            }
        }
        return MLXArray(out, [tokens, req.modelDim]).asType(req.x.dtype)
    }

    private static func evalInputs(_ req: SKMoERequest) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        let xArr = contiguous(req.x.asType(.float32))
        let idsArr = contiguous(req.expertIDs.asType(.int32))
        let wArr = contiguous(req.expertWeights.asType(.float32))
        let blobArr = contiguous(req.weightsBlob.asType(.uint8))
        eval(xArr, idsArr, wArr, blobArr)
        return (xArr, idsArr, wArr, blobArr)
    }

    private static func evalSingleExpertCPU(
        xSlice: [Float], blob: [UInt8], desc: SKExpertDescriptor, req: SKMoERequest
    ) -> [Float] {
        let (modelDim, hiddenDim, hasSxd, applyFWHT128) = (req.modelDim, req.hiddenDim, req.hasSxd, req.applyFWHT128)
        let base = Int(desc.offsetBytes)
        let sxdBytes = hasSxd ? hiddenDim * 2 : 0
        let guRowBytes = (modelDim / 256) * desc.guCode.superblockBytes
        let guMatrixBytes = hiddenDim * guRowBytes
        let gateW = SKSuperblockCodec.dequantizeMatrix(
            Array(blob[(base + sxdBytes) ..< (base + sxdBytes + guMatrixBytes)]),
            rows: hiddenDim, cols: modelDim, code: desc.guCode)
        let upW = SKSuperblockCodec.dequantizeMatrix(
            Array(blob[(base + sxdBytes + guMatrixBytes) ..< (base + sxdBytes + 2 * guMatrixBytes)]),
            rows: hiddenDim, cols: modelDim, code: desc.guCode)
        var act = [Float](repeating: 0, count: hiddenDim)
        for h in 0 ..< hiddenDim {
            var g: Float = 0, u: Float = 0
            for k in 0 ..< modelDim {
                g += gateW[h * modelDim + k] * xSlice[k]
                u += upW[h * modelDim + k] * xSlice[k]
            }
            var a = (g / (1.0 + exp(-g))) * u
            if hasSxd {
                let sxdBits = UInt16(blob[base + 2 * h]) | (UInt16(blob[base + 2 * h + 1]) << 8)
                let sd = Float(Float16(bitPattern: sxdBits))
                a = sd != 0 ? a / sd : 0
            }
            act[h] = a
        }
        let actEff = applyFWHT128 ? BasaltMetalSubstrate.cpuHadamardBlock(act, scale: [1.0], blockSize: 128) : act
        let dnStart = base + Int(desc.dnOffsetBytes)
        let dnBytes = modelDim * (hiddenDim / 256) * desc.dnCode.superblockBytes
        let dnW = SKSuperblockCodec.dequantizeMatrix(
            Array(blob[dnStart ..< (dnStart + dnBytes)]),
            rows: modelDim, cols: hiddenDim, code: desc.dnCode)
        return (0 ..< modelDim).map { r in
            (0 ..< hiddenDim).reduce(Float(0)) { $0 + dnW[r * hiddenDim + $1] * actEff[$1] }
        }
    }

    private static func packDescriptorArray(_ descriptors: [SKExpertDescriptor]) -> MLXArray {
        let words = descriptors.flatMap { d -> [UInt32] in
            [
                UInt32(d.offsetBytes & 0xFFFF_FFFF), UInt32(d.offsetBytes >> 32),
                UInt32(d.guCode.rawValue), UInt32(d.dnCode.rawValue), d.dnOffsetBytes,
            ]
        }
        return MLXArray(words, [descriptors.count, 5])
    }

    private static func padMin8U8(_ a: MLXArray) -> MLXArray {
        let flat = contiguous(a.dtype == .uint8 ? a : a.asType(.uint8)).reshaped(-1)
        return flat.size < 8 ? concatenated([flat, MLXArray.zeros([8 - flat.size], dtype: .uint8)], axis: 0) : flat
    }

    private static func padMin8I32(_ a: MLXArray) -> MLXArray {
        let flat = contiguous(a.dtype == .int32 ? a : a.asType(.int32)).reshaped(-1)
        return flat.size < 8 ? concatenated([flat, MLXArray.zeros([8 - flat.size], dtype: .int32)], axis: 0) : flat
    }

    private static func padMin8U32(_ a: MLXArray) -> MLXArray {
        let flat = contiguous(a.dtype == .uint32 ? a : a.asType(.uint32)).reshaped(-1)
        return flat.size < 8 ? concatenated([flat, MLXArray.zeros([8 - flat.size], dtype: .uint32)], axis: 0) : flat
    }

    private static func padMin8F32(_ a: MLXArray) -> MLXArray {
        let flat = contiguous(a.dtype == .float32 ? a : a.asType(.float32)).reshaped(-1)
        return flat.size < 8 ? concatenated([flat, MLXArray.zeros([8 - flat.size], dtype: .float32)], axis: 0) : flat
    }
}
