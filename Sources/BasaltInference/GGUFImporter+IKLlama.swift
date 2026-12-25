import BasaltCore
import Foundation
import MLX

extension GGUFImporter {
    func guardIKLlamaSupport() throws(BasaltError) {
        if let first = file.ikLlamaTensors.first, grid == .native {
            throw .inferenceError("GGUF native: \(first.name) has ik_llama.cpp type \(first.type.name), which requires --grid affine")
        }
    }

    func importIKLlamaTensor(_ tensor: GGUFIKLlamaTensor, summary: inout Summary) throws -> ImportedTensorResult? {
        let proxy = GGUFTensor(name: tensor.name, type: .f32, dims: tensor.dims, offset: tensor.offset)
        guard let plan = layout.plan(proxy) else {
            summary.skipped.append(tensor.name)
            return nil
        }
        let rows = tensor.count / max(1, tensor.rowLength)
        let targetShape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
        let decoded = try file.ikLlamaFloats(tensor)
        let weight = applyTransform(MLXArray(decoded, targetShape), plan: plan, tensor: proxy, rows: rows)
        let base = plan.target.hasSuffix(".weight") ? String(plan.target.dropLast(".weight".count)) : plan.target
        let bits = plan.bits.map { max($0, minimumBits) }
        guard let bits, let effectiveGroup = resolvedAffineGroupSize(forColumns: weight.dim(-1)) else {
            summary.types[tensor.type.name, default: 0] += 1
            return ImportedTensorResult(arrays: [plan.target: weight.asType(.bfloat16)], native: nil, layerQuant: nil)
        }
        let (wq, scales, biases) = quantized(weight.asType(.bfloat16), groupSize: effectiveGroup, bits: bits)
        var arrays = [plan.target: wq, base + ".scales": scales]
        if let biases { arrays[base + ".biases"] = biases }
        summary.bits[bits, default: 0] += 1
        return ImportedTensorResult(arrays: arrays, native: nil, layerQuant: (base, LayerQuant(bits: bits, groupSize: effectiveGroup)))
    }
}
