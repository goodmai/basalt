import Foundation

extension ModelInspector.NF4Spec {
    private static let sideSuffixes = ["absmax", "nested_absmax", "nested_offset", "nested_quant_map", "quant_map"]

    static func parse(_ q: [String: Any], isBitsAndBytes: Bool) -> ModelInspector.PackedManifestResolution {
        if isBitsAndBytes {
            if let load8 = q["load_in_8bit"], NativePackedSpanMath.strictBool(load8) == nil { return .invalid("invalid load_in_8bit") }
            if NativePackedSpanMath.strictBool(q["load_in_8bit"]) == true { return .none }
            if let rawType = q["bnb_4bit_quant_type"] {
                guard let kind = (rawType as? String)?.lowercased() else { return .invalid("invalid bnb_4bit_quant_type") }
                if kind != "nf4" { return .none }
            }
        }
        if let rawBits = q["bits"], NativePackedSpanMath.exactInt(rawBits) != 4 { return .invalid("nf4 bits must be 4") }
        guard let blockSize = parsePositiveInt(q, keys: ["block_size", "blocksize", "bnb_4bit_blocksize", "group_size"], defaultValue: 64),
              blockSize >= 2, blockSize.isMultiple(of: 2),
              let nestedSize = parsePositiveInt(q, keys: ["nested_block_size", "nested_blocksize", "bnb_4bit_nested_blocksize"], defaultValue: 256),
              let doubleQuant = parseOptionalBool(q, keys: ["double_quant", "bnb_4bit_use_double_quant"])
        else { return .invalid("malformed nf4 parameters") }
        return .native(.nf4(ModelInspector.NF4Spec(blockSize: blockSize, useDoubleQuant: doubleQuant, nestedBlockSize: nestedSize)))
    }

    private static func parsePositiveInt(_ q: [String: Any], keys: [String], defaultValue: Int) -> Int? {
        var found: Int?
        for key in keys where q[key] != nil {
            guard let value = NativePackedSpanMath.exactInt(q[key]), value > 0 else { return nil }
            if let existing = found, existing != value { return nil }
            found = value
        }
        return found ?? defaultValue
    }

    private static func parseOptionalBool(_ q: [String: Any], keys: [String]) -> Bool?? {
        var found: Bool?
        for key in keys where q[key] != nil {
            guard let value = NativePackedSpanMath.strictBool(q[key]) else { return nil }
            if let existing = found, existing != value { return nil }
            found = value
        }
        return .some(found)
    }

    fileprivate static func nf4SideBase(for name: String) -> String? {
        for side in sideSuffixes {
            let nested = ".weight.\(side)"
            if name.hasSuffix(nested) { return String(name.dropLast(nested.count)) }
            let direct = ".\(side)"
            if name.hasSuffix(direct) { return String(name.dropLast(direct.count)) }
        }
        return nil
    }
}

extension ModelInspector.NF4Spec {
    func measure(_ tensors: [String: ModelInspector.Tensor]) -> ModelInspector.BitWidth {
        var bases = Set<String>()
        for (name, tensor) in tensors {
            if name.hasSuffix(".weight"), tensor.dtype == "U8" {
                let base = String(name.dropLast(".weight".count))
                guard !base.isEmpty else { return .invalid }
                bases.insert(base)
            } else if let base = Self.nf4SideBase(for: name) {
                guard !base.isEmpty else { return .invalid }
                bases.insert(base)
            }
        }
        guard !bases.isEmpty else { return .invalid }
        var usedDQ = false
        for base in bases.sorted() {
            guard let layerDQ = validateLayer(base, tensors: tensors) else { return .invalid }
            usedDQ = usedDQ || layerDQ
        }
        let unit = bases.count == 1 ? "layer" : "layers"
        let label = usedDQ ? "nf4 double-quant" : "nf4"
        return ModelInspector.BitWidth(
            bits: 4,
            description: "4-bit \(label) (measured over \(bases.count) packed \(unit))",
            measuredGroups: [blockSize]
        )
    }

    private func validateLayer(_ base: String, tensors: [String: ModelInspector.Tensor]) -> Bool? {
        let bytesPerBlock = blockSize / 2
        guard let weight = tensors[base + ".weight"],
              (2 ... 3).contains(weight.shape.count),
              let packedBytes = NativePackedSpanMath.verifiedElementCount(weight, allowedDTypes: ["U8"]),
              let packedCols = weight.shape.last,
              packedCols % bytesPerBlock == 0,
              packedBytes % bytesPerBlock == 0,
              let resolvedAbsmax = optionalCompanion(base, side: "absmax", in: tensors),
              let absmax = resolvedAbsmax
        else { return nil }
        let totalBlocks = packedBytes / bytesPerBlock
        let blocksPerRow = packedCols / bytesPerBlock
        guard let isDQ = resolvedDoubleQuantFlag(absmaxDType: absmax.dtype) else { return nil }
        let absmaxTypes: Set<String> = isDQ ? ["U8"] : NativePackedSpanMath.floatDTypes
        guard let absmaxCount = NativePackedSpanMath.verifiedElementCount(absmax, allowedDTypes: absmaxTypes),
              absmaxCount == totalBlocks,
              absmax.shape == [totalBlocks] || absmax.shape == Array(weight.shape.dropLast()) + [blocksPerRow],
              validateSideTensors(base, totalBlocks: totalBlocks, isDQ: isDQ, tensors: tensors)
        else { return nil }
        return isDQ
    }

    private func resolvedDoubleQuantFlag(absmaxDType: String) -> Bool? {
        switch useDoubleQuant {
        case true: absmaxDType == "U8" ? true : nil
        case false: NativePackedSpanMath.floatDTypes.contains(absmaxDType) ? false : nil
        case nil: absmaxDType == "U8"
        }
    }

    private func validateSideTensors(
        _ base: String, totalBlocks: Int, isDQ: Bool, tensors: [String: ModelInspector.Tensor]
    ) -> Bool {
        guard let nested = optionalCompanion(base, side: "nested_absmax", in: tensors),
              let offset = optionalCompanion(base, side: "nested_offset", in: tensors),
              let nestedMap = optionalCompanion(base, side: "nested_quant_map", in: tensors),
              let quantMap = optionalCompanion(base, side: "quant_map", in: tensors)
        else { return false }
        if let quantMap,
           quantMap.shape != [16]
           || NativePackedSpanMath.verifiedElementCount(quantMap, allowedDTypes: NativePackedSpanMath.floatDTypes) != 16 {
            return false
        }
        if !isDQ { return nested == nil && offset == nil && nestedMap == nil }
        return validateDoubleQuantTensors(nested: nested, offset: offset, nestedMap: nestedMap, totalBlocks: totalBlocks)
    }

    private func validateDoubleQuantTensors(
        nested: ModelInspector.Tensor?,
        offset: ModelInspector.Tensor?,
        nestedMap: ModelInspector.Tensor?,
        totalBlocks: Int
    ) -> Bool {
        guard let nested,
              let expectedNested = NativePackedSpanMath.ceilDiv(totalBlocks, by: nestedBlockSize),
              nested.shape == [expectedNested],
              NativePackedSpanMath.verifiedElementCount(nested, allowedDTypes: NativePackedSpanMath.floatDTypes) == expectedNested
        else { return false }
        if let offset,
           !(offset.shape.isEmpty || offset.shape == [1])
           || NativePackedSpanMath.verifiedElementCount(offset, allowedDTypes: NativePackedSpanMath.floatDTypes) != 1 {
            return false
        }
        if let nestedMap,
           nestedMap.shape != [256]
           || NativePackedSpanMath.verifiedElementCount(nestedMap, allowedDTypes: NativePackedSpanMath.floatDTypes) != 256 {
            return false
        }
        return true
    }

    private func optionalCompanion(_ base: String, side: String, in tensors: [String: ModelInspector.Tensor]) -> ModelInspector.Tensor?? {
        let a = tensors["\(base).weight.\(side)"]
        let b = tensors["\(base).\(side)"]
        if a != nil && b != nil { return nil }
        return .some(a ?? b)
    }
}

extension ModelInspector.QTIPSpec {
    static func parse(_ q: [String: Any]) -> Self? {
        guard let bpw = NativePackedSpanMath.finiteDouble(q["bpw"]), (1.0 ... 8.0).contains(bpw) else { return nil }
        if q["modules"] != nil && q["layers"] != nil { return nil }
        guard let modules = parseModules(q["modules"] ?? q["layers"]) else { return nil }
        return Self(bpw: bpw, modules: modules)
    }

    private static func parseModules(_ raw: Any?) -> [String: ModelInspector.QTIPModuleSpec]? {
        guard let raw else { return [:] }
        if let list = raw as? [String] {
            var out: [String: ModelInspector.QTIPModuleSpec] = [:]
            for name in list {
                guard !name.isEmpty, out[name] == nil else { return nil }
                out[name] = ModelInspector.QTIPModuleSpec(outFeatures: nil, inFeatures: nil, bpw: nil, hasBias: nil)
            }
            return out
        }
        guard !(raw is NSNull), let dict = raw as? [String: Any] else { return nil }
        var out: [String: ModelInspector.QTIPModuleSpec] = [:]
        for (name, value) in dict {
            guard !name.isEmpty, let entry = value as? [String: Any],
                  let spec = parseModuleEntry(entry)
            else { return nil }
            out[name] = spec
        }
        return out
    }

    private static func parseModuleEntry(_ entry: [String: Any]) -> ModelInspector.QTIPModuleSpec? {
        guard let outF = parseOptionalPositivePair(entry, primary: "outFeatures", alternate: "out_features"),
              let inF = parseOptionalPositivePair(entry, primary: "inFeatures", alternate: "in_features"),
              let hasBias = parseOptionalBoolPair(entry, primary: "hasBias", alternate: "has_bias")
        else { return nil }
        var layerBPW: Double?
        if let rawBPW = entry["bpw"] {
            guard let b = NativePackedSpanMath.finiteDouble(rawBPW), (1.0 ... 8.0).contains(b) else { return nil }
            layerBPW = b
        }
        return ModelInspector.QTIPModuleSpec(outFeatures: outF, inFeatures: inF, bpw: layerBPW, hasBias: hasBias)
    }

    private static func parseOptionalPositivePair(_ entry: [String: Any], primary: String, alternate: String) -> Int?? {
        var found: Int?
        for key in [primary, alternate] where entry[key] != nil {
            guard let val = NativePackedSpanMath.exactInt(entry[key]), val > 0 else { return nil }
            if let existing = found, existing != val { return nil }
            found = val
        }
        return .some(found)
    }

    private static func parseOptionalBoolPair(_ entry: [String: Any], primary: String, alternate: String) -> Bool?? {
        var found: Bool?
        for key in [primary, alternate] where entry[key] != nil {
            guard let val = NativePackedSpanMath.strictBool(entry[key]) else { return nil }
            if let existing = found, existing != val { return nil }
            found = val
        }
        return .some(found)
    }
}

extension ModelInspector.QTIPSpec {
    private static let qtipSuffixes = [".trellis", ".SU", ".SV", ".row_scales", ".tlut"]

    func measure(_ tensors: [String: ModelInspector.Tensor]) -> ModelInspector.BitWidth {
        var bases = Set<String>()
        for name in tensors.keys {
            if let suffix = Self.qtipSuffixes.first(where: { name.hasSuffix($0) }) {
                let base = String(name.dropLast(suffix.count))
                guard !base.isEmpty else { return .invalid }
                bases.insert(base)
            }
        }
        var moduleSpecs: [String: ModelInspector.QTIPModuleSpec] = [:]
        for (declared, spec) in modules {
            guard let resolved = resolveBase(declared, in: tensors), moduleSpecs[resolved] == nil else {
                return .invalid
            }
            bases.insert(resolved)
            moduleSpecs[resolved] = spec
        }
        guard !bases.isEmpty else { return .invalid }
        for base in bases.sorted() {
            guard validateModule(base, spec: moduleSpecs[base], tensors: tensors) else { return .invalid }
        }
        let unit = bases.count == 1 ? "layer" : "layers"
        return ModelInspector.BitWidth(
            bits: max(1, Int(bpw.rounded(.down))),
            description: String(format: "%.1f-bit qtip (measured over %d packed %@)", bpw, bases.count, unit),
            measuredGroups: [16]
        )
    }

    private func resolveBase(_ declared: String, in tensors: [String: ModelInspector.Tensor]) -> String? {
        for candidate in LayerPathCandidates.candidates(for: declared) {
            if tensors[candidate + ".trellis"] != nil || tensors[candidate + ".weight"] != nil
                || tensors[candidate + ".row_scales"] != nil || tensors[candidate + ".SU"] != nil {
                return candidate
            }
        }
        return nil
    }

    private func validateModule(
        _ base: String, spec: ModelInspector.QTIPModuleSpec?, tensors: [String: ModelInspector.Tensor]
    ) -> Bool {
        let hasTrellis = tensors[base + ".trellis"] != nil || tensors[base + ".SU"] != nil || tensors[base + ".SV"] != nil
        let ok = hasTrellis
            ? validateTrellisModule(base, spec: spec, tensors: tensors)
            : validateNativeModule(base, spec: spec, tensors: tensors)
        guard ok else { return false }
        if spec?.hasBias == true {
            guard let bias = tensors[base + ".bias"], bias.shape.count == 1,
                  let count = NativePackedSpanMath.verifiedElementCount(bias, allowedDTypes: NativePackedSpanMath.floatDTypes),
                  spec?.outFeatures.map({ $0 == count }) ?? true
            else { return false }
        }
        return true
    }

    private func validateTrellisModule(
        _ base: String, spec: ModelInspector.QTIPModuleSpec?, tensors: [String: ModelInspector.Tensor]
    ) -> Bool {
        guard let trellis = tensors[base + ".trellis"],
              (2 ... 3).contains(trellis.shape.count),
              NativePackedSpanMath.verifiedElementCount(trellis, allowedDTypes: NativePackedSpanMath.packedIntDTypes) != nil,
              let scales = tensors[base + ".scales"] ?? tensors[base + ".row_scales"],
              (1 ... 2).contains(scales.shape.count),
              NativePackedSpanMath.verifiedElementCount(scales, allowedDTypes: NativePackedSpanMath.floatDTypes) != nil,
              let su = tensors[base + ".SU"], su.shape.count == 1,
              let inDim = NativePackedSpanMath.verifiedElementCount(su, allowedDTypes: NativePackedSpanMath.signDTypes),
              let sv = tensors[base + ".SV"], sv.shape.count == 1,
              let outDim = NativePackedSpanMath.verifiedElementCount(sv, allowedDTypes: NativePackedSpanMath.signDTypes)
        else { return false }
        guard outDim % trellis.shape[0] == 0,
              (trellis.shape.count == 2 || inDim % trellis.shape[1] == 0),
              (scales.shape[0] == 1 || outDim % scales.shape[0] == 0),
              (scales.shape.count == 1 || scales.shape[1] == 1 || inDim % scales.shape[1] == 0),
              spec?.outFeatures.map({ $0 == outDim }) ?? true,
              spec?.inFeatures.map({ $0 == inDim }) ?? true
        else { return false }
        if let tlut = tensors[base + ".tlut"] {
            guard (1 ... 2).contains(tlut.shape.count),
                  NativePackedSpanMath.verifiedElementCount(tlut, allowedDTypes: NativePackedSpanMath.floatDTypes) != nil
            else { return false }
        }
        return true
    }

    private func validateNativeModule(
        _ base: String, spec: ModelInspector.QTIPModuleSpec?, tensors: [String: ModelInspector.Tensor]
    ) -> Bool {
        guard let weight = tensors[base + ".weight"], weight.shape.count == 2,
              NativePackedSpanMath.verifiedElementCount(weight, allowedDTypes: ["U32"]) != nil,
              let scales = tensors[base + ".row_scales"], scales.shape == [weight.shape[0]],
              NativePackedSpanMath.verifiedElementCount(scales, allowedDTypes: NativePackedSpanMath.floatDTypes) != nil
        else { return false }
        if let outF = spec?.outFeatures, let inF = spec?.inFeatures {
            guard outF % 16 == 0, inF % 16 == 0, weight.shape[0] == outF / 16 else { return false }
            let rate = spec?.bpw ?? bpw
            if let wordsPerTile = Self.nativeWordsPerTile(rate) {
                guard weight.shape[1] % wordsPerTile == 0, weight.shape[1] / wordsPerTile == inF / 16 else { return false }
            }
        }
        if let tlut = tensors[base + ".tlut"] {
            guard tlut.shape == [512, 2],
                  NativePackedSpanMath.verifiedElementCount(tlut, allowedDTypes: NativePackedSpanMath.floatDTypes) != nil
            else { return false }
        }
        return true
    }

    private static func nativeWordsPerTile(_ rate: Double) -> Int? {
        switch rate {
        case 2.0: 16
        case 2.5: 20
        case 3.0: 24
        default: nil
        }
    }
}

extension ModelInspector.TFQ6Spec {
    private static let payloadSuffixes = [".words", ".indices", ".signs", ".su", ".sv"]

    static func parse(_ q: [String: Any]) -> Self? {
        guard let rx2 = NativePackedSpanMath.exactInt(q["rate_x2"]),
              TFQ6Constants.validRatesX2.contains(rx2)
        else { return nil }
        if let rawBits = q["bits"], NativePackedSpanMath.exactInt(rawBits) != max(1, rx2 / 2) { return nil }
        if let rawBPW = q["bpw"] {
            guard let bpw = NativePackedSpanMath.finiteDouble(rawBPW), abs(bpw - Double(rx2) * 0.5) <= 1e-6 else { return nil }
        }
        if let rawGroup = q["group_size"], NativePackedSpanMath.exactInt(rawGroup) != 128 { return nil }
        return Self(rateX2: rx2)
    }

    func measure(_ tensors: [String: ModelInspector.Tensor]) -> ModelInspector.BitWidth {
        var bases = Set<String>()
        for name in tensors.keys {
            if let suffix = Self.payloadSuffixes.first(where: { name.hasSuffix($0) }) {
                let base = String(name.dropLast(suffix.count))
                guard !base.isEmpty else { return .invalid }
                bases.insert(base)
            } else if name.hasSuffix(".scales") {
                let base = String(name.dropLast(".scales".count))
                if !base.isEmpty, tensors[base + ".weight"] == nil { bases.insert(base) }
            }
        }
        guard !bases.isEmpty else { return .invalid }
        let bytesPerTile = 1024 * rateX2
        for base in bases.sorted() {
            guard validateLayer(base, bytesPerTile: bytesPerTile, tensors: tensors) else { return .invalid }
        }
        let unit = bases.count == 1 ? "layer" : "layers"
        return ModelInspector.BitWidth(
            bits: max(1, rateX2 / 2),
            description: String(format: "%.1f-bit tfq6 (measured over %d packed %@)", bpw, bases.count, unit),
            measuredGroups: [128]
        )
    }

    private struct TFQ6TileLayout {
        let bytesPerTile: Int
        let totalTiles: Int
        let leading: [Int]
        let nbr: Int
        let nbc: Int
    }

    private func validateLayer(
        _ base: String, bytesPerTile: Int, tensors: [String: ModelInspector.Tensor]
    ) -> Bool {
        guard let scales = tensors[base + ".scales"],
              (2 ... 3).contains(scales.shape.count),
              let totalTiles = NativePackedSpanMath.verifiedElementCount(scales, allowedDTypes: NativePackedSpanMath.floatDTypes)
        else { return false }
        let layout = TFQ6TileLayout(
            bytesPerTile: bytesPerTile,
            totalTiles: totalTiles,
            leading: Array(scales.shape.dropLast(2)),
            nbr: scales.shape[scales.shape.count - 2],
            nbc: scales.shape[scales.shape.count - 1]
        )
        guard validateEquilibration(tensors[base + ".su"], leading: layout.leading, blocks: layout.nbc),
              validateEquilibration(tensors[base + ".sv"], leading: layout.leading, blocks: layout.nbr)
        else { return false }
        let words = tensors[base + ".words"]
        let indices = tensors[base + ".indices"]
        guard (words != nil) != (indices != nil), let payload = words ?? indices else { return false }
        let allowed: Set<String> = words != nil ? ["U32", "U8"] : ["U8", "U16", "U32"]
        guard !payload.shape.isEmpty,
              NativePackedSpanMath.verifiedElementCount(payload, allowedDTypes: allowed) != nil
        else { return false }
        return validateSignAndPayload(payload: payload, signs: tensors[base + ".signs"], layout: layout)
    }

    private func validateSignAndPayload(
        payload: ModelInspector.Tensor,
        signs: ModelInspector.Tensor?,
        layout: TFQ6TileLayout
    ) -> Bool {
        guard let signs else {
            return payload.byteSpan % layout.bytesPerTile == 0 && payload.byteSpan / layout.bytesPerTile == layout.totalTiles
        }
        guard !signs.shape.isEmpty,
              NativePackedSpanMath.verifiedElementCount(signs, allowedDTypes: NativePackedSpanMath.tfq6SignDTypes) != nil
        else { return false }
        let (combined, overflow) = payload.byteSpan.addingReportingOverflow(signs.byteSpan)
        if !overflow, combined % layout.bytesPerTile == 0, combined / layout.bytesPerTile == layout.totalTiles { return true }
        let matchesPayload = payload.byteSpan % layout.bytesPerTile == 0 && payload.byteSpan / layout.bytesPerTile == layout.totalTiles
        let matchesSignVec = validateEquilibration(signs, leading: layout.leading, blocks: layout.nbr)
            || validateEquilibration(signs, leading: layout.leading, blocks: layout.nbc)
        return matchesPayload && matchesSignVec
    }

    private func validateEquilibration(_ tensor: ModelInspector.Tensor?, leading: [Int], blocks: Int) -> Bool {
        guard let tensor else { return true }
        guard tensor.shape.count == leading.count + 1,
              Array(tensor.shape.dropLast()) == leading,
              let dim = tensor.shape.last, dim % 128 == 0, dim / 128 == blocks,
              NativePackedSpanMath.verifiedElementCount(tensor, allowedDTypes: NativePackedSpanMath.tfq6SignDTypes) != nil
        else { return false }
        return true
    }
}

extension ModelInspector.StrataSKSpec {
    static func parse(_ q: [String: Any]) -> Self? {
        guard let bpw = NativePackedSpanMath.finiteDouble(q["bpw"]), (1.5 ... 8.5).contains(bpw) else { return nil }
        var code = StrataSKSuperblockFormat.nearest(forBPW: bpw)
        if let rawCode = q["sk_code"] {
            guard let text = rawCode as? String, let parsed = StrataSKSuperblockFormat(configName: text),
                  abs(parsed.effectiveBitsPerWeight - bpw) <= abs(code.effectiveBitsPerWeight - bpw)
            else { return nil }
            code = parsed
        }
        var fwhtBlock: Int?
        if let rawBlock = q["fwht_block"] {
            guard let block = NativePackedSpanMath.exactInt(rawBlock),
                  block > 0, block <= 4096, (block & (block - 1)) == 0
            else { return nil }
            fwhtBlock = block
        }
        return Self(bpw: bpw, code: code, fwhtBlock: fwhtBlock)
    }

    func measure(_ tensors: [String: ModelInspector.Tensor]) -> ModelInspector.BitWidth {
        var bases = Set<String>()
        for (name, tensor) in tensors {
            if let base = candidateBase(name: name, tensor: tensor, tensors: tensors) {
                guard !base.isEmpty else { return .invalid }
                bases.insert(base)
            }
        }
        guard !bases.isEmpty else { return .invalid }
        guard bases.allSatisfy({ validateLayer($0, tensors: tensors) }) else { return .invalid }
        let unit = bases.count == 1 ? "layer" : "layers"
        return ModelInspector.BitWidth(
            bits: code.nominalBits,
            description: String(
                format: "%.2f-bit strata-sk (measured over %d packed %@)", code.effectiveBitsPerWeight, bases.count, unit
            ),
            measuredGroups: [StrataSKSuperblockFormat.superblockElements]
        )
    }

    private func candidateBase(
        name: String, tensor: ModelInspector.Tensor, tensors: [String: ModelInspector.Tensor]
    ) -> String? {
        for suffix in [".sk_codes", ".codes", ".sk_scales"] where name.hasSuffix(suffix) {
            return String(name.dropLast(suffix.count))
        }
        if name.hasSuffix(".weight"), tensor.dtype == "U8" {
            return String(name.dropLast(".weight".count))
        }
        if name.hasSuffix(".scales") {
            let base = String(name.dropLast(".scales".count))
            if tensors[base + ".weight"] == nil || tensors[base + ".weight"]?.dtype == "U8" { return base }
        }
        return nil
    }

    private func validateLayer(_ base: String, tensors: [String: ModelInspector.Tensor]) -> Bool {
        let rawCodes = tensors[base + ".codes"]
        let skCodes = tensors[base + ".sk_codes"]
        let rawScales = tensors[base + ".scales"]
        let skScales = tensors[base + ".sk_scales"]
        if (rawCodes != nil && skCodes != nil) || (rawScales != nil && skScales != nil) { return false }
        let scales = rawScales ?? skScales
        let weight = tensors[base + ".weight"]
        if let codes = rawCodes ?? skCodes {
            return weight == nil && validateSplitLayer(codes: codes, scales: scales)
        }
        return validatePackedWeightLayer(weight: weight, scales: scales)
    }

    private func validateSplitLayer(
        codes: ModelInspector.Tensor, scales: ModelInspector.Tensor?
    ) -> Bool {
        guard let scales,
              (2 ... 3).contains(codes.shape.count),
              codes.shape.count == scales.shape.count,
              codes.shape.dropLast() == scales.shape.dropLast(),
              let codeRowBytes = NativePackedSpanMath.rowByteSpan(codes, allowedDTypes: ["U8", "U32"]),
              NativePackedSpanMath.verifiedElementCount(scales, allowedDTypes: NativePackedSpanMath.strataScaleDTypes) != nil,
              let scaleCols = scales.shape.last
        else { return false }
        return matchesStrataRow(codeRowBytes: codeRowBytes, scaleCols: scaleCols)
    }

    private func validatePackedWeightLayer(
        weight: ModelInspector.Tensor?, scales: ModelInspector.Tensor?
    ) -> Bool {
        guard let weight,
              (2 ... 3).contains(weight.shape.count),
              let rowBytes = NativePackedSpanMath.rowByteSpan(weight, allowedDTypes: ["U8"]),
              rowBytes % code.superblockBytes == 0
        else { return false }
        guard let scales else { return true }
        guard scales.shape.count == weight.shape.count,
              scales.shape.dropLast() == weight.shape.dropLast(),
              NativePackedSpanMath.verifiedElementCount(scales, allowedDTypes: NativePackedSpanMath.strataScaleDTypes) != nil,
              let scaleCols = scales.shape.last
        else { return false }
        return matchesScaleCount(scaleCols, superblocks: rowBytes / code.superblockBytes)
    }

    private func matchesStrataRow(codeRowBytes: Int, scaleCols: Int) -> Bool {
        if codeRowBytes % code.payloadBytesPerSuperblock == 0,
           matchesScaleCount(scaleCols, superblocks: codeRowBytes / code.payloadBytesPerSuperblock) {
            return true
        }
        return codeRowBytes % code.superblockBytes == 0
            && matchesScaleCount(scaleCols, superblocks: codeRowBytes / code.superblockBytes)
    }

    private func matchesScaleCount(_ scaleCols: Int, superblocks: Int) -> Bool {
        superblocks > 0 && (scaleCols == superblocks || (scaleCols % 4 == 0 && scaleCols / 4 == superblocks))
    }
}
