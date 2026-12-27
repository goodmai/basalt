import BasaltAppCore
import BasaltCore
import SwiftUI

public struct ConvertModelSheet: View {
    let store: LibraryStore
    @Environment(\.glassSurfacePolicy) private var policy

    public init(store: LibraryStore) {
        self.store = store
    }

    public var body: some View {
        if let draft = store.state.convertDraft {
            VStack(alignment: .leading, spacing: 16) {
                header(draft)
                Divider()
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        targetSection(draft)
                        planCard(draft)
                        adapterSection(draft)
                        pvTuneSection(draft)
                        qatAuditSection(draft)
                        outputSection(draft)
                    }
                    .padding(.vertical, 2)
                }
                Divider()
                footer(draft)
            }
            .padding(20)
            .frame(width: 560, height: 670)
        }
    }

    private func header(_ draft: ConversionDraft) -> some View {
        HStack(alignment: .center, spacing: 12) {
            Image(systemName: "arrow.triangle.2.circlepath.circle.fill")
                .font(.title2)
                .foregroundStyle(.tint)
            VStack(alignment: .leading, spacing: 3) {
                Text("Convert & PV-Tune Model")
                    .font(.headline)
                HStack(spacing: 8) {
                    Text(draft.sourceId)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    if let srcFmt = draft.plan?.sourceFormat {
                        Text(srcFmt)
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Color.accentColor.opacity(0.16), in: .capsule)
                    }
                    Text(ByteCountFormatter.string(fromByteCount: draft.sourceBytes, countStyle: .file))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
        }
    }

    private func targetSection(_ draft: ConversionDraft) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Target Quantization")
                .font(.subheadline.weight(.semibold))
            HStack {
                Text("Format Family")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                Spacer()
                Menu {
                    ForEach(ConversionTargetFamily.allCases) { fam in
                        Button(LocalizedStringKey(fam.title)) {
                            var next = draft
                            next.family = fam
                            next.refreshSuggestedOutputId()
                            store.send(.updateConvertDraft(next))
                        }
                    }
                } label: {
                    menuPillLabel(LocalizedStringKey(draft.family.title))
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }
            targetParameters(draft)
            Picker("Container Format", selection: binding(draft, \.containerFormat, refreshOutput: true)) {
                Text("Safetensors").tag(ModelContainerFormat.safetensors)
                if ![.hiFloat4, .tfq, .fp8E4M3, .fp8E5M2, .mxfp8, .mxfp6E3M2, .mxfp6E2M3, .ggufKQuant].contains(draft.family) {
                    Text("BSLT (.bslt)").tag(ModelContainerFormat.bslt)
                    Text("Strata (.strata)").tag(ModelContainerFormat.strata)
                }
            }
            .pickerStyle(.segmented)
            .disabled([.hiFloat4, .tfq, .fp8E4M3, .fp8E5M2, .mxfp8, .mxfp6E3M2, .mxfp6E2M3, .ggufKQuant].contains(draft.family))
        }
        .padding(12)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
    }
}

extension ConvertModelSheet {
    @ViewBuilder
    fileprivate func targetParameters(_ draft: ConversionDraft) -> some View {
        switch draft.family {
        case .macaq:
            Toggle("Use OCP MXFP4 Microscaling (E2M1 + E8M0)", isOn: binding(draft, \.useMXFP4InMACaQ, refreshOutput: true))
            if !draft.useMXFP4InMACaQ {
                bitAndGroupPickers(draft, bitOptions: draft.supportedBits)
            }
            hadamardBlockPicker(draft)
        case .macaqLearnedLevels:
            groupSizePicker(draft)
            hadamardBlockPicker(draft)
        case .macaqVectorCodebook:
            macaqVectorCodebookParameters(draft)
        case .macaqMoE:
            VStack(alignment: .leading, spacing: 4) {
                Text("Target Budget: \(String(format: "%.2f", draft.moeBudgetBPW)) bpw")
                    .font(.caption)
                Slider(value: binding(draft, \.moeBudgetBPW, refreshOutput: true), in: 2.0 ... 4.0, step: 0.1)
            }
            hadamardBlockPicker(draft)
        case .flatQuant:
            bitAndGroupPickers(draft, bitOptions: draft.supportedBits)
        case .lirQuant:
            bitAndGroupPickers(draft, bitOptions: draft.supportedBits)
            lirSubspacePicker(draft)
        case .affine:
            bitAndGroupPickers(draft, bitOptions: draft.supportedBits)
            recipePicker(draft)
        case .nf4:
            groupSizePicker(draft)
            recipePicker(draft)
        case .mxfp4, .nvfp4:
            recipePicker(draft)
        case .qtip, .qtipBudget, .gsqRCO, .strataSK, .tfq, .ggufQ2_0, .ggufKQuant, .d4s4, .hiFloat4, .fp8E4M3, .fp8E5M2, .mxfp8, .mxfp6E3M2, .mxfp6E2M3, .dense, .gaugeRoPE, .tucker3dGaugeRoPE:
            rateBudgetAndKVParameters(draft)
        case .lamqTrellis, .lamqLloydMax, .lamqNested4:
            lamqParameters(draft)
        }
    }
}

extension ConvertModelSheet {
    @ViewBuilder
    private func rateBudgetAndKVParameters(_ draft: ConversionDraft) -> some View {
        switch draft.family {
        case .fp8E4M3, .fp8E5M2:
            Picker(
                LocalizedStringKey("convert.fp8.granularity"),
                selection: binding(draft, \.fp8Granularity, refreshOutput: true)
            ) {
                Text(LocalizedStringKey("convert.fp8.granularity.channel")).tag(FP8ScaleGranularity.perChannel)
                Text(LocalizedStringKey("convert.fp8.granularity.tensor")).tag(FP8ScaleGranularity.perTensor)
            }
            .pickerStyle(.segmented)
        case .qtip:
            Picker("Trellis Rate", selection: binding(draft, \.qtipRate, refreshOutput: true)) {
                Text("2.0 bpw").tag(2.0)
                Text("2.5 bpw").tag(2.5)
                Text("3.0 bpw").tag(3.0)
            }
            .pickerStyle(.segmented)
        case .qtipBudget, .gsqRCO:
            VStack(alignment: .leading, spacing: 4) {
                Text("Target Budget: \(String(format: "%.2f", draft.budgetBPW)) bpw")
                    .font(.caption)
                Slider(value: binding(draft, \.budgetBPW, refreshOutput: true), in: 2.0 ... 4.0, step: 0.25)
            }
        case .strataSK:
            strataSKParameters(draft)
        case .ggufKQuant:
            ggufKQuantParameters(draft)
        case .tfq:
            VStack(alignment: .leading, spacing: 4) {
                Text(String(format: NSLocalizedString("TFQ Rate: %@ bpw", comment: ""), String(format: "%.1f", draft.tfqBPW)))
                    .font(.caption)
                Slider(value: binding(draft, \.tfqBPW, refreshOutput: true), in: 0.5 ... 6.0, step: 0.5)
                Text(NSLocalizedString("Zero-LUT pure-ALU exact int8 trellis (TFP6 v6, all 12 rates 0.5–6.0 bpw). Supports RTN and SINQ (Sinkhorn su/sv).", comment: ""))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                recipePicker(draft)
            }
        case .dense:
            Picker("Precision", selection: binding(draft, \.denseFP16, refreshOutput: true)) {
                Text("BF16").tag(false)
                Text("FP16").tag(true)
            }
            .pickerStyle(.segmented)
        case .ggufQ2_0, .d4s4, .hiFloat4, .mxfp8, .mxfp6E3M2, .mxfp6E2M3, .gaugeRoPE:
            fixedCaptionParameters(draft)
        case .tucker3dGaugeRoPE:
            tucker3dGaugeRoPEParameters(draft)
        default:
            EmptyView()
        }
    }

    @ViewBuilder
    private func tucker3dGaugeRoPEParameters(_ draft: ConversionDraft) -> some View {
        Picker("Latent KV Heads", selection: binding(draft, \.tuckerLatentHeads, refreshOutput: true)) {
            Text("1 (3D-MLA)").tag(1)
            Text(verbatim: "2").tag(2)
            Text(verbatim: "4").tag(4)
        }
        .pickerStyle(.segmented)
        Text("Converts GQA heads via Hessian-weighted Tucker-3D + GaugeRoPE surgery and stores latent KV codecs.")
            .font(.caption2)
            .foregroundStyle(.secondary)
    }

    private func fixedCaptionParameters(_ draft: ConversionDraft) -> some View {
        Text(fixedTargetCaption(draft))
            .font(.caption2)
            .foregroundStyle(.secondary)
    }

    private func groupSizePicker(_ draft: ConversionDraft) -> some View {
        Picker("Group Size", selection: binding(draft, \.groupSize, refreshOutput: true)) {
            ForEach([32, 64, 128], id: \.self) { g in Text("\(g)").tag(g) }
        }
    }

    @ViewBuilder
    private func macaqVectorCodebookParameters(_ draft: ConversionDraft) -> some View {
        groupSizePicker(draft)
        Picker("Codebook Size", selection: binding(draft, \.vqCodebookSize, refreshOutput: true)) {
            ForEach([256, 4096, 16384, 65536], id: \.self) { k in Text("\(k)").tag(k) }
        }
        .pickerStyle(.segmented)
        hadamardBlockPicker(draft)
    }

    private func hadamardBlockPicker(_ draft: ConversionDraft) -> some View {
        Picker("Hadamard Block", selection: binding(draft, \.hadamardBlock)) {
            Text("32").tag(32)
            Text("64").tag(64)
        }
        .pickerStyle(.segmented)
    }

    private func lirSubspacePicker(_ draft: ConversionDraft) -> some View {
        Picker("Vulnerable Subspace", selection: binding(draft, \.lirSubspaceDim, refreshOutput: true)) {
            Text("64").tag(64)
            Text("128").tag(128)
            Text("256").tag(256)
        }
        .pickerStyle(.segmented)
    }

    private func bitAndGroupPickers(_ draft: ConversionDraft, bitOptions: [Int]) -> some View {
        HStack(spacing: 16) {
            Picker("Bit-width", selection: binding(draft, \.bits, refreshOutput: true)) {
                ForEach(bitOptions, id: \.self) { b in Text("\(b)-bit").tag(b) }
            }
            .pickerStyle(.segmented)
            Picker("Group Size", selection: binding(draft, \.groupSize, refreshOutput: true)) {
                ForEach([32, 64, 128], id: \.self) { g in Text("\(g)").tag(g) }
            }
            .pickerStyle(.segmented)
        }
    }
}

extension ConvertModelSheet {
    private func recipePicker(_ draft: ConversionDraft) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Normalization Recipe")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                Spacer()
                Menu {
                    ForEach(draft.supportedRecipes, id: \.rawValue) { item in
                        Button(LocalizedStringKey(recipeTitle(item))) {
                            var next = draft
                            next.recipe = item.rawValue
                            store.send(.updateConvertDraft(next))
                        }
                    }
                } label: {
                    let current = QuantizationRecipe(rawValue: draft.recipe) ?? .rtn
                    menuPillLabel(LocalizedStringKey(recipeTitle(current)))
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }
            if QuantizationRecipe(rawValue: draft.recipe)?.emitsInitialAdapter == true {
                HStack(spacing: 12) {
                    Picker("Adapter Rank", selection: binding(draft, \.loftqRank)) {
                        Text("8").tag(8)
                        Text("16").tag(16)
                        Text("32").tag(32)
                    }
                    .pickerStyle(.segmented)
                    if draft.recipe == QuantizationRecipe.loftq.rawValue {
                        Stepper("Iterations: \(draft.loftqIterations)", value: binding(draft, \.loftqIterations), in: 1 ... 20)
                            .font(.caption)
                            .fixedSize()
                    }
                }
            }
        }
    }

    private func recipeTitle(_ recipe: QuantizationRecipe) -> String {
        switch recipe {
        case .rtn: "RTN"
        case .sinq: "SINQ"
        case .asinq: "A-SINQ"
        case .moeRW: "MoE-RW"
        case .loftq: "LoftQ (Residual + Init)"
        case .qpissa: "QPiSSA (SVD Residual)"
        case .irQLoRA: "IR-QLoRA (IEQ + Init)"
        case .autoRound: "AutoRound"
        case .omniQuant: "OmniQuant"
        case .spinQuant: "SpinQuant"
        }
    }
}

extension ConvertModelSheet {
    fileprivate func planCard(_ draft: ConversionDraft) -> some View {
        HStack(spacing: 12) {
            Image(systemName: "memorychip")
                .foregroundStyle(.secondary)
            if let plan = draft.plan {
                VStack(alignment: .leading, spacing: 3) {
                    let beforeStr = ByteCountFormatter.string(fromByteCount: plan.sourceBytes, countStyle: .file)
                    let afterStr = ByteCountFormatter.string(fromByteCount: plan.estimatedOutputBytes, countStyle: .file)
                    Text("Estimated Size: \(beforeStr) → \(afterStr)")
                        .font(.caption.weight(.semibold))
                    let peakStr = ByteCountFormatter.string(fromByteCount: plan.peakConversionRAMBytes, countStyle: .memory)
                    Text("Peak Conversion RAM: \(peakStr)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Text(plan.fitsConversionOnThisMac ? "Fits RAM" : "High RAM")
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background((plan.fitsConversionOnThisMac ? Color.green : Color.orange).opacity(0.18), in: .capsule)
            } else {
                Text("Estimating output footprint…")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
            }
        }
        .padding(10)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 10))
    }

    private func pvTuneSection(_ draft: ConversionDraft) -> some View {
        let supported = draft.resolvedTarget.supportsPVTune
        return VStack(alignment: .leading, spacing: 8) {
            Toggle("PV-Tuning (Teacher KL Code & Scale Refinement)", isOn: binding(draft, \.pvTune, refreshOutput: true))
                .disabled(!supported)
            if supported && draft.pvTune {
                Picker("Preset", selection: binding(draft, \.pvPreset)) {
                    Text("Fast").tag(PVTunePreset.fast)
                    Text("Balanced").tag(PVTunePreset.balanced)
                    Text("Thorough").tag(PVTunePreset.thorough)
                }
                .pickerStyle(.segmented)
                HStack {
                    Text("Teacher Model")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Menu {
                        Button("Source model (default)") {
                            var next = draft; next.pvTeacher = ""; store.send(.updateConvertDraft(next))
                        }
                        ForEach(store.state.models) { m in
                            Button(m.id) {
                                var next = draft; next.pvTeacher = m.id; store.send(.updateConvertDraft(next))
                            }
                        }
                    } label: {
                        menuPillLabel(draft.pvTeacher.isEmpty ? "Source model (default)" : LocalizedStringKey(draft.pvTeacher))
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }
            } else if !supported {
                Text("PV-Tuning applies to quantized targets (MACaQ, Affine, MXFP4, NF4, QTIP).")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
    }

    fileprivate func menuPillLabel(_ title: LocalizedStringKey) -> some View {
        HStack(spacing: 5) {
            Text(title)
                .font(.callout.weight(.medium))
                .lineLimit(1)
            Image(systemName: "chevron.up.chevron.down")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(Color.secondary.opacity(0.14), in: .rect(cornerRadius: 7))
    }

    func outputSection(_ draft: ConversionDraft) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            if draft.canExportTextOnly {
                Toggle(
                    "Export text only",
                    isOn: binding(draft, \.textOnly, refreshOutput: true)
                )
                Text("Keep the Muse Glimmer language model and omit the vision encoder and projector.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            Text("Output Repository ID")
                .font(.subheadline.weight(.semibold))
            TextField("local/model-name", text: binding(draft, \.outputId))
                .textFieldStyle(.plain)
                .font(.callout.monospaced())
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 8))
        }
    }

    private func footer(_ draft: ConversionDraft) -> some View {
        let valid = LibraryReducer.isRepoID(draft.outputId.trimmingCharacters(in: .whitespacesAndNewlines))
            && Self.isValidOptionalAdapter(draft.adapterRepoId)
        return HStack {
            Button("Cancel") { store.send(.closeConvert) }
                .adaptiveGlassButton()
            Spacer()
            Button(action: { store.send(.startConversion) }) {
                Text("Start Conversion")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .background((valid ? Color.accentColor : Color.secondary.opacity(0.4)), in: .capsule)
            }
            .buttonStyle(.plain)
            .disabled(!valid)
        }
    }

    func binding<V: Equatable>(
        _ draft: ConversionDraft,
        _ keyPath: WritableKeyPath<ConversionDraft, V>,
        refreshOutput: Bool = false
    ) -> Binding<V> {
        Binding(
            get: { draft[keyPath: keyPath] },
            set: { newValue in
                var next = draft
                next[keyPath: keyPath] = newValue
                if refreshOutput { next.refreshSuggestedOutputId() }
                store.send(.updateConvertDraft(next))
            })
    }
}

extension ConvertModelSheet {
    @ViewBuilder
    fileprivate func lamqParameters(_ draft: ConversionDraft) -> some View {
        if draft.family == .lamqTrellis {
            Picker("Trellis Variant", selection: binding(draft, \.lamqTrellisVariant, refreshOutput: true)) {
                Text("Row Trellis (rtr)").tag(LAMQTrellisVariant.rtr)
                Text("Hash Trellis (ht)").tag(LAMQTrellisVariant.ht)
                Text("0.5-bit (rtr0p5)").tag(LAMQTrellisVariant.rtr0p5)
            }
            .pickerStyle(.segmented)
        }
        if draft.family == .lamqTrellis && draft.lamqTrellisVariant == .rtr0p5 {
            Text("Sub-1-bit 2D row-trellis (0.5 bpw) with 16-lane Metal GEMV.")
                .font(.caption2)
                .foregroundStyle(.secondary)
        } else if draft.family == .lamqNested4 {
            Text("Nested 4→3→2 bpw Gaussian compander with O(1) bit-plane truncation.")
                .font(.caption2)
                .foregroundStyle(.secondary)
        } else {
            Picker("Bit-width", selection: binding(draft, \.bits, refreshOutput: true)) {
                ForEach(draft.supportedBits, id: \.self) { b in Text("\(b)-bit").tag(b) }
            }
            .pickerStyle(.segmented)
        }
        Picker("Quant Plan", selection: binding(draft, \.lamqQuantPlan)) {
            ForEach(LAMQQuantPlan.allCases, id: \.self) { plan in
                Text(LocalizedStringKey(plan.displayTitle)).tag(plan)
            }
        }
        .pickerStyle(.segmented)
        Toggle("Frequency-Bucketed Embeddings", isOn: binding(draft, \.lamqEmbedBuckets))
        Toggle("Flash Split (RAM + SSD Tiers)", isOn: binding(draft, \.lamqFlashSplit))
        if draft.lamqFlashSplit {
            VStack(alignment: .leading, spacing: 4) {
                Text("Hot RAM Fraction: \(Int((draft.lamqFlashSplitHotFraction * 100).rounded()))%")
                    .font(.caption)
                Slider(value: binding(draft, \.lamqFlashSplitHotFraction), in: 0.1 ... 1.0, step: 0.05)
            }
        }
    }
}

extension ConvertModelSheet {
    @ViewBuilder
    fileprivate func strataSKParameters(_ draft: ConversionDraft) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Target Budget: \(String(format: "%.2f", draft.strataBPW)) bpw")
                .font(.caption)
            Slider(value: binding(draft, \.strataBPW, refreshOutput: true), in: 1.5 ... 8.0, step: 0.25)
        }
        Text("Packs MoE weights into mixed-rate S1.5..S8_K superblocks (FWHT-128 rotated domain + FP16 S_xd).")
            .font(.caption2)
            .foregroundStyle(.secondary)
    }

    fileprivate func fixedTargetCaption(_ draft: ConversionDraft) -> LocalizedStringKey {
        switch draft.family {
        case .ggufQ2_0:
            "Packs Linear and SwitchLinear weights into 64-element GGUF Q2_0 blocks (2.25 bpw) for native Metal kernels."
        case .d4s4:
            "Packs weights into lookup-only D4 lattice codes (4 cols/code, 64 cols/ladder scale) with a 256×4 int8 codebook."
        case .hiFloat4:
            "Packs Linear and MoE weights into 3-level nested E2M1 blocks (FP32 tensor, E8M0 g1=64, FP16 g2=16) using RTN (no calibration)."
        case .fp8E4M3:
            "Packs weights into FP8 E4M3FN with per-channel FP32 scales and pure-ALU Metal GEMV decode."
        case .fp8E5M2:
            "Packs weights into FP8 E5M2 with per-channel FP32 scales and pure-ALU Metal GEMV decode."
        case .mxfp8:
            "Packs weights into OCP MXFP8 (block-32 shared E8M0 exponent, 8.25 bpw) with pure-ALU Metal GEMV decode."
        case .mxfp6E3M2:
            "Packs weights into OCP MXFP6 E3M2 (block-32 shared E8M0, 6.25 bpw, dynamic range ±28) with fused Metal GEMV decode."
        case .mxfp6E2M3:
            "Packs weights into OCP MXFP6 E2M3 (block-32 shared E8M0, 6.25 bpw, precision ±7.5) with fused Metal GEMV decode."
        default:
            "Copies the weights unchanged and stores a calibrated KV codec for --kv-bits gaugerope (Qwen 3.5, 3.6 and 3.8)."
        }
    }
}
