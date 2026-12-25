import BasaltAppCore
import BasaltCore
import SwiftUI

extension ConvertModelSheet {
    @ViewBuilder
    func ggufKQuantParameters(_ draft: ConversionDraft) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker(
                LocalizedStringKey("GGUF K-Quant Preset"),
                selection: binding(draft, \.ggufKQuantPreset, refreshOutput: true)
            ) {
                ForEach(GGUFKQuantPreset.allCases, id: \.self) { preset in
                    Text(verbatim: preset.displayTitle).tag(preset)
                }
            }
            .pickerStyle(.segmented)
            Text(LocalizedStringKey("Packs 2D linear weights into a pure-Swift GGUF v3 model.gguf (Q8_0, Q4_K_M, Q5_K_M, Q6_K, or IQ4_XS)."))
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
    }
}
