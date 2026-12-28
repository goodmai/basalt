import BasaltAppCore
import BasaltCore
import SwiftUI

extension ConvertModelSheet {
    @ViewBuilder
    func macaqVectorCodebookParameters(_ draft: ConversionDraft) -> some View {
        HStack {
            Text(LocalizedStringKey("VQ Layout"))
                .font(.callout)
                .foregroundStyle(.secondary)
            Spacer()
            Menu {
                ForEach(MACaQVQLayout.allCases, id: \.self) { layout in
                    Button(LocalizedStringKey(layout.pickerTitle)) {
                        var next = draft
                        next.vqLayout = layout
                        next.refreshSuggestedOutputId()
                        store.send(.updateConvertDraft(next))
                    }
                }
            } label: {
                menuPillLabel(LocalizedStringKey(draft.vqLayout.pickerTitle))
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
        }
        Text(LocalizedStringKey(draft.vqLayout.summaryCaption))
            .font(.caption2)
            .foregroundStyle(.secondary)
        groupSizePicker(draft)
        if draft.vqLayout == .singleU16 {
            Picker(
                LocalizedStringKey("Codebook Size"),
                selection: binding(draft, \.vqCodebookSize, refreshOutput: true)
            ) {
                ForEach([256, 4096, 16384, 65536], id: \.self) { k in
                    Text(verbatim: "\(k)").tag(k)
                }
            }
            .pickerStyle(.segmented)
        }
        hadamardBlockPicker(draft)
    }
}
