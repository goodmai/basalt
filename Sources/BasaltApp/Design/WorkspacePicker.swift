import SwiftUI

extension Picker {
    func workspaceMenu(_ title: LocalizedStringKey, value: Text, showsTitle: Bool = true) -> some View {
        HStack(spacing: 6) {
            if showsTitle { Text(title) }
            Menu {
                self.labelsHidden().pickerStyle(.inline)
            } label: {
                value
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(.quaternary, in: .rect(cornerRadius: 7))
            }
            .menuStyle(.borderlessButton)
            .accessibilityLabel(Text(title))
            .accessibilityValue(value)
        }
    }
}
