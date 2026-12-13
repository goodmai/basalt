import BasaltAppCore
import Observation
import SwiftUI

@Observable @MainActor
public final class SettingsSearchModel {
    public var query = ""
    public var selectedPaneFilter: SettingsPaneID?
    public var selectedItemID: String?
    public let catalog: [SettingsSearchItem]

    public init(catalog: [SettingsSearchItem] = SettingsSearchIndex.catalog) {
        self.catalog = catalog
        self.selectedItemID = catalog.first?.id
    }

    public var results: [SettingsSearchResult] {
        SettingsSearchIndex.search(query: query, paneFilter: selectedPaneFilter, in: catalog)
    }

    public func clear() {
        query = ""
        selectedPaneFilter = nil
        selectedItemID = catalog.first?.id
    }

    public func togglePane(_ pane: SettingsPaneID) {
        selectedPaneFilter = selectedPaneFilter == pane ? nil : pane
        selectedItemID = results.first?.id
    }
}

public struct SettingsSearchView: View {
    @Bindable var model: SettingsSearchModel
    let onSelect: (SettingsSearchItem) -> Void
    @Environment(\.colorScheme) private var colorScheme

    public init(
        model: SettingsSearchModel,
        onSelect: @escaping (SettingsSearchItem) -> Void = { _ in }
    ) {
        self.model = model
        self.onSelect = onSelect
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            searchBar
            paneFilterStrip
            Divider()
            resultsBody
        }
        .padding(16)
        .frame(width: 580, height: 440)
    }

    private var searchBar: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(.secondary)
            TextField("Search all Basalt settings, hotkeys, proxy, OKLCH…", text: $model.query)
                .textFieldStyle(.plain)
                .font(.body)
            if !model.query.isEmpty || model.selectedPaneFilter != nil {
                Button("Clear", systemImage: "xmark.circle.fill") {
                    model.clear()
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
            }
            Text(verbatim: "\(model.results.count)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background(.quaternary, in: .capsule)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .background(
            colorScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.05),
            in: .rect(cornerRadius: 12)
        )
    }

    private var paneFilterStrip: some View {
        let firstRow = Array(SettingsPaneID.allCases.prefix(4))
        let secondRow = Array(SettingsPaneID.allCases.dropFirst(4))
        return VStack(alignment: .leading, spacing: 6) {
            paneChipRow(firstRow)
            paneChipRow(secondRow)
        }
    }

    private func paneChipRow(_ panes: [SettingsPaneID]) -> some View {
        HStack(spacing: 6) {
            ForEach(panes) { pane in
                let isSelected = model.selectedPaneFilter == pane
                Button {
                    model.togglePane(pane)
                } label: {
                    Label(LocalizedStringKey(pane.titleKey), systemImage: pane.systemImage)
                        .font(.caption.weight(isSelected ? .semibold : .regular))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(
                            isSelected ? Color.accentColor.opacity(0.20) : Color.secondary.opacity(0.12),
                            in: .capsule
                        )
                        .foregroundStyle(isSelected ? Color.accentColor : Color.primary)
                }
                .buttonStyle(.plain)
            }
        }
    }

    @ViewBuilder
    private var resultsBody: some View {
        if model.results.isEmpty {
            ContentUnavailableView(
                "No Matching Settings",
                systemImage: "magnifyingglass",
                description: Text("Try searching for model, proxy, WCAG, hotkey, or logs.")
            )
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 6) {
                    ForEach(model.results) { result in
                        resultRow(result.item)
                    }
                }
            }
        }
    }

    private func resultRow(_ item: SettingsSearchItem) -> some View {
        let isHighlighted = model.selectedItemID == item.id
        return Button {
            model.selectedItemID = item.id
            onSelect(item)
        } label: {
            HStack(spacing: 10) {
                Image(systemName: item.pane.systemImage)
                    .font(.callout)
                    .foregroundStyle(Color.accentColor)
                    .frame(width: 24)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(LocalizedStringKey(item.titleKey))
                            .font(.callout.weight(.semibold))
                            .foregroundStyle(.primary)
                        Text(LocalizedStringKey(item.scope.rawValue))
                            .font(.caption2.weight(.medium))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background(.quaternary, in: .capsule)
                            .foregroundStyle(.secondary)
                    }
                    Text(LocalizedStringKey(item.subtitleKey))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                Spacer()
                if let hint = item.shortcutHint {
                    Text(verbatim: hint)
                        .font(.caption2.monospaced())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(.quaternary, in: .rect(cornerRadius: 6))
                }
                Text(LocalizedStringKey(item.pane.titleKey))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                isHighlighted ? Color.accentColor.opacity(0.12) : Color.clear,
                in: .rect(cornerRadius: 10)
            )
        }
        .buttonStyle(.plain)
    }
}
