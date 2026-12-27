import BasaltAppCore
import BasaltCore
import SwiftUI

struct LibraryFilterButton: View {
    let store: LibraryStore
    let scope: LibraryFilterScope
    @State private var showing = false

    private var filter: LibraryFilter {
        scope == .local ? store.state.localFilter : store.state.hubFilter
    }

    var body: some View {
        let active = filter.query.hasAnyCriteria || filter.validationError != nil
        HStack(spacing: 6) {
            if filter.isSearching {
                ProgressView().controlSize(.small)
            }
            Button {
                showing.toggle()
            } label: {
                Label("Filters", systemImage: active ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle")
            }
            .adaptiveGlassButton(prominent: active)
            .accessibilityLabel(scope == .local ? Text("Filter local models") : Text("Filter Hub models"))
            .accessibilityIdentifier(scope == .local ? "library.filters.local" : "library.filters.hub")
            .popover(isPresented: $showing) {
                LibraryFilterEditor(store: store, scope: scope)
            }
        }
        .controlSize(.small)
    }
}

struct LibraryFilterEditor: View {
    let store: LibraryStore
    let scope: LibraryFilterScope
    @Environment(\.dismiss) private var dismiss

    private var filter: LibraryFilter {
        scope == .local ? store.state.localFilter : store.state.hubFilter
    }

    private var fields: Binding<ModelFilterRawInput> {
        Binding(get: { filter.fields }, set: { store.send(.setFilters(scope, $0)) })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            (scope == .local ? Text("Filter local models") : Text("Filter Hub models"))
                .font(.headline)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 9) {
                if scope == .local {
                    field("Model name", id: "name", text: string(\.search), hint: "Qwen*")
                }
                field("Author", id: "author", text: list(\.authors), hint: "mlx-community")
                field("Quantization", id: "quant", text: list(\.quantizations), hint: "4bit, macaq")
                field("Bits per weight", id: "bits", text: string(\.bits), hint: "2..4")
                field("Parameters", id: "params", text: string(\.params), hint: "7B..35B")
                field("Model size", id: "size", text: string(\.size), hint: "<=16GB")
                field("After", id: "after", text: string(\.after), hint: "30d")
                field("Before", id: "before", text: string(\.before), hint: "2026-12-31")
                sortOptions
            }
            Toggle("Fits in RAM", isOn: fields.fitsRAM)
                .accessibilityIdentifier("library.filter.fitsRAM")
            if let error = filter.validationError {
                Label {
                    errorText(error)
                } icon: {
                    Image(systemName: "exclamationmark.triangle")
                }
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
            }
            Divider()
            HStack {
                Button("Reset") { store.send(.setFilters(scope, .init())) }
                    .disabled(filter.fields == .init())
                    .accessibilityIdentifier("library.filter.reset")
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(filter.validationError != nil)
            }
        }
        .padding(18)
        .frame(width: 414)
    }

    @ViewBuilder
    private var sortOptions: some View {
        GridRow {
            Text("Sort by")
            Picker("Sort by", selection: string(\.sort)) {
                Text("Default order").tag("")
                Text("Model name").tag("name")
                Text("Model size").tag("size")
                Text("Parameters").tag("params")
                Text("Bits per weight").tag("bits")
                Text("Last modified").tag("date")
                if scope == .hub {
                    Text("Downloads").tag("downloads")
                    Text("Likes").tag("likes")
                }
            }
            .labelsHidden()
            .accessibilityIdentifier("library.filter.sort")
        }
        GridRow {
            Text("Order")
            Picker("Order", selection: string(\.direction)) {
                Text("Default order").tag("")
                Text("Ascending").tag("asc")
                Text("Descending").tag("desc")
            }
            .labelsHidden()
            .disabled(filter.query.sort == nil)
            .accessibilityIdentifier("library.filter.direction")
        }
    }

    private func field(_ title: LocalizedStringKey, id: String, text: Binding<String>, hint: String) -> some View {
        GridRow {
            Text(title)
            TextField(title, text: text, prompt: Text(verbatim: hint))
                .labelsHidden()
                .accessibilityLabel(Text(title))
                .accessibilityIdentifier("library.filter.\(id)")
        }
    }

    private func string(_ key: WritableKeyPath<ModelFilterRawInput, String?>) -> Binding<String> {
        Binding(
            get: { filter.fields[keyPath: key] ?? "" },
            set: { text in
                var edited = filter.fields
                edited[keyPath: key] = text.isEmpty ? nil : text
                if key == \.sort && text.isEmpty { edited.direction = nil }
                store.send(.setFilters(scope, edited))
            }
        )
    }

    private func list(_ key: WritableKeyPath<ModelFilterRawInput, [String]>) -> Binding<String> {
        Binding(
            get: { filter.fields[keyPath: key].joined(separator: ", ") },
            set: { text in
                var edited = filter.fields
                edited[keyPath: key] = text.isEmpty ? [] : [text]
                store.send(.setFilters(scope, edited))
            }
        )
    }

    private func errorText(_ error: ModelFilterValidationError) -> Text {
        switch error {
        case .invalidDate: Text("Use a date like 2026-01-31 or an age like 7d.")
        case .invertedBounds, .invertedDateRange: Text("The lower bound must come first.")
        case .invalidSize: Text("Use a size like 8GB or 4GB..16GB.")
        case .invalidParams: Text("Use a count like 7B or 1B..12B.")
        default: Text("Check the range or list of values.")
        }
    }
}
