import BasaltAppCore
import BasaltCore
import SwiftUI

public struct CorpusSelectorView: View {
    @Bindable private var model: CorpusSelectorModel

    public init(model: CorpusSelectorModel) {
        self.model = model
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            headerSection
            filterSection
            if let error = model.errorMessage {
                errorBanner(error)
            }
            catalogSection
            mixDrawerSection
        }
        .padding(16)
        .frame(minWidth: 540)
    }

    private var headerSection: some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                Text("10-Language Corpus & Mix Selector")
                    .font(.title3.weight(.semibold))
                    .accessibilityAddTraits(.isHeader)
                Text("Verified scientific & GitHub corpora with fail-closed license gating")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if model.commercialOnly {
                Label("Commercial-Only", systemImage: "checkmark.shield.fill")
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.green.opacity(0.15), in: .capsule)
                    .foregroundStyle(.primary)
            }
        }
    }

    private var filterSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Picker("Language", selection: $model.selectedLanguage) {
                    Text("All 10 Languages").tag(Optional<CorpusLanguage>.none)
                    ForEach(CorpusLanguage.targetTen) { lang in
                        Text("\(lang.rawValue.uppercased()) (\(lang.bcp47Code))").tag(Optional(lang))
                    }
                }
                .accessibilityLabel("Filter by language")
                Picker("Domain", selection: $model.selectedDomain) {
                    Text("All Domains").tag(Optional<CorpusDomain>.none)
                    ForEach(CorpusDomain.allCases) { domain in
                        Text(domain.rawValue.capitalized).tag(Optional(domain))
                    }
                }
                .accessibilityLabel("Filter by domain")
                Picker("Stage", selection: $model.selectedStage) {
                    Text("All Stages").tag(Optional<CorpusStage>.none)
                    ForEach(CorpusStage.allCases) { stage in
                        Text(stage.rawValue.uppercased()).tag(Optional(stage))
                    }
                }
                .accessibilityLabel("Filter by stage")
            }
            HStack(spacing: 12) {
                Toggle("Commercial-only license gate", isOn: $model.commercialOnly)
                Toggle("Available adapters only", isOn: $model.availableOnly)
                TextField("Search catalog", text: $model.searchQuery)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel("Search corpus catalog")
            }
        }
        .padding(10)
        .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 10))
    }
}

extension CorpusSelectorView {
    private var catalogSection: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 8) {
                ForEach(model.filteredCatalog) { entry in
                    catalogRow(entry)
                }
            }
        }
        .frame(minHeight: 180, maxHeight: 300)
    }

    private func catalogRow(_ entry: CorpusCatalogEntry) -> some View {
        let isSelected = model.selectedEntries.contains { $0.sourceID == entry.id }
        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .center, spacing: 8) {
                Button {
                    model.toggleSource(entry)
                } label: {
                    Image(systemName: isSelected ? "checkmark.square.fill" : "square")
                }
                .buttonStyle(.plain)
                .disabled(!entry.available)
                .accessibilityLabel("Select \(entry.id)")
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: entry.repoID)
                        .font(.callout.weight(.semibold))
                    Text(verbatim: "\(entry.adapterKind.rawValue) · \(entry.catalogMetadataLicenseSPDX) · ~\(String(format: "%.1f", entry.tokenEstimateBillions))B tok")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Spacer()
                licenseBadge(entry)
            }
            if !entry.available {
                Label(
                    "Unavailable: \(entry.unavailableReason ?? CorpusAdapterKind.unavailablePortalReason)",
                    systemImage: "exclamationmark.triangle.fill"
                )
                .font(.caption)
                .foregroundStyle(.orange)
            }
            if entry.gated || entry.requiresExternalAgreement {
                optInControls(for: entry)
            }
            Text(verbatim: entry.attributionNotice)
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .padding(10)
        .background(Color.secondary.opacity(entry.available ? 0.06 : 0.12), in: .rect(cornerRadius: 10))
    }

    private func licenseBadge(_ entry: CorpusCatalogEntry) -> some View {
        let (label, color): (String, Color) = switch entry.licenseClass {
        case .cleanOpen: ("Clean Open", .green)
        case .databaseAttribution: ("ODC-By (DB only)", .blue)
        case .swhidPointer: ("Gated / SWHID", .purple)
        case .mixedPerRecord: ("Mixed Per-Record", .orange)
        case .nonCommercialOnly: ("Non-Commercial", .red)
        case .proprietaryTeacherToS: ("Proprietary Teacher ToS", .red)
        case .unknown: ("Unknown", .gray)
        }
        return Text(label)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(color.opacity(0.16), in: .capsule)
            .foregroundStyle(.primary)
    }

    private func optInControls(for entry: CorpusCatalogEntry) -> some View {
        HStack(spacing: 12) {
            if entry.gated {
                let token = "gated:\(entry.id)"
                Toggle("Acknowledge gated access (\(entry.id))", isOn: Binding(
                    get: { model.optInAcknowledgements.contains(token) },
                    set: { _ in model.toggleOptIn(token) }
                ))
                .font(.caption)
            }
            if entry.requiresExternalAgreement {
                let token = entry.licenseClass == .swhidPointer ? "swhid-agreement" : "agreement:\(entry.id)"
                Toggle("Acknowledge external agreement", isOn: Binding(
                    get: { model.optInAcknowledgements.contains(token) },
                    set: { _ in model.toggleOptIn(token) }
                ))
                .font(.caption)
            }
        }
    }
}

extension CorpusSelectorView {
    private var mixDrawerSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Selected Mix (\(model.selectedEntries.count))")
                    .font(.headline)
                Spacer()
                Text(verbatim: String(format: "Est. %.1fB tok", model.estimatedSelectedTokensBillions))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                Button("Normalize 100%") { model.normalizeWeights() }
                    .disabled(model.selectedEntries.isEmpty)
            }
            ForEach(model.selectedEntries) { draft in
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 10) {
                        Text(verbatim: draft.sourceID)
                            .font(.caption.monospaced())
                            .frame(width: 160, alignment: .leading)
                        Slider(
                            value: Binding(
                                get: { draft.weight },
                                set: { model.setWeight(for: draft.sourceID, to: $0) }
                            ),
                            in: 0.01 ... 1.0
                        )
                        .accessibilityLabel("Weight for \(draft.sourceID)")
                        Text(verbatim: Self.formattedWeightPercent(draft.weight))
                            .font(.caption.monospacedDigit())
                            .frame(width: 44, alignment: .trailing)
                    }
                    if draft.sourceID == "local-jsonl" {
                        TextField("Relative .jsonl path", text: Binding(
                            get: { draft.localPath },
                            set: { model.setLocalPath(for: draft.sourceID, to: $0) }
                        ))
                        .textFieldStyle(.roundedBorder)
                        .accessibilityLabel("Local JSONL path")
                    }
                }
            }
            HStack(spacing: 10) {
                Button("Validate Mix") {
                    Task { await model.validateRemotely() }
                }
                .disabled(model.selectedEntries.isEmpty || model.isLoading)
                Button("Inspect Sample") {
                    Task { await model.inspectRemotely() }
                }
                .disabled(model.selectedEntries.isEmpty || model.isLoading)
                if model.isLoading { ProgressView().controlSize(.small) }
            }
            if let validated = model.validatedMix {
                Text(verbatim: "Manifest \(validated.mixID) · SHA-256 \(validated.manifestSHA256.prefix(16))…")
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }
            if let inspection = model.inspection {
                Text(verbatim: "Sampled \(inspection.totalRows) rows · \(inspection.totalTokens) tokens · FP \(inspection.selectedRowsFingerprintSHA256.prefix(16))…")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 12))
    }

    public static func formattedWeightPercent(_ weight: Double) -> String {
        guard weight.isFinite else { return "0%" }
        let clamped = min(max(weight, 0.0), 1.0)
        return "\(Int((clamped * 100).rounded()))%"
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
            Text(verbatim: message)
                .font(.caption)
                .foregroundStyle(.primary)
            Spacer()
        }
        .padding(10)
        .background(Color.red.opacity(0.12), in: .rect(cornerRadius: 8))
    }
}
