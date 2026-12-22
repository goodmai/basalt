import BasaltCore
import Foundation
import SwiftUI

struct AuditInventoryContract: View {
    let inventory: AuditCapabilityInventory

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(inventory.unavailableMethods.keys.sorted(), id: \.self) { id in
                HStack {
                    Text(verbatim: id).font(.body.monospaced())
                    Text("pro.audit.noNativeHandler")
                }
                .foregroundStyle(.secondary)
                .accessibilityElement(children: .combine)
            }
            DisclosureGroup("pro.audit.contract") {
                VStack(alignment: .leading, spacing: 8) {
                    LabeledContent("Version", value: "v\(inventory.schema) · JSON v\(inventory.reportSchema) · Compose v\(inventory.composeVersion)")
                    LabeledContent("pro.audit.file", value: "\(inventory.maxEvidenceBytes / 1_048_576) MiB")
                    LabeledContent("pro.audit.budget", value: "\(inventory.minimumAggregateBudget)…\(inventory.maximumAggregateBudget)")
                    Text("pro.audit.prerequisites")
                    Text(verbatim: inventory.composeAdapter + " · " + inventory.commonAggregateKeys.joined(separator: ", "))
                        .font(.callout.monospaced())
                    Text("pro.audit.flags")
                    ForEach(inventory.offlineProfile, id: \.action.rawValue) { route in
                        if route.unavailable == nil, let command = command(route.action) {
                            LabeledContent {
                                Text(verbatim: flags(route)).fixedSize(horizontal: false, vertical: true)
                            } label: {
                                Text(verbatim: command)
                            }
                            .font(.callout.monospaced())
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private func flags(_ route: AuditCapabilityInventory.Route) -> String {
        let required = route.requiredFlagGroups.map { $0.joined(separator: "|") }
        let optional = route.optionalFlags.map { "[\($0)]" }
        return (required + optional).joined(separator: " ")
    }

    private func command(_ action: AuditCapabilityInventory.Action) -> String? {
        switch action {
        case .benchReport: "bench report"
        case .composePlan: "compose plan"
        case .composeBench: "compose bench"
        case .modelEvaluation, .submission, .export, .signing: nil
        }
    }
}

struct AuditInventoryMethods: View {
    let inventory: AuditCapabilityInventory
    let filter: AuditCenterFilter

    private var methods: [AuditCapability] {
        let query = filter.query.trimmingCharacters(in: .whitespacesAndNewlines)
        return inventory.methods.filter { method in
            if let category = filter.category, method.category != category { return false }
            if let level = filter.minimumSeverity, method.category.defaultSeverity < level { return false }
            return query.isEmpty || method.id.localizedCaseInsensitiveContains(query)
                || method.category.rawValue.localizedCaseInsensitiveContains(query)
                || NSLocalizedString(method.category.titleKey, comment: "").localizedCaseInsensitiveContains(query)
        }
    }

    var body: some View {
        let visible = methods
        LazyVStack(alignment: .leading, spacing: 10) {
            if visible.isEmpty {
                Text("No audit methods match the active filters.").foregroundStyle(.secondary)
            }
            ForEach(AuditCategory.allCases) { category in
                let rows = visible.filter { $0.category == category }
                if !rows.isEmpty {
                    HStack {
                        Text(LocalizedStringKey(category.titleKey)).font(.headline)
                        Text(verbatim: "\(rows.count)").monospacedDigit()
                        Spacer()
                        Text("Severity").foregroundStyle(.secondary)
                        Text(LocalizedStringKey(category.defaultSeverity.titleKey))
                    }
                    ForEach(rows) { row in
                        DisclosureGroup {
                            details(row)
                        } label: {
                            Text(verbatim: row.id).font(.body.monospaced())
                        }
                    }
                    Divider()
                }
            }
        }
    }

    private func details(_ row: AuditCapability) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            if row.reportUnavailable == .aggregateOnly {
                Text("pro.audit.aggregateOnly")
                Text(verbatim: row.aggregateOnlyCounts.joined(separator: ", ")).font(.callout.monospaced())
            } else {
                Text("pro.audit.inputKeys")
                ForEach(row.reportInputKeySets, id: \.self) { keys in
                    Text(verbatim: keys.joined(separator: ", "))
                        .font(.callout.monospaced())
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Text(LocalizedStringKey(row.cliComposeRequiresAudit ? "pro.audit.flagRequired" : "pro.audit.flagOptional"))
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
