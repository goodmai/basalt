import BasaltCore
import Foundation

enum ModelListTable {
    private static let columns = ["MODEL", "QUANT", "BITS", "PARAMS", "SIZE"]

    static func local(_ models: [LocalCachedModel], numbered: Bool) -> String {
        let dates = dateFormatter(numbered ? "yyyy-MM-dd" : "yyyy-MM-dd HH:mm")
        let rows = models.map { fields($0.facets, dates: dates) }
        return render(columns + ["MODIFIED"], rows: rows, numbered: numbered)
    }

    static func hub(
        _ models: [HFModelInfo],
        numbered: Bool = false,
        ramBudgetBytes: Int64? = nil,
        isCached: (String) -> Bool = ModelCache.isDownloaded(repoId:)
    ) -> String {
        let dates = dateFormatter("yyyy-MM-dd")
        var header = columns + ["UPDATED"]
        if numbered { header.append("FIT") }
        let rows = models.map { model in
            let facets = model.facets
            var cells = fields(facets, dates: dates)
            if numbered { cells.append(fit(facets, budget: ramBudgetBytes)) }
            cells.append(model.formattedDownloads)
            cells.append(isCached(model.id) ? green("★") : " ")
            return cells
        }
        return render(header + ["↓", "★"], rows: rows, numbered: numbered)
    }

    private static func fields(_ facets: ModelDescriptorFacets, dates: DateFormatter) -> [String] {
        [
            facets.id,
            facets.quantization ?? "—",
            facets.formattedBitWidth ?? "—",
            facets.formattedParameterSize ?? "—",
            facets.sizeBytes.map(formatBytes) ?? "—",
            facets.effectiveDate.map { dates.string(from: $0) } ?? "—",
        ]
    }

    private static func dateFormatter(_ format: String) -> DateFormatter {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = format
        return formatter
    }

    private static func fit(_ model: ModelDescriptorFacets, budget: Int64?) -> String {
        guard let budget, budget > 0, let required = model.estimatedRequiredRAMBytes else { return "—" }
        return required <= budget ? "yes" : "no"
    }

    private static func render(_ header: [String], rows: [[String]], numbered: Bool) -> String {
        var widths = header.map(\.count)
        for row in rows {
            for i in row.indices.dropLast() {
                widths[i] = max(widths[i], min(72, row[i].count))
            }
        }
        let indexWidth = String(rows.count).count
        let indent = 2 + (numbered ? indexWidth + 2 : 0)
        let metadataWidth = widths.dropFirst().reduce(0) { $0 + 2 + $1 }
        widths[0] = min(widths[0], max(header[0].count, 96 - indent - metadataWidth))
        func line(_ row: [String], index: String) -> String {
            let prefix = numbered ? padded(index, indexWidth) + "  " : ""
            let cells = row.enumerated().map { i, value in
                if i == 0, value.count > widths[0] {
                    return value + "\n" + String(repeating: " ", count: indent + widths[0])
                }
                return value.count >= widths[i] ? value : padded(value, widths[i])
            }
            return "  " + prefix + cells.joined(separator: "  ")
        }
        let title = line(header, index: "#")
        var lines = [title, "  " + String(repeating: "─", count: title.count - 2)]
        for (i, row) in rows.enumerated() {
            lines.append(line(row, index: String(i + 1)))
        }
        return lines.joined(separator: "\n")
    }
}
