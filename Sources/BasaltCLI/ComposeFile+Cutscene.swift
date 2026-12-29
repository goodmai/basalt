import BasaltCore
import Foundation
import Yams

extension ComposeFile.Walk {
    mutating func cutsceneGraph(_ node: Node?) -> CutsceneVideoComposeSpec? {
        guard let node else { return nil }
        let count = issues.count
        checkCutsceneFields(node, section: "cutscene_graph", path: "cutscene_graph")
        guard issues.count == count else { return nil }
        do {
            return try YAMLDecoder().decode(CutsceneVideoComposeSpec.self, from: node)
        } catch {
            issue("cutscene_graph", node, "invalid cutscene value \(error)")
            return nil
        }
    }

    private mutating func checkCutsceneFields(_ node: Node, section: String, path: String) {
        guard let values = fields(node, path: path, section: section) else { return }
        for field in ComposeSchema.sections[section] ?? [] {
            let child = "\(path).\(field.name)"
            guard let value = values[field.name] else {
                if ComposeSchema.requiresCutsceneField(field.name, section: section) {
                    issue(child, node, "required by the cutscene graph")
                }
                continue
            }
            switch field.kind {
            case .section(let next):
                checkCutsceneFields(value, section: next, path: child)
            case .choice(let options):
                if let name = text(value, child), !options.contains(name) {
                    issue(child, value, "expected one of \(options.joined(separator: ", "))")
                }
            case .names: _ = list(value, child)
            case .number: _ = number(value, child)
            case .boolean: _ = boolean(value, child)
            case .integer:
                if field.name == "seed_stride" {
                    if value.scalar.flatMap({ UInt64($0.string) }) == nil { issue(child, value, "expected an unsigned integer") }
                } else {
                    _ = integer(value, child)
                }
            default: _ = text(value, child)
            }
        }
    }
}
