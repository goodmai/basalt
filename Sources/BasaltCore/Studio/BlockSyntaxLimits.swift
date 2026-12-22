import Foundation

package enum BlockSyntaxLimits {
    package static func admits(_ source: String) -> Bool {
        guard !source.unicodeScalars.contains(where: {
            $0 != "\n" && CharacterSet.newlines.contains($0)
        }) else { return false }
        for line in source.split(separator: "\n") {
            let indent = line.prefix(while: { $0 == " " }).count
            guard indent <= 8, admitsLine(line.dropFirst(indent)) else { return false }
        }
        return true
    }

    private static func admitsLine(_ line: Substring) -> Bool {
        visible(line) != nil
    }

    static func visible(_ line: Substring) -> Substring? {
        let body = line.hasPrefix("- id: ") ? line.dropFirst(2) : line
        var depth = 0
        var quoted = false
        var escaped = false
        var previous: Unicode.Scalar = " "
        var end = body.endIndex
        for position in body.unicodeScalars.indices {
            let c = body.unicodeScalars[position]
            if quoted {
                if escaped { escaped = false }
                else if c == "\\" { escaped = true }
                else if c == "\"" { quoted = false }
            } else if c == "#" && previous == " " {
                end = position
                break
            } else if !bounded(c, after: previous, quoted: &quoted, depth: &depth) {
                return nil
            }
            previous = c
        }
        guard depth == 0, !quoted else { return nil }
        return line[..<end]
    }

    private static func bounded(
        _ c: Unicode.Scalar, after previous: Unicode.Scalar, quoted: inout Bool, depth: inout Int
    ) -> Bool {
        switch c {
        case "\"":
            guard previous == " " || previous == "[" else { return false }
            quoted = true
        case "[", "{":
            depth += 1
        case "]", "}":
            depth -= 1
        case " ":
            if previous == "-" { return false }
        case "a"..."z", "A"..."Z", "0"..."9", "-", "_", ".", ":", ",": break
        default: return false
        }
        return (0...3).contains(depth)
    }
}
