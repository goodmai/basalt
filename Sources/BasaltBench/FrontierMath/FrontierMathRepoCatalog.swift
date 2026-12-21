import Foundation

public enum FrontierMathLab: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case openai
    case anthropic
    case googleDeepMind = "google-deepmind"

    public var displayName: String {
        switch self {
        case .openai: "OpenAI"
        case .anthropic: "Anthropic"
        case .googleDeepMind: "Google DeepMind"
        }
    }
}

public enum FrontierMathLabFilter: String, Sendable, Codable, CaseIterable, Equatable {
    case all
    case openai
    case anthropic
    case deepmind

    public func matches(_ lab: FrontierMathLab) -> Bool {
        switch self {
        case .all: true
        case .openai: lab == .openai
        case .anthropic: lab == .anthropic
        case .deepmind: lab == .googleDeepMind
        }
    }
}

public struct FrontierMathRepoEntry: Sendable, Codable, Equatable, Hashable {
    public var id: String
    public var lab: FrontierMathLab
    public var repo: String
    public var defaultBranch: String
    public var license: String
    public var trackedArtifacts: [String]
    public var hypothesisTags: [String]

    public init(
        id: String,
        lab: FrontierMathLab,
        repo: String,
        license: String,
        trackedArtifacts: [String],
        hypothesisTags: [String]
    ) {
        self.id = id
        self.lab = lab
        self.repo = repo
        self.defaultBranch = "main"
        self.license = license
        self.trackedArtifacts = trackedArtifacts
        self.hypothesisTags = hypothesisTags
    }

    public var owner: String {
        String(repo.split(separator: "/", maxSplits: 1).first ?? "")
    }

    public var name: String {
        let parts = repo.split(separator: "/", maxSplits: 1)
        return parts.count == 2 ? String(parts[1]) : repo
    }

    public var htmlURLString: String {
        "https://github.com/\(repo)"
    }

    enum CodingKeys: String, CodingKey {
        case id, lab, repo, license
        case defaultBranch = "default_branch"
        case trackedArtifacts = "tracked_artifacts"
        case hypothesisTags = "hypothesis_tags"
    }
}

public enum FrontierMathRepoCatalog {
    public static let all: [FrontierMathRepoEntry] = [
        FrontierMathRepoEntry(
            id: "openai-math",
            lab: .openai,
            repo: "openai/math",
            license: "Apache-2.0",
            trackedArtifacts: ["CONTENTS.md", "preprints", "lean", "reasoning_traces"],
            hypothesisTags: ["H-Q1", "H-Q2", "H-I1", "H-I2", "H-K1"]
        ),
        FrontierMathRepoEntry(
            id: "openai-prm800k",
            lab: .openai,
            repo: "openai/prm800k",
            license: "MIT",
            trackedArtifacts: ["prm800k/data", "prm800k/grading"],
            hypothesisTags: ["H-Q1", "H-I1", "H-K2"]
        ),
        FrontierMathRepoEntry(
            id: "anthropic-formal-math",
            lab: .anthropic,
            repo: "anthropics/formal-math",
            license: "Apache-2.0",
            trackedArtifacts: ["README.md", "formalization.yaml", "Challenge.lean", "Solution.lean", "comparator"],
            hypothesisTags: ["H-Q2", "H-I2", "H-K1", "H-K2"]
        ),
        FrontierMathRepoEntry(
            id: "anthropic-fermats-last-theorem",
            lab: .anthropic,
            repo: "anthropics/fermats-last-theorem",
            license: "Apache-2.0",
            trackedArtifacts: ["README.md", "lakefile.toml", "FLT"],
            hypothesisTags: ["H-Q2", "H-I2", "H-K1"]
        ),
        FrontierMathRepoEntry(
            id: "deepmind-superhuman",
            lab: .googleDeepMind,
            repo: "google-deepmind/superhuman",
            license: "Apache-2.0",
            trackedArtifacts: ["imobench", "aletheia"],
            hypothesisTags: ["H-Q1", "H-Q2", "H-I1", "H-I2"]
        ),
        FrontierMathRepoEntry(
            id: "deepmind-alphaevolve",
            lab: .googleDeepMind,
            repo: "google-deepmind/alphaevolve",
            license: "Apache-2.0",
            trackedArtifacts: ["matmul_tensor_decompositions", "omega"],
            hypothesisTags: ["H-I1", "H-K1", "H-K2"]
        ),
        FrontierMathRepoEntry(
            id: "deepmind-alphaevolve-problems",
            lab: .googleDeepMind,
            repo: "google-deepmind/alphaevolve_repository_of_problems",
            license: "Apache-2.0",
            trackedArtifacts: ["status.json", "problems"],
            hypothesisTags: ["H-Q1", "H-I1", "H-K1"]
        ),
        FrontierMathRepoEntry(
            id: "deepmind-formal-conjectures",
            lab: .googleDeepMind,
            repo: "google-deepmind/formal-conjectures",
            license: "Apache-2.0",
            trackedArtifacts: ["FormalConjectures", "lakefile.toml"],
            hypothesisTags: ["H-Q2", "H-I2", "H-K1", "H-K2"]
        ),
        FrontierMathRepoEntry(
            id: "deepmind-alphageometry2",
            lab: .googleDeepMind,
            repo: "google-deepmind/alphageometry2",
            license: "Apache-2.0",
            trackedArtifacts: ["README.md", "imo_ag_30.txt"],
            hypothesisTags: ["H-Q1", "H-I2", "H-K2"]
        ),
    ]

    public static func entries(for filter: FrontierMathLabFilter = .all) -> [FrontierMathRepoEntry] {
        all.filter { filter.matches($0.lab) }
    }

    public static func entry(id: String) -> FrontierMathRepoEntry? {
        all.first { $0.id == id }
    }

    public static func entry(repo: String) -> FrontierMathRepoEntry? {
        let target = repo.lowercased()
        return all.first { $0.repo.lowercased() == target }
    }

    public static func renderCatalogMarkdown(filter: FrontierMathLabFilter = .all) -> String {
        let rows = entries(for: filter)
        var lines = [
            "# Frontier Math Repository Catalog (#1310)",
            "",
            "| ID | Lab | Repository | License | Tracked Artifacts | #1310 Hypotheses |",
            "|---|---|---|---|---|---|",
        ]
        for entry in rows {
            let artifacts = entry.trackedArtifacts.joined(separator: ", ")
            let hypotheses = entry.hypothesisTags.joined(separator: ", ")
            lines.append("| `\(entry.id)` | \(entry.lab.displayName) | `\(entry.repo)` | \(entry.license) | \(artifacts) | \(hypotheses) |")
        }
        return lines.joined(separator: "\n")
    }
}
