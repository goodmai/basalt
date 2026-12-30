import Foundation

package struct MicroJevCartridge: Sendable, Codable, Equatable {
    package enum Task: String, Codable, Sendable {
        case shell = "jev_shell"
        case legal = "jev_legal"
        case router = "jev_router"

        var expectedChoices: [String] {
            switch self {
            case .shell: ["SAFE", "DANGEROUS"]
            case .legal: ["SAFE", "RISKY"]
            case .router: ["CODE", "MATH", "SEARCH", "CREATIVE", "REFUSE"]
            }
        }
    }

    package let task: Task
    package let choices: [String]
    package let choiceTokenIDs: [Int]
    package let donorBias: [Double]
    package let promptTemplate: String

    enum CodingKeys: String, CodingKey {
        case task, choices
        case choiceTokenIDs = "choice_token_ids"
        case donorBias = "donor_bias"
        case promptTemplate = "prompt_template"
    }

    package init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        task = try c.decode(Task.self, forKey: .task)
        choices = try c.decode([String].self, forKey: .choices)
        choiceTokenIDs = try c.decode([Int].self, forKey: .choiceTokenIDs)
        donorBias = try c.decode([Double].self, forKey: .donorBias)
        promptTemplate = try c.decode(String.self, forKey: .promptTemplate)
        guard choices == task.expectedChoices, choiceTokenIDs.count == choices.count,
              Set(choiceTokenIDs).count == choices.count,
              choiceTokenIDs.allSatisfy({ (0 ... Int(Int32.max)).contains($0) }),
              donorBias.count == choices.count, donorBias.allSatisfy(\.isFinite) else {
            throw DecodingError.dataCorruptedError(forKey: .choices, in: c, debugDescription: "Invalid Micro-Jev choice mapping")
        }
        let parts = promptTemplate.components(separatedBy: "{input}")
        guard parts.count == 2, !parts.contains(where: { $0.contains("{") || $0.contains("}") }) else {
            throw DecodingError.dataCorruptedError(forKey: .promptTemplate, in: c, debugDescription: "Expected one {input} placeholder")
        }
    }

    package func supports(_ profile: MicroJevProfile) -> Bool {
        switch profile {
        case .shellGuard: task == .shell
        case .legalClauseRisk: task == .legal
        case .fiveWayIntentRouter: false
        case .custom(let labels): labels == choices
        }
    }

    package func prompt(_ input: String) -> String {
        promptTemplate.replacingOccurrences(of: "{input}", with: input)
    }

    package func calibratedLogits(_ raw: [Float]) throws(BasaltError) -> [Double] {
        guard raw.count == choices.count, raw.allSatisfy(\.isFinite) else {
            throw .inferenceError("Invalid Micro-Jev choice logits")
        }
        return zip(raw, donorBias).map { Double($0) - $1 }
    }
}
