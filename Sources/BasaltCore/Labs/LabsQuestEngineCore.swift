import Foundation

public enum LabsCampaignID: String, CaseIterable, Codable, Equatable, Hashable, Identifiable, Sendable {
    case grandmastersForge
    case compressionAlchemy
    case surgeonAndShield

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .grandmastersForge: "Grandmaster’s Forge"
        case .compressionAlchemy: "Compression Alchemy"
        case .surgeonAndShield: "Surgeon and Shield"
        }
    }

    public var summaryKey: String {
        switch self {
        case .grandmastersForge: "Train chess and draughts adapters, combine them and test them in the arena."
        case .compressionAlchemy: "Compare size and quality at 8, 4, 3 and 2 bits."
        case .surgeonAndShield: "Inspect an attention head and check the effect of a repair."
        }
    }

    public var symbolName: String {
        switch self {
        case .grandmastersForge: "checkerboard.rectangle"
        case .compressionAlchemy: "square.3.layers.3d"
        case .surgeonAndShield: "shield"
        }
    }

    public var requiredQuestIDs: [String] {
        switch self {
        case .grandmastersForge: []
        case .compressionAlchemy: ["gf-macaq-graduate"]
        case .surgeonAndShield: ["gf-macaq-graduate"]
        }
    }
}

public enum LabsQuestPhase: String, CaseIterable, Codable, Equatable, Hashable, Sendable {
    case locked
    case hypothesis
    case run
    case takeaway
    case completed
}

public enum LabsBadge: String, CaseIterable, Codable, Equatable, Hashable, Identifiable, Sendable {
    case grandmasterForged
    case compressionAlchemist
    case shieldWarden
    case labsPolymath

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .grandmasterForged: "labs.badge.grandmaster"
        case .compressionAlchemist: "labs.badge.alchemy"
        case .shieldWarden: "labs.badge.shield"
        case .labsPolymath: "labs.badge.polymath"
        }
    }

    public var symbolName: String {
        switch self {
        case .grandmasterForged: "crown"
        case .compressionAlchemist: "sparkles"
        case .shieldWarden: "checkmark.shield"
        case .labsPolymath: "star.circle"
        }
    }
}

public enum LabsQuestError: Error, Equatable, Sendable {
    case unknownQuest(String)
    case campaignLocked(LabsCampaignID)
    case prerequisiteNotMet(questID: String, missing: [String])
    case invalidPhase(questID: String, expected: LabsQuestPhase, actual: LabsQuestPhase)
    case emptyInput(field: String)
    case snapshotNotFound(String)
}

public struct LabsRoutingSample: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let token: String
    public let expertLabelKey: String
    public let expertSlot: Int
    public let weight: Double

    public init(id: String, token: String, expertLabelKey: String, expertSlot: Int, weight: Double) {
        self.id = id
        self.token = token
        self.expertLabelKey = expertLabelKey
        self.expertSlot = expertSlot
        self.weight = weight.isFinite ? max(0, min(1, weight)) : 0
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let weight = try values.decode(Double.self, forKey: .weight)
        guard (0.0 ... 1).contains(weight) else {
            throw DecodingError.dataCorruptedError(forKey: .weight, in: values, debugDescription: "Expected a probability")
        }
        let id = try values.decode(String.self, forKey: .id)
        let token = try values.decode(String.self, forKey: .token)
        let label = try values.decode(String.self, forKey: .expertLabelKey)
        let slot = try values.decode(Int.self, forKey: .expertSlot)
        self.init(id: id, token: token, expertLabelKey: label, expertSlot: slot, weight: weight)
    }
}

public struct LabsQuestCopy: Codable, Equatable, Hashable, Sendable {
    public let titleKey: String
    public let promptKey: String
    public let takeawayHintKey: String
    public let defaultRunSummary: String

    public init(titleKey: String, promptKey: String, takeawayHintKey: String, defaultRunSummary: String) {
        self.titleKey = titleKey
        self.promptKey = promptKey
        self.takeawayHintKey = takeawayHintKey
        self.defaultRunSummary = defaultRunSummary
    }
}

public struct LabsQuestReward: Codable, Equatable, Hashable, Sendable {
    public let xp: UInt64
    public let badge: LabsBadge?
    public let artifactTag: String

    public init(xp: UInt64, badge: LabsBadge? = nil, artifactTag: String) {
        self.xp = xp
        self.badge = badge
        self.artifactTag = artifactTag
    }
}

public struct LabsQuestSpec: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let campaign: LabsCampaignID
    public let copy: LabsQuestCopy
    public let prerequisites: [String]
    public let reward: LabsQuestReward
    public let routingPreview: [LabsRoutingSample]

    public init(
        id: String,
        campaign: LabsCampaignID,
        copy: LabsQuestCopy,
        prerequisites: [String],
        reward: LabsQuestReward,
        routingPreview: [LabsRoutingSample] = []
    ) {
        self.id = id
        self.campaign = campaign
        self.copy = copy
        self.prerequisites = prerequisites
        self.reward = reward
        self.routingPreview = routingPreview
    }
}

public struct LabsQuestProgress: Codable, Equatable, Hashable, Sendable {
    public var questID: String
    public var phase: LabsQuestPhase
    public var hypothesis: String
    public var runSummary: String
    public var takeaway: String
    public var awardedXP: UInt64

    public init(
        questID: String,
        phase: LabsQuestPhase = .hypothesis,
        hypothesis: String = "",
        runSummary: String = "",
        takeaway: String = "",
        awardedXP: UInt64 = 0
    ) {
        self.questID = questID
        self.phase = phase
        self.hypothesis = hypothesis
        self.runSummary = runSummary
        self.takeaway = takeaway
        self.awardedXP = awardedXP
    }
}

public struct LabsSandboxSnapshot: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let label: String
    public let totalXP: UInt64
    public let earnedBadges: Set<LabsBadge>
    public let progressByQuest: [String: LabsQuestProgress]
    public let completedQuestIDs: Set<String>

    public init(
        id: String,
        label: String,
        totalXP: UInt64,
        earnedBadges: Set<LabsBadge>,
        progressByQuest: [String: LabsQuestProgress],
        completedQuestIDs: Set<String>
    ) {
        self.id = id
        self.label = label
        self.totalXP = totalXP
        self.earnedBadges = earnedBadges
        self.progressByQuest = progressByQuest
        self.completedQuestIDs = completedQuestIDs
    }
}

public struct LabsGraduationPayload: Codable, Equatable, Hashable, Sendable {
    public let campaign: LabsCampaignID
    public let presetID: String
    public let targetModeRawValue: String
    public let quantizationTag: String
    public let artifactTags: [String]
    public let totalXP: UInt64
    public private(set) var modelID: String?

    public init(campaign: LabsCampaignID, presetID: String, targetModeRawValue: String, quantizationTag: String, artifactTags: [String], totalXP: UInt64) {
        self.campaign = campaign; self.presetID = presetID; self.targetModeRawValue = targetModeRawValue
        self.quantizationTag = quantizationTag; self.artifactTags = artifactTags; self.totalXP = totalXP; self.modelID = nil
    }

    public func bound(toModelID modelID: String?) -> LabsGraduationPayload {
        var copy = self
        copy.modelID = modelID
        return copy
    }
}

public enum LabsQuestCatalog {
    public static let defaultQuestID = "gf-baseline"
    public static let allQuests: [LabsQuestSpec] = grandmastersForgeQuests + compressionAlchemyQuests + surgeonAndShieldQuests
    private static let questsByID: [String: LabsQuestSpec] = Dictionary(uniqueKeysWithValues: allQuests.map { ($0.id, $0) })

    public static func quest(id: String) -> LabsQuestSpec? {
        questsByID[id]
    }

    public static func quests(in campaign: LabsCampaignID) -> [LabsQuestSpec] {
        allQuests.filter { $0.campaign == campaign }
    }

    private static let chessRibbon: [LabsRoutingSample] = [
        LabsRoutingSample(id: "c1", token: "e4", expertLabelKey: "labs.expert.chess", expertSlot: 0, weight: 0.91),
        LabsRoutingSample(id: "c2", token: "Nf3", expertLabelKey: "labs.expert.chess", expertSlot: 0, weight: 0.87),
        LabsRoutingSample(id: "c3", token: "O-O", expertLabelKey: "labs.expert.tactics", expertSlot: 2, weight: 0.78),
    ]

    private static let mixedRibbon: [LabsRoutingSample] = [
        LabsRoutingSample(id: "m1", token: "e4", expertLabelKey: "labs.expert.chess", expertSlot: 0, weight: 0.92),
        LabsRoutingSample(id: "m2", token: "c3-d4", expertLabelKey: "labs.expert.draughts", expertSlot: 1, weight: 0.89),
        LabsRoutingSample(id: "m3", token: "mate", expertLabelKey: "labs.expert.tactics", expertSlot: 2, weight: 0.84),
        LabsRoutingSample(id: "m4", token: "king", expertLabelKey: "labs.expert.draughts", expertSlot: 1, weight: 0.76),
        LabsRoutingSample(id: "m5", token: "eval", expertLabelKey: "labs.expert.quant", expertSlot: 3, weight: 0.81),
    ]

    private static let grandmastersForgeQuests: [LabsQuestSpec] = [
        LabsQuestSpec(
            id: "gf-baseline",
            campaign: .grandmastersForge,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.gf.baseline.title",
                promptKey: "labs.quest.gf.baseline.prompt",
                takeawayHintKey: "labs.quest.gf.baseline.hint",
                defaultRunSummary: "labs.quest.gf.baseline.runSummary"
            ),
            prerequisites: [],
            reward: LabsQuestReward(xp: 100, artifactTag: "arena-baseline"),
            routingPreview: chessRibbon
        ),
        LabsQuestSpec(
            id: "gf-train-chess",
            campaign: .grandmastersForge,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.gf.chess.title",
                promptKey: "labs.quest.gf.chess.prompt",
                takeawayHintKey: "labs.quest.gf.chess.hint",
                defaultRunSummary: "labs.quest.gf.chess.runSummary"
            ),
            prerequisites: ["gf-baseline"],
            reward: LabsQuestReward(xp: 150, artifactTag: "chess-adapter"),
            routingPreview: chessRibbon
        ),
        LabsQuestSpec(
            id: "gf-train-draughts",
            campaign: .grandmastersForge,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.gf.draughts.title",
                promptKey: "labs.quest.gf.draughts.prompt",
                takeawayHintKey: "labs.quest.gf.draughts.hint",
                defaultRunSummary: "labs.quest.gf.draughts.runSummary"
            ),
            prerequisites: ["gf-train-chess"],
            reward: LabsQuestReward(xp: 150, artifactTag: "draughts-adapter"),
            routingPreview: mixedRibbon
        ),
        LabsQuestSpec(
            id: "gf-adapter-forge",
            campaign: .grandmastersForge,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.gf.forge.title",
                promptKey: "labs.quest.gf.forge.prompt",
                takeawayHintKey: "labs.quest.gf.forge.hint",
                defaultRunSummary: "labs.quest.gf.forge.runSummary"
            ),
            prerequisites: ["gf-train-chess", "gf-train-draughts"],
            reward: LabsQuestReward(xp: 200, artifactTag: "lora-dora-forge"),
            routingPreview: mixedRibbon
        ),
        LabsQuestSpec(
            id: "gf-assemble-moe",
            campaign: .grandmastersForge,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.gf.moe.title",
                promptKey: "labs.quest.gf.moe.prompt",
                takeawayHintKey: "labs.quest.gf.moe.hint",
                defaultRunSummary: "labs.quest.gf.moe.runSummary"
            ),
            prerequisites: ["gf-adapter-forge"],
            reward: LabsQuestReward(xp: 250, artifactTag: "moe-btx-graft"),
            routingPreview: mixedRibbon
        ),
        LabsQuestSpec(
            id: "gf-macaq-graduate",
            campaign: .grandmastersForge,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.gf.macaq.title",
                promptKey: "labs.quest.gf.macaq.prompt",
                takeawayHintKey: "labs.quest.gf.macaq.hint",
                defaultRunSummary: "labs.quest.gf.macaq.runSummary"
            ),
            prerequisites: ["gf-assemble-moe"],
            reward: LabsQuestReward(xp: 350, badge: .grandmasterForged, artifactTag: "macaq-4bit-arena"),
            routingPreview: mixedRibbon
        ),
    ]
}

private extension LabsQuestCatalog {
    static let compressionAlchemyQuests: [LabsQuestSpec] = [
        LabsQuestSpec(
            id: "ca-pareto-bits",
            campaign: .compressionAlchemy,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.ca.pareto.title",
                promptKey: "labs.quest.ca.pareto.prompt",
                takeawayHintKey: "labs.quest.ca.pareto.hint",
                defaultRunSummary: "labs.quest.ca.pareto.runSummary"
            ),
            prerequisites: [],
            reward: LabsQuestReward(xp: 180, artifactTag: "pareto-bits")
        ),
        LabsQuestSpec(
            id: "ca-matryoshka-slice",
            campaign: .compressionAlchemy,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.ca.matryoshka.title",
                promptKey: "labs.quest.ca.matryoshka.prompt",
                takeawayHintKey: "labs.quest.ca.matryoshka.hint",
                defaultRunSummary: "labs.quest.ca.matryoshka.runSummary"
            ),
            prerequisites: ["ca-pareto-bits"],
            reward: LabsQuestReward(xp: 200, artifactTag: "matryoshka-slice")
        ),
        LabsQuestSpec(
            id: "ca-photon-distill",
            campaign: .compressionAlchemy,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.ca.photon.title",
                promptKey: "labs.quest.ca.photon.prompt",
                takeawayHintKey: "labs.quest.ca.photon.hint",
                defaultRunSummary: "labs.quest.ca.photon.runSummary"
            ),
            prerequisites: ["ca-matryoshka-slice"],
            reward: LabsQuestReward(xp: 260, badge: .compressionAlchemist, artifactTag: "photon-distill")
        ),
    ]

    static let surgeonAndShieldQuests: [LabsQuestSpec] = [
        LabsQuestSpec(
            id: "ss-xray-head",
            campaign: .surgeonAndShield,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.ss.xray.title",
                promptKey: "labs.quest.ss.xray.prompt",
                takeawayHintKey: "labs.quest.ss.xray.hint",
                defaultRunSummary: "labs.quest.ss.xray.runSummary"
            ),
            prerequisites: [],
            reward: LabsQuestReward(xp: 180, artifactTag: "xray-head")
        ),
        LabsQuestSpec(
            id: "ss-steering-patch",
            campaign: .surgeonAndShield,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.ss.steering.title",
                promptKey: "labs.quest.ss.steering.prompt",
                takeawayHintKey: "labs.quest.ss.steering.hint",
                defaultRunSummary: "labs.quest.ss.steering.runSummary"
            ),
            prerequisites: ["ss-xray-head"],
            reward: LabsQuestReward(xp: 200, artifactTag: "steering-patch")
        ),
        LabsQuestSpec(
            id: "ss-struq-audit",
            campaign: .surgeonAndShield,
            copy: LabsQuestCopy(
                titleKey: "labs.quest.ss.struq.title",
                promptKey: "labs.quest.ss.struq.prompt",
                takeawayHintKey: "labs.quest.ss.struq.hint",
                defaultRunSummary: "labs.quest.ss.struq.runSummary"
            ),
            prerequisites: ["ss-steering-patch"],
            reward: LabsQuestReward(xp: 260, badge: .shieldWarden, artifactTag: "struq-audit")
        ),
    ]
}

public struct LabsQuestEngineCore: Codable, Equatable, Sendable {
    public private(set) var totalXP: UInt64
    public private(set) var earnedBadges: Set<LabsBadge>
    public private(set) var progressByQuest: [String: LabsQuestProgress]
    public private(set) var completedQuestIDs: Set<String>
    public private(set) var snapshots: [LabsSandboxSnapshot]
    public private(set) var activeCampaign: LabsCampaignID

    public init(
        totalXP: UInt64 = 0,
        earnedBadges: Set<LabsBadge> = [],
        progressByQuest: [String: LabsQuestProgress] = [:],
        completedQuestIDs: Set<String> = [],
        snapshots: [LabsSandboxSnapshot] = [],
        activeCampaign: LabsCampaignID = .grandmastersForge
    ) {
        self.totalXP = totalXP
        self.earnedBadges = earnedBadges
        self.progressByQuest = progressByQuest
        self.completedQuestIDs = completedQuestIDs
        self.snapshots = snapshots
        self.activeCampaign = activeCampaign
    }

    public static func saturatingAddXP(_ lhs: UInt64, _ rhs: UInt64) -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? UInt64.max : sum
    }

    public var level: UInt64 {
        (totalXP / 250) + 1
    }

    public func isCampaignUnlocked(_ campaign: LabsCampaignID) -> Bool {
        campaign.requiredQuestIDs.allSatisfy { completedQuestIDs.contains($0) }
    }

    public func missingPrerequisites(for questID: String) -> [String] {
        guard let spec = LabsQuestCatalog.quest(id: questID) else { return [] }
        return spec.prerequisites.filter { !completedQuestIDs.contains($0) }
    }

    public func completedCount(in campaign: LabsCampaignID) -> Int {
        LabsQuestCatalog.quests(in: campaign).filter { completedQuestIDs.contains($0.id) }.count
    }

    public func phase(for questID: String) -> LabsQuestPhase {
        guard let spec = LabsQuestCatalog.quest(id: questID) else { return .locked }
        if completedQuestIDs.contains(questID) { return .completed }
        if !isCampaignUnlocked(spec.campaign) || !missingPrerequisites(for: questID).isEmpty {
            return .locked
        }
        return progressByQuest[questID]?.phase ?? .hypothesis
    }

    public func progress(for questID: String) -> LabsQuestProgress {
        var current = progressByQuest[questID] ?? LabsQuestProgress(questID: questID)
        current.phase = phase(for: questID)
        return current
    }

    public mutating func selectCampaign(_ campaign: LabsCampaignID) throws(LabsQuestError) {
        guard isCampaignUnlocked(campaign) else { throw .campaignLocked(campaign) }
        activeCampaign = campaign
    }

    public mutating func lockHypothesis(_ text: String, for questID: String) throws(LabsQuestError) {
        let spec = try requireEligibleQuest(questID, expected: .hypothesis)
        let trimmed = try requireNonEmpty(text, field: "hypothesis")
        var entry = progressByQuest[spec.id] ?? LabsQuestProgress(questID: spec.id)
        entry.hypothesis = trimmed
        entry.phase = .run
        progressByQuest[spec.id] = entry
    }

    public mutating func recordRun(summary: String, for questID: String) throws(LabsQuestError) {
        let spec = try requireEligibleQuest(questID, expected: .run)
        let trimmed = try requireNonEmpty(summary, field: "runSummary")
        var entry = progressByQuest[spec.id] ?? LabsQuestProgress(questID: spec.id)
        entry.runSummary = trimmed
        entry.phase = .takeaway
        progressByQuest[spec.id] = entry
    }

    public mutating func recordTakeaway(_ text: String, for questID: String) throws(LabsQuestError) {
        let spec = try requireEligibleQuest(questID, expected: .takeaway)
        let trimmed = try requireNonEmpty(text, field: "takeaway")
        var entry = progressByQuest[spec.id] ?? LabsQuestProgress(questID: spec.id)
        entry.takeaway = trimmed
        entry.phase = .completed
        entry.awardedXP = spec.reward.xp
        progressByQuest[spec.id] = entry
        if completedQuestIDs.insert(spec.id).inserted {
            totalXP = Self.saturatingAddXP(totalXP, spec.reward.xp)
            if let badge = spec.reward.badge { earnedBadges.insert(badge) }
            if completedQuestIDs.count == LabsQuestCatalog.allQuests.count {
                earnedBadges.insert(.labsPolymath)
            }
        }
    }

    @discardableResult
    public mutating func createSnapshot(id: String, label: String) -> LabsSandboxSnapshot {
        let snapshot = LabsSandboxSnapshot(
            id: id,
            label: label,
            totalXP: totalXP,
            earnedBadges: earnedBadges,
            progressByQuest: progressByQuest,
            completedQuestIDs: completedQuestIDs
        )
        if let idx = snapshots.firstIndex(where: { $0.id == id }) {
            snapshots[idx] = snapshot
        } else {
            snapshots.append(snapshot)
        }
        return snapshot
    }

    public mutating func rollback(to snapshotID: String) throws(LabsQuestError) {
        guard let snapshot = snapshots.first(where: { $0.id == snapshotID }) else {
            throw .snapshotNotFound(snapshotID)
        }
        totalXP = snapshot.totalXP
        earnedBadges = snapshot.earnedBadges
        progressByQuest = snapshot.progressByQuest
        completedQuestIDs = snapshot.completedQuestIDs
        if !isCampaignUnlocked(activeCampaign) {
            activeCampaign = .grandmastersForge
        }
    }

    public func graduationPayload(for campaign: LabsCampaignID = .grandmastersForge) -> LabsGraduationPayload? {
        let quests = LabsQuestCatalog.quests(in: campaign)
        guard !quests.isEmpty, quests.allSatisfy({ completedQuestIDs.contains($0.id) }) else {
            return nil
        }
        var xpSum: UInt64 = 0
        for quest in quests {
            let earned = progressByQuest[quest.id]?.awardedXP ?? quest.reward.xp
            xpSum = Self.saturatingAddXP(xpSum, earned)
        }
        return LabsGraduationPayload(
            campaign: campaign,
            presetID: "labs-\(campaign.rawValue)-macaq-4bit",
            targetModeRawValue: "simple",
            quantizationTag: "macaq-4bit",
            artifactTags: quests.map(\.reward.artifactTag),
            totalXP: xpSum
        )
    }

    private func requireEligibleQuest(_ questID: String, expected: LabsQuestPhase) throws(LabsQuestError) -> LabsQuestSpec {
        guard let spec = LabsQuestCatalog.quest(id: questID) else { throw .unknownQuest(questID) }
        guard isCampaignUnlocked(spec.campaign) else { throw .campaignLocked(spec.campaign) }
        let missing = missingPrerequisites(for: spec.id)
        guard missing.isEmpty else { throw .prerequisiteNotMet(questID: spec.id, missing: missing) }
        let actual = phase(for: spec.id)
        guard actual == expected else { throw .invalidPhase(questID: spec.id, expected: expected, actual: actual) }
        return spec
    }

    private func requireNonEmpty(_ raw: String, field: String) throws(LabsQuestError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw .emptyInput(field: field) }
        return trimmed
    }
}
