import Foundation

extension SubmissionFormatter {
    static func buildKaggleHFE(_ artifact: BenchmarkRunArtifact, submit: BenchmarkSubmitSpec?) -> SubmissionPlan {
        let extraction = extractHFEDraws(from: artifact)
        var errors = extraction.errors
        let requestedSubset = submit?.subset?.trimmingCharacters(in: .whitespacesAndNewlines)
        let scorecard = HFEBenchmarkCore.score(
            draws: extraction.draws,
            k: HFEBenchmarkCore.officialPassK,
            explicitSubsetTag: requestedSubset?.isEmpty == false ? requestedSubset : nil
        )
        errors += validateHFECompleteness(
            artifact: artifact,
            scorecard: scorecard,
            requestedSubset: requestedSubset
        )
        let files = buildHFEBundleFiles(artifact: artifact, draws: extraction.draws, scorecard: scorecard)
        let competition = (requestedSubset?.isEmpty == false ? requestedSubset : nil) ?? "hfe-public"
        let msg = "Basalt HFE \(scorecard.subsetTag) family_pass^4=\(String(format: "%.4f", scorecard.familyPassPow4))"
        return SubmissionPlan(
            target: .kaggleHFE,
            files: files,
            cliCommand: ["kaggle", "competitions", "submit", "-c", competition, "-f", "submission.csv", "-m", msg],
            httpEndpoint: submit?.endpoint ?? "https://www.kaggle.com/api/v1/competitions/submissions/submit",
            requiredEnvVar: submit?.apiKeyEnv ?? "KAGGLE_API_TOKEN",
            validationErrors: errors
        )
    }

    private struct HFEDrawExtraction {
        var draws: [HFEDrawResult]
        var errors: [String]
    }

    private static func extractHFEDraws(from artifact: BenchmarkRunArtifact) -> HFEDrawExtraction {
        var draws: [HFEDrawResult] = []
        var errors: [String] = []
        var seenKeys: Set<String> = []
        for sample in artifact.samples {
            let trimmedID = sample.id.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmedID.isEmpty {
                errors.append("kaggle-hfe: sample has blank id")
                continue
            }
            let promptID = sample.metadata["hfe_prompt_id"] ?? trimmedID
            let familyID = sample.metadata["hfe_family_id"] ?? promptID
            let variantIndex = sample.metadata["hfe_variant_index"].flatMap(Int.init) ?? 0
            let drawIndex = sample.metadata["hfe_draw_index"].flatMap(Int.init) ?? 0
            let dedupKey = "\(promptID)#\(drawIndex)"
            if !seenKeys.insert(dedupKey).inserted {
                errors.append("kaggle-hfe: duplicate draw record for \(dedupKey)")
                continue
            }
            let rawModality = sample.metadata["hfe_modality"] ?? "text"
            let modality = HFEModality(rawValue: rawModality) ?? .text
            let capability = sample.metadata["hfe_capability"] ?? sample.category ?? "general"
            let seed = sample.metadata["hfe_seed"].flatMap(UInt64.init) ?? artifact.manifest.seed
            let gradeSource = sample.metadata["hfe_grade_source"] ?? "deterministic"
            let rawResponse = sample.metadata["hfe_raw_response"] ?? sample.answer
            var draw = HFEDrawResult(
                promptID: promptID,
                familyID: familyID,
                modality: modality,
                drawIndex: drawIndex,
                seed: seed,
                passed: sample.passed
            )
            draw.variantIndex = variantIndex
            draw.capability = capability
            draw.rawResponse = rawResponse
            draw.finalAnswer = sample.answer
            draw.reasoningTrace = sample.reasoningTrace
            draw.gradeSource = gradeSource
            draw.latencyMs = sample.latencyMs
            draw.ttftMs = sample.ttftMs
            draw.promptTokens = sample.promptTokens
            draw.completionTokens = sample.completionTokens
            draws.append(draw)
        }
        for (key, value) in artifact.scorecard.metrics where !value.isFinite {
            errors.append("kaggle-hfe: non-finite metric '\(key)'")
        }
        return HFEDrawExtraction(draws: draws, errors: errors)
    }

    private static func validateHFECompleteness(
        artifact: BenchmarkRunArtifact,
        scorecard: HFEScorecard,
        requestedSubset: String?
    ) -> [String] {
        let isHFEAdapter = artifact.manifest.adapters.contains { $0 == "hfe" || $0 == "humanitys-first-exam" }
            || artifact.samples.contains { $0.adapter == "hfe" || $0.adapter == "humanitys-first-exam" }
        let normalizedSubset = requestedSubset?.lowercased() ?? ""
        if normalizedSubset == "hfe-text-only" {
            return scorecard.completeness == .textOnlyOfficial
                ? []
                : ["kaggle-hfe: hfe-text-only requires \(HFEBenchmarkCore.officialTextPromptCount) text prompts (\(HFEBenchmarkCore.officialTextFamilyCount) families x 4 variants) x \(HFEBenchmarkCore.officialDefaultDraws) draws; got \(scorecard.textPrompts) text / \(scorecard.imagePrompts) image prompts across \(scorecard.totalFamilies) families (\(scorecard.totalDraws) draws)"]
        }
        if normalizedSubset == "hfe-image-only" {
            return scorecard.completeness == .imageOnlyOfficial
                ? []
                : ["kaggle-hfe: hfe-image-only requires \(HFEBenchmarkCore.officialImagePromptCount) image prompts (\(HFEBenchmarkCore.officialImageFamilyCount) families x 4 variants) x \(HFEBenchmarkCore.officialDefaultDraws) draws; got \(scorecard.imagePrompts) image / \(scorecard.textPrompts) text prompts across \(scorecard.totalFamilies) families (\(scorecard.totalDraws) draws)"]
        }
        let requiresFull = normalizedSubset == "full" || normalizedSubset == "hfe-full" || normalizedSubset == "hfe-public"
            || (normalizedSubset.isEmpty && isHFEAdapter)
        if requiresFull && scorecard.completeness != .fullOfficial {
            return ["kaggle-hfe: full official submission requires \(HFEBenchmarkCore.officialPromptCount) prompts (\(HFEBenchmarkCore.officialFamilyCount) families x 4 variants: \(HFEBenchmarkCore.officialTextPromptCount) text + \(HFEBenchmarkCore.officialImagePromptCount) image) x \(HFEBenchmarkCore.officialDefaultDraws) draws; got \(scorecard.totalPrompts) prompts (\(scorecard.textPrompts) text + \(scorecard.imagePrompts) image) across \(scorecard.totalFamilies) families (\(scorecard.totalDraws) draws) — pass --subset hfe-text-only or --subset hfe-smoke for non-full bundles"]
        }
        return []
    }

    private static func buildHFEBundleFiles(
        artifact: BenchmarkRunArtifact,
        draws: [HFEDrawResult],
        scorecard: HFEScorecard
    ) -> [SubmissionFile] {
        let csvData = renderHFESubmissionCSV(draws: draws, scorecard: scorecard)
        let jsonlData = renderHFEPredictionsJSONL(draws: draws)
        let scorecardData = encodeHFEJSON(scorecard)
        let markdownData = Data(renderHFEScorecardMarkdown(artifact: artifact, scorecard: scorecard).utf8)
        let modelIndexData = Data(renderHFEModelIndexYAML(artifact: artifact, scorecard: scorecard).utf8)
        let coreFiles = [
            SubmissionFile(relativePath: "submission.csv", data: csvData, contentType: "text/csv"),
            SubmissionFile(relativePath: "predictions.jsonl", data: jsonlData, contentType: "application/x-ndjson"),
            SubmissionFile(relativePath: "hfe_scorecard.json", data: scorecardData),
            SubmissionFile(relativePath: "scorecard.md", data: markdownData, contentType: "text/markdown"),
            SubmissionFile(relativePath: "model_index.yaml", data: modelIndexData, contentType: "application/x-yaml"),
        ]
        let manifestData = renderHFEIntegrityManifest(artifact: artifact, scorecard: scorecard, files: coreFiles)
        return coreFiles + [SubmissionFile(relativePath: "integrity_manifest.json", data: manifestData)]
    }
}

extension SubmissionFormatter {
    static func renderHFESubmissionCSV(draws: [HFEDrawResult], scorecard: HFEScorecard) -> Data {
        var promptPow: [String: Double] = [:]
        var familyPow: [String: Double] = [:]
        for fam in scorecard.families {
            familyPow[fam.familyID] = fam.passPowK
            for p in fam.promptScores { promptPow[p.promptID] = p.passPowK }
        }
        let sorted = draws.sorted { lhs, rhs in
            if lhs.familyID != rhs.familyID { return lhs.familyID < rhs.familyID }
            if lhs.variantIndex != rhs.variantIndex { return lhs.variantIndex < rhs.variantIndex }
            if lhs.promptID != rhs.promptID { return lhs.promptID < rhs.promptID }
            return lhs.drawIndex < rhs.drawIndex
        }
        var lines = ["prompt_id,family_id,variant_index,modality,capability,draw_index,seed,final_answer,passed,prompt_pass_pow4,family_pass_pow4"]
        for d in sorted {
            let fields = [
                csvEscape(d.promptID),
                csvEscape(d.familyID),
                String(d.variantIndex),
                csvEscape(d.modality.rawValue),
                csvEscape(d.capability),
                String(d.drawIndex),
                String(d.seed),
                csvEscape(d.finalAnswer),
                d.passed ? "true" : "false",
                String(format: "%.6f", promptPow[d.promptID] ?? 0.0),
                String(format: "%.6f", familyPow[d.familyID] ?? 0.0),
            ]
            lines.append(fields.joined(separator: ","))
        }
        return Data((lines.joined(separator: "\n") + "\n").utf8)
    }

    static func renderHFEPredictionsJSONL(draws: [HFEDrawResult]) -> Data {
        let rows: [[String: Any]] = draws.map { d in
            var row: [String: Any] = [
                "prompt_id": d.promptID,
                "family_id": d.familyID,
                "variant_index": d.variantIndex,
                "modality": d.modality.rawValue,
                "capability": d.capability,
                "draw_index": d.drawIndex,
                "seed": d.seed,
                "final_answer": d.finalAnswer,
                "passed": d.passed,
                "grade_source": d.gradeSource,
                "latency_ms": d.latencyMs,
                "prompt_tokens": d.promptTokens,
                "completion_tokens": d.completionTokens,
            ]
            if let ttft = d.ttftMs { row["ttft_ms"] = ttft }
            if let trace = d.reasoningTrace { row["reasoning_chars"] = trace.count }
            return row
        }
        return jsonLines(rows)
    }
}

extension SubmissionFormatter {
    static func renderHFEScorecardMarkdown(artifact: BenchmarkRunArtifact, scorecard: HFEScorecard) -> String {
        let modelName = artifact.samples.first?.model ?? artifact.manifest.composeName
        var lines = [
            "# Humanity's First Exam (HFE) Scorecard — \(modelName)",
            "",
            "- Completeness: `\(scorecard.completeness.rawValue)` (subset: `\(scorecard.subsetTag)`, official leaderboard eligible: `\(scorecard.completeness.isOfficialFull)`)",
            "- Coverage: `\(scorecard.totalFamilies)` families, `\(scorecard.totalPrompts)` prompts (`\(scorecard.textPrompts)` text + `\(scorecard.imagePrompts)` image), `\(scorecard.totalDraws)` draws (`k=\(scorecard.k)`)",
            "- Hardware: \(artifact.provenance.chip) (\(artifact.provenance.unifiedMemoryGB) GB UMA) | Commit: `\(artifact.provenance.gitCommit)`",
            "",
            "| Metric | Score |",
            "|---|---:|",
            String(format: "| Family pass^4 | %.4f |", scorecard.familyPassPow4),
            String(format: "| Family pass@4 | %.4f |", scorecard.familyPassAt4),
            String(format: "| Reliability Gap (pass@4 - pass^4) | %.4f |", scorecard.reliabilityGap),
            String(format: "| Prompt pass^4 | %.4f |", scorecard.promptPassPow4),
            String(format: "| Prompt pass@4 | %.4f |", scorecard.promptPassAt4),
        ]
        if let v = scorecard.textFamilyPassPow4 { lines.append(String(format: "| Text Family pass^4 | %.4f |", v)) }
        if let v = scorecard.imageFamilyPassPow4 { lines.append(String(format: "| Image Family pass^4 | %.4f |", v)) }
        if !scorecard.capabilities.isEmpty {
            lines.append("")
            lines.append("| Capability | Families | Prompts | Family pass^4 | Family pass@4 | Gap |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for cap in scorecard.capabilities {
                lines.append(String(
                    format: "| %@ | %d | %d | %.4f | %.4f | %.4f |",
                    cap.capability, cap.familyCount, cap.promptCount,
                    cap.familyPassPowK, cap.familyPassAtK, cap.reliabilityGap
                ))
            }
        }
        return lines.joined(separator: "\n") + "\n"
    }

    static func renderHFEModelIndexYAML(artifact: BenchmarkRunArtifact, scorecard: HFEScorecard) -> String {
        let modelName = artifact.samples.first?.model ?? artifact.manifest.composeName
        var lines = [
            "model-index:",
            "  - name: \(HFModelIndexRenderer.yamlScalar(modelName))",
            "    results:",
            "      - task:",
            "          type: multimodal-reliability",
            "          name: Humanity's First Exam (HFE)",
            "        dataset:",
            "          name: \(HFModelIndexRenderer.yamlScalar("Humanity's First Exam (\(scorecard.subsetTag))"))",
            "          type: kaggle/hfe-public",
            "          config: \(HFModelIndexRenderer.yamlScalar(scorecard.subsetTag))",
            "          split: evaluation",
            "        metrics:",
            "          - name: Family pass^4",
            "            type: hfe_family_pass_pow4",
            String(format: "            value: %.4f", scorecard.familyPassPow4),
            "            verified: \(scorecard.completeness.isOfficialFull ? "true" : "false")",
            "          - name: Family pass@4",
            "            type: hfe_family_pass_at4",
            String(format: "            value: %.4f", scorecard.familyPassAt4),
            "            verified: \(scorecard.completeness.isOfficialFull ? "true" : "false")",
            "          - name: Reliability Gap",
            "            type: hfe_reliability_gap",
            String(format: "            value: %.4f", scorecard.reliabilityGap),
            "            verified: \(scorecard.completeness.isOfficialFull ? "true" : "false")",
        ]
        if let textScore = scorecard.textFamilyPassPow4 {
            lines += [
                "          - name: Text Family pass^4",
                "            type: hfe_text_family_pass_pow4",
                String(format: "            value: %.4f", textScore),
                "            verified: \(scorecard.completeness == .fullOfficial || scorecard.completeness == .textOnlyOfficial ? "true" : "false")",
            ]
        }
        if let imgScore = scorecard.imageFamilyPassPow4 {
            lines += [
                "          - name: Image Family pass^4",
                "            type: hfe_image_family_pass_pow4",
                String(format: "            value: %.4f", imgScore),
                "            verified: \(scorecard.completeness == .fullOfficial || scorecard.completeness == .imageOnlyOfficial ? "true" : "false")",
            ]
        }
        return lines.joined(separator: "\n") + "\n"
    }

    static func renderHFEIntegrityManifest(
        artifact: BenchmarkRunArtifact,
        scorecard: HFEScorecard,
        files: [SubmissionFile]
    ) -> Data {
        var digests: [String: String] = [:]
        for file in files {
            digests[file.relativePath] = BasaltProvenance.sha256Hex(file.data)
        }
        let payload: [String: Any] = [
            "schema_version": 1,
            "run_id": artifact.manifest.runID,
            "subset_tag": scorecard.subsetTag,
            "completeness_status": scorecard.completeness.rawValue,
            "official_leaderboard_eligible": scorecard.completeness.isOfficialFull,
            "temperature": artifact.manifest.temperature,
            "seed": artifact.manifest.seed,
            "total_families": scorecard.totalFamilies,
            "total_prompts": scorecard.totalPrompts,
            "total_draws": scorecard.totalDraws,
            "git_commit": artifact.provenance.gitCommit,
            "chip": artifact.provenance.chip,
            "unified_memory_gb": artifact.provenance.unifiedMemoryGB,
            "file_sha256": digests,
        ]
        return jsonData(payload)
    }

    static func encodeHFEJSON<T: Encodable>(_ value: T) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        do {
            return try encoder.encode(value)
        } catch {
            return Data("{}".utf8)
        }
    }

    static func csvEscape(_ raw: String) -> String {
        let needsQuotes = raw.contains(",") || raw.contains("\"") || raw.contains("\n") || raw.contains("\r")
        guard needsQuotes else { return raw }
        return "\"\(raw.replacingOccurrences(of: "\"", with: "\"\""))\""
    }
}
