import Foundation
import Testing
@testable import BasaltCore

@Suite("AlphaEvolve PHOTON Schedule Mutator (H-T3) and Metal Tile Superoptimizer (H-K1)")
struct AlphaEvolveScheduleMutatorTests {
    @Test("PHOTON schedule candidate enforces strict simplex, unlikelihood, boundary, and learning-rate bounds")
    func photonCandidateStrictBoundsValidation() throws {
        let valid = PHOTONLossScheduleCandidate(
            srklWeight: 0.50, ceWeight: 0.30, jsdWeight: 0.20,
            unlikelihoodWeight: 0.05, boundary4Weight: 0.40, boundary16Weight: 0.35, learningRate: 2e-4
        )
        #expect(valid.isValid)
        #expect(abs(valid.simplexSum - 1.0) < 1e-12)

        let badSimplex = PHOTONLossScheduleCandidate(
            srklWeight: 0.70, ceWeight: 0.50, jsdWeight: 0.20,
            unlikelihoodWeight: 0.05, boundary4Weight: 0.40, boundary16Weight: 0.35, learningRate: 2e-4
        )
        #expect(!badSimplex.isValid)
        #expect(throws: MathFrontierCoreError.self) { try badSimplex.validate() }

        let badLR = PHOTONLossScheduleCandidate(
            srklWeight: 0.50, ceWeight: 0.30, jsdWeight: 0.20,
            unlikelihoodWeight: 0.05, boundary4Weight: 0.40, boundary16Weight: 0.35, learningRate: 0.25
        )
        #expect(!badLR.isValid)

        let nanCandidate = PHOTONLossScheduleCandidate(
            srklWeight: .nan, ceWeight: 0.50, jsdWeight: 0.50,
            unlikelihoodWeight: 0.05, boundary4Weight: 0.40, boundary16Weight: 0.35, learningRate: 2e-4
        )
        #expect(!nanCandidate.isValid)

        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(PHOTONLossScheduleCandidate.self, from: encoded)
        #expect(decoded == valid)
    }

    @Test("PHOTON schedule evolution is bit-for-bit deterministic for the same seed and preserves valid elites")
    func photonScheduleEvolutionDeterminism() throws {
        let observation = PHOTONMultiMetricObservation(
            phase: 2, valKL: 0.42, valPPL: 8.6, ceBoundary: 0.38,
            passkey: 0.88, distinct4: 0.79, repeat3GramRate: 0.18
        )
        let seeds = [
            PHOTONLossScheduleCandidate.defaultBaseline,
            PHOTONLossScheduleCandidate(
                srklWeight: 0.35, ceWeight: 0.40, jsdWeight: 0.25,
                unlikelihoodWeight: 0.10, boundary4Weight: 0.55, boundary16Weight: 0.45, learningRate: 1.5e-4
            ),
        ]
        let config = PHOTONScheduleEvolutionConfig(
            generations: 8, populationSize: 12, eliteCount: 4, mutationScale: 0.08, seed: 2026
        )

        let runA = try PHOTONScheduleMutator.evolve(initial: seeds, observation: observation, config: config)
        let runB = try PHOTONScheduleMutator.evolve(initial: seeds, observation: observation, config: config)

        #expect(runA == runB)
        #expect(!runA.antiRepetitionTriggered)
        #expect(runA.elites.count == 4)
        #expect(runA.generationBestScores.count == 8)

        let allValid = runA.elites.allSatisfy { $0.candidate.isValid }
        #expect(allValid)
    }

    @Test("PHOTON Pareto dominance rewards high passkey and low valKL while penalizing repeat3GramRate and boundary CE")
    func photonObservationParetoDominance() throws {
        let strongObs = PHOTONMultiMetricObservation(
            phase: 2, valKL: 0.25, valPPL: 6.1, ceBoundary: 0.15,
            passkey: 0.94, distinct4: 0.85, repeat3GramRate: 0.08
        )
        let weakObs = PHOTONMultiMetricObservation(
            phase: 2, valKL: 1.15, valPPL: 18.4, ceBoundary: 0.95,
            passkey: 0.35, distinct4: 0.30, repeat3GramRate: 0.72
        )
        let strongFit = try PHOTONScheduleMutator.evaluateObservation(strongObs)
        let weakFit = try PHOTONScheduleMutator.evaluateObservation(weakObs)
        #expect(strongFit.dominates(weakFit))
        #expect(!weakFit.dominates(strongFit))
    }

    @Test("PHOTON Pareto frontier extraction retains mutually non-dominated schedules and excludes dominated entries")
    func photonParetoFrontierExtraction() {
        let qualityHeavy = PHOTONScoredSchedule(
            candidate: PHOTONLossScheduleCandidate.defaultBaseline,
            fitness: PHOTONParetoFitness(qualityObjective: 0.92, recallObjective: 0.50, diversityObjective: 0.45, scalarScore: 0.632)
        )
        let diversityHeavy = PHOTONScoredSchedule(
            candidate: PHOTONLossScheduleCandidate(
                srklWeight: 0.20, ceWeight: 0.45, jsdWeight: 0.35,
                unlikelihoodWeight: 0.20, boundary4Weight: 0.50, boundary16Weight: 0.50, learningRate: 1e-4
            ),
            fitness: PHOTONParetoFitness(qualityObjective: 0.70, recallObjective: 0.65, diversityObjective: 0.88, scalarScore: 0.7365)
        )
        let dominated = PHOTONScoredSchedule(
            candidate: PHOTONLossScheduleCandidate(
                srklWeight: 0.80, ceWeight: 0.10, jsdWeight: 0.10,
                unlikelihoodWeight: 0.0, boundary4Weight: 0.10, boundary16Weight: 0.10, learningRate: 5e-4
            ),
            fitness: PHOTONParetoFitness(qualityObjective: 0.60, recallObjective: 0.40, diversityObjective: 0.30, scalarScore: 0.44)
        )

        let frontier = PHOTONScheduleMutator.paretoFrontier([dominated, qualityHeavy, diversityHeavy])
        #expect(frontier.count == 2)
        #expect(frontier.contains(qualityHeavy))
        #expect(frontier.contains(diversityHeavy))
        #expect(!frontier.contains(dominated))
    }

    @Test("High repeat3GramRate observation (0.849) triggers anti-repetition damping reducing srklWeight within simplex")
    func photonAntiRepetitionReaction() throws {
        let collapsedObs = PHOTONMultiMetricObservation(
            phase: 2, valKL: 0.65, valPPL: 11.4, ceBoundary: 0.52,
            passkey: 0.41, distinct4: 0.19, repeat3GramRate: 0.849
        )
        let initial = PHOTONLossScheduleCandidate(
            srklWeight: 0.65, ceWeight: 0.20, jsdWeight: 0.15,
            unlikelihoodWeight: 0.04, boundary4Weight: 0.45, boundary16Weight: 0.40, learningRate: 3e-4
        )

        let damped = try PHOTONScheduleMutator.applyAntiRepetitionDamping(to: initial, observation: collapsedObs)
        #expect(damped.isValid)
        #expect(damped.srklWeight < initial.srklWeight)
        #expect(damped.ceWeight > initial.ceWeight)
        #expect(damped.jsdWeight > initial.jsdWeight)
        #expect(damped.unlikelihoodWeight > initial.unlikelihoodWeight)
        #expect(abs(damped.simplexSum - 1.0) < 1e-12)

        let evolved = try PHOTONScheduleMutator.evolve(
            initial: [initial],
            observation: collapsedObs,
            config: PHOTONScheduleEvolutionConfig(generations: 6, populationSize: 12, eliteCount: 4, mutationScale: 0.06, seed: 77)
        )
        #expect(evolved.antiRepetitionTriggered)
        #expect(evolved.best.candidate.isValid)
        #expect(evolved.best.candidate.srklWeight < initial.srklWeight)
        #expect(evolved.best.candidate.ceWeight + evolved.best.candidate.jsdWeight > initial.ceWeight + initial.jsdWeight)
        #expect(abs(evolved.best.candidate.simplexSum - 1.0) < 1e-12)

        let allValidAndReduced = evolved.elites.allSatisfy {
            $0.candidate.isValid && $0.candidate.srklWeight < initial.srklWeight
        }
        #expect(allValidAndReduced)
    }
}

extension AlphaEvolveScheduleMutatorTests {
    @Test("Metal tile legality gate rejects candidates exceeding 32768 bytes or non-power-of-two vectorWidth")
    func metalTileLegalityGate() throws {
        let legalTile = MetalTileScheduleCandidate(
            blockM: 64, blockN: 64, blockK: 32, padBytes: 4, vectorWidth: 4, simdGroups: 8, bytesPerElement: 2
        )
        #expect(legalTile.isLegal)
        #expect(legalTile.threadgroupBytes <= MetalTileScheduleCandidate.maxThreadgroupBytes)
        let legalScore = try AlphaEvolveMetalTileSearch.evaluate(legalTile)
        #expect(legalScore.isLegal)
        #expect(legalScore.etaRoofline > 0.0 && legalScore.etaRoofline <= 1.0)

        let oversizedTile = MetalTileScheduleCandidate(
            blockM: 128, blockN: 128, blockK: 64, padBytes: 16, vectorWidth: 4, simdGroups: 8, bytesPerElement: 2
        )
        #expect(oversizedTile.threadgroupBytes > MetalTileScheduleCandidate.maxThreadgroupBytes)
        #expect(!oversizedTile.isLegal)
        let oversizedScore = try AlphaEvolveMetalTileSearch.evaluate(oversizedTile)
        #expect(!oversizedScore.isLegal)
        #expect(oversizedScore.compositeScore == 0.0)

        let badVectorWidth = MetalTileScheduleCandidate(
            blockM: 32, blockN: 32, blockK: 32, padBytes: 4, vectorWidth: 3, simdGroups: 4, bytesPerElement: 2
        )
        #expect(!badVectorWidth.isLegal)
        let badVecScore = try AlphaEvolveMetalTileSearch.evaluate(badVectorWidth)
        #expect(!badVecScore.isLegal)

        let nonPow2Vec = MetalTileScheduleCandidate(
            blockM: 32, blockN: 32, blockK: 32, padBytes: 4, vectorWidth: 6, simdGroups: 4, bytesPerElement: 2
        )
        #expect(!nonPow2Vec.isLegal)
        #expect(throws: MathFrontierCoreError.self) { try nonPow2Vec.validateLegality() }
    }

    @Test("Metal roofline eta equals T_roofline / T_measured and padding lowers bank conflict penalty")
    func metalRooflineEtaAndBankConflictScoring() throws {
        let spec = MetalRooflineSpec.appleSiliconDefault
        let unpadded = MetalTileScheduleCandidate(
            blockM: 64, blockN: 64, blockK: 64, padBytes: 0, vectorWidth: 4, simdGroups: 8, bytesPerElement: 2
        )
        let padded = MetalTileScheduleCandidate(
            blockM: 64, blockN: 64, blockK: 64, padBytes: 4, vectorWidth: 4, simdGroups: 8, bytesPerElement: 2
        )

        let tRoofline = try spec.rooflineSeconds(bytesPerElement: 2)
        let measured = tRoofline / 0.80
        let unpaddedScore = try AlphaEvolveMetalTileSearch.evaluate(unpadded, spec: spec, measuredSeconds: measured)
        let paddedScore = try AlphaEvolveMetalTileSearch.evaluate(padded, spec: spec, measuredSeconds: measured)

        #expect(abs(unpaddedScore.etaRoofline - 0.80) < 1e-9)
        #expect(abs(paddedScore.etaRoofline - 0.80) < 1e-9)
        #expect(paddedScore.bankConflictPenalty < unpaddedScore.bankConflictPenalty)
        #expect(paddedScore.bankConflictPenalty == 0.0)
        #expect(paddedScore.compositeScore > unpaddedScore.compositeScore)
    }

    @Test("AlphaEvolve Metal tile search improves composite roofline fitness monotonically and deterministically")
    func metalTileEvolutionMonotonicImprovement() throws {
        let weakStart = MetalTileScheduleCandidate(
            blockM: 16, blockN: 16, blockK: 16, padBytes: 0, vectorWidth: 1, simdGroups: 1, bytesPerElement: 2
        )
        let illegalStart = MetalTileScheduleCandidate(
            blockM: 128, blockN: 128, blockK: 64, padBytes: 16, vectorWidth: 4, simdGroups: 8, bytesPerElement: 2
        )
        let startScore = try AlphaEvolveMetalTileSearch.evaluate(weakStart)
        let config = MetalTileSearchConfig(
            generations: 12, populationSize: 16, eliteCount: 4, seed: 9001, spec: .appleSiliconDefault
        )

        let runA = try AlphaEvolveMetalTileSearch.search(initial: [weakStart, illegalStart], config: config)
        let runB = try AlphaEvolveMetalTileSearch.search(initial: [weakStart, illegalStart], config: config)

        #expect(runA == runB)
        #expect(runA.rejectedIllegalCount >= 1)
        #expect(runA.generationBestScores.count == 12)

        for idx in 1 ..< runA.generationBestScores.count {
            #expect(runA.generationBestScores[idx] >= runA.generationBestScores[idx - 1])
        }
        let finalScore = try #require(runA.generationBestScores.last)
        #expect(finalScore > startScore.compositeScore)
        #expect(runA.best.score.isLegal)
        #expect(runA.best.candidate.threadgroupBytes <= MetalTileScheduleCandidate.maxThreadgroupBytes)

        let allLegalElites = runA.elites.allSatisfy {
            $0.score.isLegal && $0.candidate.threadgroupBytes <= MetalTileScheduleCandidate.maxThreadgroupBytes
        }
        #expect(allLegalElites)
    }
}
