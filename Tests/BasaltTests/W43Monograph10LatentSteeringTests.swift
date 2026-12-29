import Foundation
import Testing
@testable import BasaltCore

@Suite("Monograph 10 Chapter 5 latent steering spec and value core (#1829)")
struct W43Monograph10LatentSteeringTests {
    @Test("All five Chapter 5 steering methods validate cleanly", arguments: [
        "sae_steering", "ssae", "inn_steer", "rofb", "babel_opium",
    ])
    func allValidMethodsValidateWithoutIssues(method: String) {
        var spec = ComposeLatentSteeringSpec(
            method: method,
            targetLayers: [20, 24],
            strength: 1.5,
            targetSparsityK: 10,
            feedbackGain: 0.5,
            languages: ["ru", "en", "zh-Hans"]
        )
        spec.opiumSanitization = true
        #expect(spec.issues.isEmpty)
    }

    @Test("ComposeLatentSteeringSpec encodes and decodes snake_case JSON fields faithfully")
    func snakeCaseCodableRoundTrip() throws {
        let rawJSON = """
        {
          "method": "babel_opium",
          "target_layers": [13, 16, 21],
          "strength": 1.25,
          "target_sparsity_k": 8,
          "feedback_gain": 0.08,
          "languages": ["ru", "en", "ja"],
          "opium_sanitization": true
        }
        """
        let decoded = try JSONDecoder().decode(ComposeLatentSteeringSpec.self, from: Data(rawJSON.utf8))
        #expect(decoded.method == "babel_opium")
        #expect(decoded.targetLayers == [13, 16, 21])
        #expect(decoded.strength == 1.25)
        #expect(decoded.targetSparsityK == 8)
        #expect(decoded.feedbackGain == 0.08)
        #expect(decoded.languages == ["ru", "en", "ja"])
        #expect(decoded.opiumSanitization == true)
        #expect(decoded.issues.isEmpty)

        let reencoded = try JSONEncoder().encode(decoded)
        let roundTripped = try JSONDecoder().decode(ComposeLatentSteeringSpec.self, from: reencoded)
        #expect(roundTripped == decoded)
    }

    @Test("Invalid spec fields emit structured ComposeSpec issues on every field path")
    func invalidFieldsReportStructuredIssues() {
        let invalid = ComposeLatentSteeringSpec(
            method: "unknown_method",
            targetLayers: [4, -1],
            strength: .infinity,
            targetSparsityK: 0,
            feedbackGain: 2.5,
            languages: ["ru", "123", "x"]
        )
        let paths = Set(invalid.issues.map(\.path))
        #expect(paths.contains("latent_steering.method"))
        #expect(paths.contains("latent_steering.target_layers"))
        #expect(paths.contains("latent_steering.strength"))
        #expect(paths.contains("latent_steering.target_sparsity_k"))
        #expect(paths.contains("latent_steering.feedback_gain"))
        #expect(paths.contains("latent_steering.languages"))

        let emptyCollections = ComposeLatentSteeringSpec(
            method: "rofb",
            targetLayers: [],
            strength: .nan,
            targetSparsityK: -2,
            feedbackGain: -0.01,
            languages: []
        )
        let prefixed = Set(emptyCollections.issues(prefix: "models.chat.latent_steering").map(\.path))
        #expect(prefixed.contains("models.chat.latent_steering.target_layers"))
        #expect(prefixed.contains("models.chat.latent_steering.strength"))
        #expect(prefixed.contains("models.chat.latent_steering.target_sparsity_k"))
        #expect(prefixed.contains("models.chat.latent_steering.feedback_gain"))
        #expect(prefixed.contains("models.chat.latent_steering.languages"))

        let boundaryValid = ComposeLatentSteeringSpec(method: "rofb", feedbackGain: 0.0)
        let upperValid = ComposeLatentSteeringSpec(method: "rofb", feedbackGain: 2.0)
        #expect(boundaryValid.issues.isEmpty)
        #expect(upperValid.issues.isEmpty)
    }

    @Test("SAE-Steering updates only selected sparse coordinates linearly and ignores out-of-range indices")
    func saeSteeringIsStrictlySparseAndLinear() {
        let base = [1.0, -2.0, 3.0, 4.0, 5.0]
        let steered = ComposeLatentSteeringCore.applySAESteering(
            activations: base,
            selectedIndices: [1, 3, -1, 99],
            weights: [0.5, -1.5, 10.0, 10.0],
            alpha: 2.0
        )
        #expect(steered.count == base.count)
        #expect(steered[0] == base[0])
        #expect(abs(steered[1] - (-1.0)) < 1e-12)
        #expect(steered[2] == base[2])
        #expect(abs(steered[3] - 1.0) < 1e-12)
        #expect(steered[4] == base[4])

        let denseLookup = ComposeLatentSteeringCore.applySAESteering(
            activations: base,
            selectedIndices: [2],
            weights: [0.1, 0.2, 0.75, 0.4, 0.5],
            alpha: 4.0
        )
        #expect(abs(denseLookup[2] - 6.0) < 1e-12)
        #expect(denseLookup[0] == base[0] && denseLookup[4] == base[4])

        let noop = ComposeLatentSteeringCore.applySAESteering(
            activations: base,
            selectedIndices: [1],
            weights: [2.0],
            alpha: 0.0
        )
        #expect(noop == base)
    }

    @Test("SSAE dynamic sparsity controller masks top-k magnitudes and converges to target entropy from above and below")
    func ssaeDynamicSparsityConvergesMonotonically() {
        let scores = [0.4, -3.0, 1.2, 3.0, 0.1, -0.2]
        let step = ComposeLatentSteeringCore.stepSSAEDynamicSparsity(
            latentScores: scores,
            currentK: 2,
            targetEntropy: Foundation.log(2.0),
            minK: 1,
            maxK: 5
        )
        #expect(step.activeIndices == [1, 3])
        #expect(step.maskedLatents == [0.0, -3.0, 0.0, 3.0, 0.0, 0.0])
        #expect(abs(step.observedEntropy - Foundation.log(2.0)) < 1e-12)
        #expect(step.nextK == 2)
        #expect(step.lambdaMultiplier == 1.0)

        let uniform = Array(repeating: 1.0, count: 6)
        let targetH = Foundation.log(3.0)
        var kFromHigh = 6
        var kFromLow = 1
        for _ in 0 ..< 5 {
            let highStep = ComposeLatentSteeringCore.stepSSAEDynamicSparsity(
                latentScores: uniform, currentK: kFromHigh, targetEntropy: targetH, minK: 1, maxK: 6
            )
            if kFromHigh > 3 { #expect(highStep.lambdaMultiplier > 1.0) }
            kFromHigh = highStep.nextK

            let lowStep = ComposeLatentSteeringCore.stepSSAEDynamicSparsity(
                latentScores: uniform, currentK: kFromLow, targetEntropy: targetH, minK: 1, maxK: 6
            )
            if kFromLow < 3 { #expect(lowStep.lambdaMultiplier < 1.0) }
            kFromLow = lowStep.nextK
        }
        #expect(kFromHigh == 3)
        #expect(kFromLow == 3)

        let emptyStep = ComposeLatentSteeringCore.stepSSAEDynamicSparsity(
            latentScores: [], currentK: 4, targetEntropy: 1.0, minK: 2, maxK: 5
        )
        #expect(emptyStep.activeIndices.isEmpty && emptyStep.nextK == 2)
    }
}

extension W43Monograph10LatentSteeringTests {
    @Test("INNSteer affine coupling rectifies, steers with inverse Jacobian modulation, and inverts with negligible round-trip error")
    func innSteerForwardAndInverseRoundTrip() {
        let hidden = [1.5, -0.75, 2.25, 0.5]
        let scale = [Foundation.log(2.0), -Foundation.log(2.0), 0.3, -0.6]
        let shift = [0.25, -1.0, 0.5, 2.0]
        let delta = [1.0, 1.0, -0.5, 0.25]

        let result = ComposeLatentSteeringCore.innSteerForwardAndInverse(
            hidden: hidden,
            scale: scale,
            shift: shift,
            steeringDelta: delta
        )
        #expect(result.roundTripError < 1e-12)
        #expect(abs(result.logDetJacobian - scale.reduce(0.0, +)) < 1e-12)
        for i in hidden.indices {
            let expectedZ = Foundation.exp(scale[i]) * hidden[i] + shift[i]
            let expectedSteered = hidden[i] + Foundation.exp(-scale[i]) * delta[i]
            #expect(abs(result.rectifiedLatent[i] - expectedZ) < 1e-12)
            #expect(abs(result.steeredLatent[i] - (expectedZ + delta[i])) < 1e-12)
            #expect(abs(result.steeredHidden[i] - expectedSteered) < 1e-12)
        }

        let zeroDelta = ComposeLatentSteeringCore.innSteerForwardAndInverse(
            hidden: hidden,
            scale: scale,
            shift: shift,
            steeringDelta: Array(repeating: 0.0, count: hidden.count)
        )
        for i in hidden.indices {
            #expect(abs(zeroDelta.steeredHidden[i] - hidden[i]) < 1e-12)
        }
    }

    @Test("RoFB closed-loop readout feedback contracts error, respects maxNormDelta clipping, and preserves orthogonal subspace")
    func rofbClosedLoopFeedbackAndClipping() {
        let hidden = [1.0, 2.0, -1.5]
        let direction = [3.0, 4.0, 0.0]

        let clipped = ComposeLatentSteeringCore.stepRoFBReadoutFeedback(
            hidden: hidden,
            readoutDirection: direction,
            targetProjection: 10.0,
            feedbackGain: 1.0,
            maxNormDelta: 0.5
        )
        #expect(clipped.wasClipped)
        #expect(abs(clipped.appliedNormDelta - 0.5) < 1e-12)
        #expect(abs(clipped.updatedHidden[2] - hidden[2]) < 1e-12)

        var state = hidden
        var prevAbsError = Double.infinity
        for _ in 0 ..< 6 {
            let step = ComposeLatentSteeringCore.stepRoFBReadoutFeedback(
                hidden: state,
                readoutDirection: direction,
                targetProjection: 5.0,
                feedbackGain: 0.5,
                maxNormDelta: 10.0
            )
            #expect(!step.wasClipped)
            #expect(abs(step.residualError) < prevAbsError)
            prevAbsError = abs(step.residualError)
            state = step.updatedHidden
        }
        #expect(prevAbsError < 0.06)

        let zeroDir = ComposeLatentSteeringCore.stepRoFBReadoutFeedback(
            hidden: hidden,
            readoutDirection: [0.0, 0.0, 0.0],
            targetProjection: 2.0,
            feedbackGain: 1.0,
            maxNormDelta: 1.0
        )
        #expect(zeroDir.updatedHidden == hidden && !zeroDir.wasClipped)
    }

    @Test("Listing 5 RoFB recurrent pairwise repulsion moves uncertain tokens away from confident differing tokens")
    func rofbRecurrentPairwiseRepulsionMatchesListing5() {
        let latents = [
            [0.0, 0.0],
            [10.0, 0.0],
        ]
        let unembed = [
            [1.0, 0.0],
            [-1.0, 0.0],
        ]
        let next = ComposeLatentSteeringCore.rofbRecurrentStep(
            latents: latents,
            unembedWeight: unembed,
            gamma: 0.5
        )
        #expect(next[0][0] < 0.0)
        #expect(abs(next[0][1]) < 1e-12)
        #expect(abs(next[1][0] - 10.0) < 1e-6)
        #expect(abs(next[1][1]) < 1e-12)

        let unchanged = ComposeLatentSteeringCore.rofbRecurrentStep(
            latents: latents,
            unembedWeight: unembed,
            gamma: 0.0
        )
        #expect(unchanged == latents)
    }
}

extension W43Monograph10LatentSteeringTests {
    @Test("BabelSteering + OPIUM Gram-Schmidt projection eliminates collateral leakage along non-orthogonal preserved subspaces")
    func babelSteeringOpiumZeroLeakageInvariant() {
        let hidden = [1.0, 2.0, 3.0, 4.0]
        let source = [0.2, 0.4, 0.1, -0.3]
        let target = [1.2, -0.6, 2.1, 1.7]
        let preserved = [
            [1.0, 1.0, 0.0, 0.0],
            [2.0, 2.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ]

        let steered = ComposeLatentSteeringCore.applyBabelSteeringOPIUM(
            hidden: hidden,
            sourceVec: source,
            targetVec: target,
            preservedSubspace: preserved,
            alpha: 1.5
        )
        let delta = zip(steered, hidden).map(-)
        for protected in preserved {
            let leakage = zip(delta, protected).map(*).reduce(0.0, +)
            #expect(abs(leakage) < 1e-12)
        }
        #expect(abs(delta[3] - 1.5 * (target[3] - source[3])) < 1e-12)

        let fullyProtected = ComposeLatentSteeringCore.applyBabelSteeringOPIUM(
            hidden: hidden,
            sourceVec: [0.0, 0.0, 0.0, 0.0],
            targetVec: [3.0, 2.0, 1.0, 0.0],
            preservedSubspace: preserved,
            alpha: 2.0
        )
        for i in hidden.indices {
            #expect(abs(fullyProtected[i] - hidden[i]) < 1e-12)
        }
    }

    @Test("Listing 5 BabelSteering hook injects true refusal on target layer and ablates orthogonal false refusal on all layers")
    func babelSteeringHookStepMatchesListing5() {
        let layers = [
            [1.0, 2.0, 0.5],
            [0.5, -1.0, 1.5],
            [-0.5, 0.75, 2.0],
        ]
        let rTrue = [1.0, 0.0, 0.0]
        let rFalse = [1.0, 1.0, 0.0]
        let steered = ComposeLatentSteeringCore.babelSteeringHookStep(
            hiddenStatesAllLayers: layers,
            trueRefusal: rTrue,
            falseRefusal: rFalse,
            targetLayer: 1,
            alpha: 1.5,
            lambda: 1.0
        )
        #expect(steered.count == layers.count)
        for ell in layers.indices {
            #expect(abs(steered[ell][1]) < 1e-12)
            #expect(abs(steered[ell][2] - layers[ell][2]) < 1e-12)
            let expectedX = layers[ell][0] + (ell == 1 ? 1.5 : 0.0)
            #expect(abs(steered[ell][0] - expectedX) < 1e-12)
        }
    }
}
