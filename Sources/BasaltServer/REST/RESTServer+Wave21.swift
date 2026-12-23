import BasaltCore
import Foundation
import Hummingbird

package struct Wave21Services: Sendable {
    package var proObservabilityHost: any ProObservabilityHost
    package var proPrincipalRegistry: ProPrincipalRegistry?
    package var auditHost: any AuditExecutionHost
    package var distillationHost: any DistillationRunHost
    package var labsCampaignHost: any LabsCampaignHost
    package var corpusHost: any CorpusExecutionHost
    package var postizClient: PostizClientActor?
    package var vikadoClient: VikadoClientActor?

    package init(
        proObservabilityHost: any ProObservabilityHost = UnavailableProObservabilityHost(),
        auditHost: any AuditExecutionHost = OfflineAuditExecutionHost(),
        distillationHost: any DistillationRunHost = UnavailableDistillationRunHost(),
        labsCampaignHost: any LabsCampaignHost = UnavailableLabsCampaignHost(),
        corpusHost: any CorpusExecutionHost = UnavailableCorpusExecutionHost()
    ) {
        self.proObservabilityHost = proObservabilityHost
        self.proPrincipalRegistry = nil
        self.auditHost = auditHost
        self.distillationHost = distillationHost
        self.labsCampaignHost = labsCampaignHost
        self.corpusHost = corpusHost
        self.postizClient = nil
        self.vikadoClient = nil
    }
}

extension RESTServer {
    package func withWave21Services(_ services: Wave21Services) -> RESTServer {
        var server = self
        server.wave21 = services
        return server
    }

    package var serverSessionID: String { webAdminState.benchmarkSession }

    package static func canonicalMasterDigest(for apiKey: String?) -> String {
        let trimmed = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? "" : CanonicalManifestDigest.sha256Hex(of: Data(trimmed.utf8))
    }

    package static func makeMasterPrincipalRegistry(apiKey: String?, serverSessionID: String) -> ProPrincipalRegistry {
        let digest = canonicalMasterDigest(for: apiKey)
        guard !digest.isEmpty else { return ProPrincipalRegistry() }
        return ProPrincipalRegistry(principals: [
            TrustedPrincipal(principalID: digest, serverSessionID: serverSessionID, isActive: true)
        ])
    }

    private var canonicalMasterDigest: String {
        Self.canonicalMasterDigest(for: config.apiKey)
    }

    private var effectivePrincipalRegistry: ProPrincipalRegistry {
        wave21.proPrincipalRegistry ?? fallbackPrincipalRegistry
    }

    func addWave21NativeRoutes(to v1: RouterGroup<BasicRequestContext>) {
        let principalID = canonicalMasterDigest
        let configured = !principalID.isEmpty
        let sessionID = webAdminState.benchmarkSession
        let registry = effectivePrincipalRegistry
        let checkActive: @Sendable (String) async -> Bool = { id in await registry.isActive(id) }
        DatasetsCatalogController(
            masterKey: config.apiKey,
            host: wave21.corpusHost,
            accountActive: checkActive
        ).add(to: v1)
        if let postizClient = wave21.postizClient ?? Self.defaultPostizClient() {
            PostizController(
                client: postizClient,
                masterKey: config.apiKey,
                serverSessionID: sessionID,
                allowedOrigins: config.allowedOrigins,
                isPrincipalActive: checkActive
            ).add(to: v1)
        }
        let vikadoClient = wave21.vikadoClient ?? VikadoClientActor()
        VikadoController(
            client: vikadoClient,
            masterKeyConfigured: configured,
            allowedOrigins: config.allowedOrigins,
            loopbackPort: config.restPort,
            principalResolver: { request in
                guard configured,
                      request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] == "master" else {
                    return nil
                }
                return VikadoTrustedPrincipal(principalID: principalID, serverSessionID: sessionID)
            },
            accountValidator: checkActive
        )
        .withPrincipalRegistry(registry)
        .add(to: v1)
        let cutStormConfig = CutStormConfig.fromEnvironment()
        CutStormController(
            client: URLSessionCutStormClient(config: cutStormConfig),
            config: cutStormConfig,
            masterKeyConfigured: configured,
            allowedOrigins: config.allowedOrigins,
            loopbackPort: config.restPort
        ).add(to: v1)
    }

    private static func defaultPostizClient() -> PostizClientActor? {
        let baseURL = BasaltEnvironment.live.postizBaseURL ?? PostizEndpointPolicy.cloudDefaultURL.absoluteString
        guard let config = try? PostizConfiguration(pinnedBaseURLString: baseURL) else { return nil }
        return PostizClientActor(configuration: config)
    }

    func addWave21AdminRoutes(
        to api: RouterGroup<BasicRequestContext>,
        state: WebAdminStateActor
    ) {
        let principalID = canonicalMasterDigest
        let configured = !principalID.isEmpty
        let sessionID = state.benchmarkSession
        let registry = effectivePrincipalRegistry
        let checkActive: @Sendable (String) async -> Bool = { id in await registry.isActive(id) }
        let access = ProObservabilityAccessConfig(
            configured: configured,
            researchTools: researchTools,
            toolFilter: toolFilter,
            serverSessionID: sessionID,
            masterKeyDigest: principalID
        )
        ProObservabilityController(
            host: wave21.proObservabilityHost,
            access: access,
            principalRegistry: registry
        ).add(to: api)
        let auditPolicy = AuditAccessPolicy(
            configured: configured,
            allowedOrigins: config.allowedOrigins,
            resolvePrincipal: { _ in
                configured ? AuditServerPrincipal(principalID: principalID, serverSessionID: sessionID) : nil
            },
            isAccountActive: checkActive
        )
        AuditCenterController(
            registry: state.auditJobs,
            host: wave21.auditHost,
            inventory: .current,
            accessPolicy: auditPolicy
        ).add(to: api)
        DistillationRunsController(
            registry: state.distillationRuns(using: wave21.distillationHost),
            configured: configured,
            serverSessionID: sessionID,
            resolvePrincipal: { _ in configured ? principalID : nil },
            accountActive: checkActive
        ).add(to: api)
        LabsCampaignsController(
            state: state.labsCampaigns(using: wave21.labsCampaignHost),
            configuredMasterKey: config.apiKey,
            serverSessionID: sessionID,
            isAccountActive: checkActive,
            principalIDResolver: { _ in configured ? principalID : nil }
        ).add(to: api)
    }
}
