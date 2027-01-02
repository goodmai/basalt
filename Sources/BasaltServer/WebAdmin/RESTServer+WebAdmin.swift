import Foundation
import HTTPTypes
import Hummingbird
import BasaltCore

extension RESTServer {
    func addWebAdminRoutes(
        to router: Router<BasicRequestContext>,
        readModel: ReadModelSource,
        state: WebAdminStateActor,
        hardwareProbe: @escaping @Sendable () -> WebAdminHardwareSnapshot = WebAdminHardwareProbe.live,
        clock: @escaping @Sendable () -> Date = { Date() },
        adminLibrary: AdminLibraryController? = nil
    ) {
        let adminGroup = router.group("/admin")
        adminGroup.add(middleware: WebAdminGuardMiddleware(listener: listener, allowedOrigins: config.allowedOrigins))
        WebAdminController(
            orchestrator: orchestrator,
            readModel: readModel,
            state: state,
            hardwareProbe: hardwareProbe,
            clock: clock
        ).add(to: adminGroup)
        ComposeBlocksController(
            access: composeBlockAccess, configured: config.apiKey?.isEmpty == false,
            editor: readModel.compose?.editBlocks, livePreview: readModel.compose?.preview
        ).add(to: adminGroup.group("/api/compose/blocks"))
        StudioJobsController(
            registry: state.studioJobs, host: studioHost, configured: config.apiKey?.isEmpty == false
        ).add(to: adminGroup.group("/api/studio"))
        (adminLibrary ?? AdminLibraryController()).addRoutes(to: adminGroup.group("/api"))
        SimpleSelectionController(
            source: readModel, state: state, root: simpleRoot, key: config.apiKey, usesHarness: !config.harnessRouting.isEmpty
        ).add(to: adminGroup.group("/api"))
        addWave21AdminRoutes(to: adminGroup.group("/api"), state: state)
        let configured = config.apiKey?.isEmpty == false
        let audit = adminGroup.group("/api/audit")
        audit.get("/methods") { request, _ in
            guard configured, request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] == "master" else {
                return ProviderErrorResponse.response(status: .unauthorized, message: "unauthorized", shape: .native)
            }
            guard RequestGuardMiddleware.allowsBrowser(request) else {
                return ProviderErrorResponse.response(status: .forbidden, message: "forbidden", shape: .native)
            }
            guard request.method == .get, request.uri.query == nil,
                  let body = try? await request.body.collect(upTo: 1), body.readableBytes == 0 else {
                return ProviderErrorResponse.response(status: .badRequest, message: "invalid", shape: .native)
            }
            return try WebAdminController.jsonResponse(.ok, AuditCapabilityInventory.current, cacheControl: "no-store")
        }
    }

    package func makeWebAdminRouter(
        state: WebAdminStateActor,
        hardwareProbe: @escaping @Sendable () -> WebAdminHardwareSnapshot = WebAdminHardwareProbe.live,
        clock: @escaping @Sendable () -> Date = { Date() }
    ) -> Router<BasicRequestContext> {
        let defaultId = config.modelId ?? config.modelPath.split(separator: "/").last.map { String($0) } ?? "basalt"
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: RequestGuardMiddleware(bindHost: config.host, listener: listener, allowedOrigins: config.allowedOrigins))
        if !(config.apiKey ?? "").isEmpty || !config.virtualKeys.isEmpty || !(config.telemetryKey ?? "").isEmpty {
            router.add(middleware: APIKeyAuthenticator(
                apiKey: config.apiKey ?? "",
                virtualKeys: config.virtualKeys,
                strictHealthOnly: config.strictNonHealthAuth,
                telemetryKey: config.telemetryKey
            ))
        }
        router.add(middleware: JSONNestingLimitMiddleware(zeroCopyBody: config.experimentalZeroCopyBody))
        let readModel = ReadModelSource(orchestrator: orchestrator, defaultModelId: defaultId, pipelines: pipelines, compose: compose)
        addWebAdminRoutes(to: router, readModel: readModel, state: state, hardwareProbe: hardwareProbe, clock: clock, adminLibrary: adminLibrary)
        return router
    }
}
