import Foundation
import Hummingbird
import BasaltCore

extension RESTServer {
    func addWebAdminRoutes(
        to router: Router<BasicRequestContext>,
        readModel: ReadModelSource,
        state: WebAdminStateActor = WebAdminStateActor(),
        hardwareProbe: @escaping @Sendable () -> WebAdminHardwareSnapshot = WebAdminHardwareProbe.live,
        clock: @escaping @Sendable () -> Date = { Date() },
        adminLibrary: AdminLibraryController? = nil
    ) {
        let adminGroup = router.group("/admin")
        adminGroup.add(middleware: WebAdminGuardMiddleware(bindPort: config.restPort, allowedOrigins: config.allowedOrigins))
        WebAdminController(
            orchestrator: orchestrator,
            readModel: readModel,
            state: state,
            hardwareProbe: hardwareProbe,
            clock: clock
        ).add(to: adminGroup)
        (adminLibrary ?? AdminLibraryController()).addRoutes(to: adminGroup.group("/api"))
    }

    package func makeWebAdminRouter(
        state: WebAdminStateActor,
        hardwareProbe: @escaping @Sendable () -> WebAdminHardwareSnapshot = WebAdminHardwareProbe.live,
        clock: @escaping @Sendable () -> Date = { Date() }
    ) -> Router<BasicRequestContext> {
        let defaultId = config.modelId ?? config.modelPath.split(separator: "/").last.map { String($0) } ?? "basalt"
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: RequestGuardMiddleware(bindHost: config.host, bindPort: config.restPort, allowedOrigins: config.allowedOrigins))
        if !(config.apiKey ?? "").isEmpty || !config.virtualKeys.isEmpty {
            router.add(middleware: APIKeyAuthenticator(apiKey: config.apiKey ?? "", virtualKeys: config.virtualKeys))
        }
        router.add(middleware: JSONNestingLimitMiddleware(zeroCopyBody: config.experimentalZeroCopyBody))
        let readModel = ReadModelSource(orchestrator: orchestrator, defaultModelId: defaultId)
        addWebAdminRoutes(to: router, readModel: readModel, state: state, hardwareProbe: hardwareProbe, clock: clock, adminLibrary: adminLibrary)
        return router
    }
}
