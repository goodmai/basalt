import BasaltCore
import Foundation

public struct ObservatoryClient: Sendable {
    public var lossLandscape: @Sendable (LossLandscapeRequest) async throws -> LossLandscapeResponse
    public var tdaMapper: @Sendable (TDAMapperRequest) async throws -> TDAMapperResponse
    public var rmtSpectrum: @Sendable (RMTSpectrumRequest) async throws -> RMTSpectrumResponse
    public var trajectory3D: @Sendable (Trajectory3DRequest) async throws -> Trajectory3DResponse
    public var outlierCompare: @Sendable (OutlierProfileRequest) async throws -> OutlierProfileReport
    public var frontierTelemetry: @Sendable () async throws -> FrontierTelemetryResponse

    public init(
        lossLandscape: @escaping @Sendable (LossLandscapeRequest) async throws -> LossLandscapeResponse,
        tdaMapper: @escaping @Sendable (TDAMapperRequest) async throws -> TDAMapperResponse,
        rmtSpectrum: @escaping @Sendable (RMTSpectrumRequest) async throws -> RMTSpectrumResponse,
        trajectory3D: @escaping @Sendable (Trajectory3DRequest) async throws -> Trajectory3DResponse,
        outlierCompare: @escaping @Sendable (OutlierProfileRequest) async throws -> OutlierProfileReport,
        frontierTelemetry: @escaping @Sendable () async throws -> FrontierTelemetryResponse
    ) {
        self.lossLandscape = lossLandscape
        self.tdaMapper = tdaMapper
        self.rmtSpectrum = rmtSpectrum
        self.trajectory3D = trajectory3D
        self.outlierCompare = outlierCompare
        self.frontierTelemetry = frontierTelemetry
    }

    public static func live(_ endpoint: EngineEndpoint, session: URLSession = .engine) -> ObservatoryClient {
        ObservatoryClient(
            lossLandscape: { try await post(endpoint, "v1/xray/loss-landscape", body: $0, session: session) },
            tdaMapper: { try await post(endpoint, "v1/xray/tda-mapper", body: $0, session: session) },
            rmtSpectrum: { try await post(endpoint, "v1/xray/rmt-spectrum", body: $0, session: session) },
            trajectory3D: { try await post(endpoint, "v1/xray/trajectory-3d", body: $0, session: session) },
            outlierCompare: { try await post(endpoint, "v1/xray/outliers", body: $0, session: session) },
            frontierTelemetry: { try await get(endpoint, "v1/telemetry/frontier", session: session) }
        )
    }

    private static func post<Req: Encodable, Res: Decodable>(
        _ endpoint: EngineEndpoint, _ path: String, body: Req, session: URLSession
    ) async throws -> Res {
        var req = endpoint.request(path, method: "POST", body: try JSONEncoder().encode(body))
        req.timeoutInterval = 120
        let (data, response) = try await session.data(for: req)
        try checkHTTP(response, data)
        return try JSONDecoder().decode(Res.self, from: data)
    }

    private static func get<Res: Decodable>(_ endpoint: EngineEndpoint, _ path: String, session: URLSession) async throws -> Res {
        var req = endpoint.request(path, method: "GET")
        req.timeoutInterval = 30
        let (data, response) = try await session.data(for: req)
        try checkHTTP(response, data)
        return try JSONDecoder().decode(Res.self, from: data)
    }

    private static func checkHTTP(_ response: URLResponse, _ data: Data) throws {
        guard let http = response as? HTTPURLResponse, (200 ..< 300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let msg = String(data: data, encoding: .utf8) ?? "HTTP \(code)"
            throw EngineError.malformed(msg)
        }
    }
}

public enum ObservatoryTab: String, Sendable, CaseIterable, Identifiable {
    case lossLandscape
    case tdaMapper
    case rmtSpectrum
    case trajectory3D
    case outlierCompare
    case moeSpatial

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .lossLandscape: "Loss Landscape"
        case .tdaMapper: "TDA Mapper"
        case .rmtSpectrum: "RMT Spectrum"
        case .trajectory3D: "Trajectory 3D"
        case .outlierCompare: "Outlier Compare"
        case .moeSpatial: "MoE & Spatial"
        }
    }
}

public struct ObservatoryState: Sendable, Equatable {
    public var selectedTab: ObservatoryTab = .lossLandscape
    public var trajectoryMethod: TrajectoryEmbeddingMethod = .mphate
    public var rotationYaw: Double = 0.65
    public var rotationPitch: Double = 0.45
    public var selectedEpochIndex: Int = 0
    public var migrationAlpha: Double = 0.5
    public var landscape: LossLandscapeResponse?
    public var mapper: TDAMapperResponse?
    public var rmt: RMTSpectrumResponse?
    public var trajectory: Trajectory3DResponse?
    public var outliers: OutlierProfileReport?
    public var frontier: FrontierTelemetryResponse?
    public var isLoading = false
    public var problem: String?

    public var hasLoadedActiveTab: Bool {
        switch selectedTab {
        case .lossLandscape: landscape != nil
        case .tdaMapper: mapper != nil
        case .rmtSpectrum: rmt != nil
        case .trajectory3D: trajectory != nil
        case .outlierCompare: outliers != nil
        case .moeSpatial: frontier != nil
        }
    }

    public init() {}
}

public enum ObservatoryAction: Sendable, Equatable {
    case selectTab(ObservatoryTab)
    case setRotation(yaw: Double, pitch: Double)
    case setTrajectoryMethod(TrajectoryEmbeddingMethod)
    case setEpochIndex(Int)
    case setMigrationAlpha(Double)
    case refreshActive
    case loadedLandscape(LossLandscapeResponse)
    case loadedMapper(TDAMapperResponse)
    case loadedRMT(RMTSpectrumResponse)
    case loadedTrajectory(Trajectory3DResponse)
    case loadedOutliers(OutlierProfileReport)
    case loadedFrontier(FrontierTelemetryResponse)
    case failed(String)
}

public enum ObservatoryEffect: Sendable, Equatable {
    case fetchLandscape
    case fetchMapper
    case fetchRMT
    case fetchTrajectory(TrajectoryEmbeddingMethod)
    case fetchOutliers(alpha: Double)
    case fetchFrontier
}

public enum ObservatoryReducer {
    public static func reduce(_ state: inout ObservatoryState, _ action: ObservatoryAction) -> [ObservatoryEffect] {
        switch action {
        case .selectTab(let tab):
            state.selectedTab = tab
            state.isLoading = true
            state.problem = nil
            return [effect(for: tab, state: state)]
        case .setRotation(let yaw, let pitch):
            state.rotationYaw = yaw
            state.rotationPitch = max(-1.4, min(1.4, pitch))
            return []
        case .setTrajectoryMethod(let method):
            state.trajectoryMethod = method
            state.isLoading = true
            return [.fetchTrajectory(method)]
        case .setEpochIndex(let idx):
            state.selectedEpochIndex = max(0, idx)
            return []
        case .setMigrationAlpha(let alpha):
            state.migrationAlpha = max(0.0, min(1.0, alpha))
            state.isLoading = true
            return [.fetchOutliers(alpha: state.migrationAlpha)]
        case .refreshActive:
            state.isLoading = true
            state.problem = nil
            return [effect(for: state.selectedTab, state: state)]
        case .loadedLandscape(let res):
            (state.landscape, state.isLoading, state.problem) = (res, false, nil)
            return []
        case .loadedMapper(let res):
            (state.mapper, state.isLoading, state.problem) = (res, false, nil)
            return []
        case .loadedRMT(let res):
            (state.rmt, state.isLoading, state.problem) = (res, false, nil)
            return []
        case .loadedTrajectory(let res):
            (state.trajectory, state.isLoading, state.problem) = (res, false, nil)
            state.selectedEpochIndex = max(0, res.points.count - 1)
            return []
        case .loadedOutliers(let res):
            (state.outliers, state.isLoading, state.problem) = (res, false, nil)
            return []
        case .loadedFrontier(let res):
            (state.frontier, state.isLoading, state.problem) = (res, false, nil)
            return []
        case .failed(let msg):
            (state.isLoading, state.problem) = (false, msg)
            return []
        }
    }

    private static func effect(for tab: ObservatoryTab, state: ObservatoryState) -> ObservatoryEffect {
        switch tab {
        case .lossLandscape: .fetchLandscape
        case .tdaMapper: .fetchMapper
        case .rmtSpectrum: .fetchRMT
        case .trajectory3D: .fetchTrajectory(state.trajectoryMethod)
        case .outlierCompare: .fetchOutliers(alpha: state.migrationAlpha)
        case .moeSpatial: .fetchFrontier
        }
    }

    public static func handler(
        client: @escaping @Sendable () async -> ObservatoryClient?
    ) -> @Sendable (ObservatoryEffect) -> EffectRun<ObservatoryAction> {
        { effect in
            .run(id: "observatory-active") { send in
                guard let api = await client() else {
                    if !Task.isCancelled {
                        await send(.failed("Engine is not running"))
                    }
                    return
                }
                do {
                    switch effect {
                    case .fetchLandscape:
                        await send(.loadedLandscape(try await api.lossLandscape(LossLandscapeRequest())))
                    case .fetchMapper:
                        await send(.loadedMapper(try await api.tdaMapper(TDAMapperRequest())))
                    case .fetchRMT:
                        await send(.loadedRMT(try await api.rmtSpectrum(RMTSpectrumRequest())))
                    case .fetchTrajectory(let method):
                        await send(.loadedTrajectory(try await api.trajectory3D(Trajectory3DRequest(method: method))))
                    case .fetchOutliers(let alpha):
                        var req = OutlierProfileRequest(prompts: ["Explain weight space geometry."])
                        req.includeMigrationCompare = true
                        req.migrationAlpha = alpha
                        await send(.loadedOutliers(try await api.outlierCompare(req)))
                    case .fetchFrontier:
                        await send(.loadedFrontier(try await api.frontierTelemetry()))
                    }
                } catch {
                    guard !Task.isCancelled,
                          !(error is CancellationError),
                          (error as? URLError)?.code != .cancelled else {
                        return
                    }
                    await send(.failed(error.localizedDescription))
                }
            }
        }
    }
}
