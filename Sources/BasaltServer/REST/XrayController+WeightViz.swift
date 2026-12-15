import BasaltCore
import Hummingbird

extension XrayController {
    func addWeightVizRoutes(to group: RouterGroup<BasicRequestContext>) {
        group.post("/xray/loss-landscape", use: lossLandscape)
        group.post("/xray/tda-mapper", use: tdaMapper)
        group.post("/xray/rmt-spectrum", use: rmtSpectrum)
        group.post("/xray/trajectory-3d", use: trajectory3D)
    }

    @Sendable
    func lossLandscape(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("xray_loss_landscape", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "xray_loss_landscape")
        }
        return try await postJSON(request, path: "/v1/xray/loss-landscape") { (dto: LossLandscapeRequest) in
            try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runLossLandscape(dto)
            }
        }
    }

    @Sendable
    func tdaMapper(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("xray_tda_mapper", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "xray_tda_mapper")
        }
        return try await postJSON(request, path: "/v1/xray/tda-mapper") { (dto: TDAMapperRequest) in
            try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runTDAMapper(dto)
            }
        }
    }

    @Sendable
    func rmtSpectrum(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("xray_rmt_spectrum", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "xray_rmt_spectrum")
        }
        return try await postJSON(request, path: "/v1/xray/rmt-spectrum") { (dto: RMTSpectrumRequest) in
            try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runRMTSpectrum(dto)
            }
        }
    }

    @Sendable
    func trajectory3D(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("xray_trajectory_3d", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "xray_trajectory_3d")
        }
        return try await postJSON(request, path: "/v1/xray/trajectory-3d") { (dto: Trajectory3DRequest) in
            try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runTrajectory3D(dto)
            }
        }
    }
}
