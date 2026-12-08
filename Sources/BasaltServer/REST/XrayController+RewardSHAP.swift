import BasaltCore
import BasaltHarness
import Darwin
import Foundation
import HTTPTypes
import Hummingbird

package enum RewardSHAPPathPolicy {
    package static func configuredRoots(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [URL] {
        (environment["BASALT_REWARD_HEAD_ROOTS"] ?? "")
            .split(separator: ":")
            .map { URL(fileURLWithPath: String($0), isDirectory: true) }
    }

    package static func defaultAllowedRoots(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        currentDirectory: String = FileManager.default.currentDirectoryPath
    ) -> [URL] {
        HarnessLoader.allowedRoots(environment: environment, currentDirectory: currentDirectory)
            + configuredRoots(environment: environment)
    }

    package static func validateHeadPath(
        _ rawPath: String,
        allowedRoots: [URL]
    ) throws(BasaltError) -> String {
        guard !allowedRoots.isEmpty else {
            throw .invalidRequestStructure(details: "reward_shap: headPath denied because no allowed roots are configured")
        }
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw .invalidRequestStructure(details: "reward_shap: headPath must be a non-empty valid path")
        }
        let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "reward_shap: cannot open headPath '\(expanded)': \(reason)")
        }
        var st = stat()
        let statOK = Darwin.fstat(fd, &st) == 0
        _ = Darwin.close(fd)
        guard statOK else {
            throw .invalidRequestStructure(details: "reward_shap: cannot stat headPath '\(expanded)'")
        }
        let mode = st.st_mode & S_IFMT
        guard mode == S_IFREG || mode == S_IFDIR else {
            throw .invalidRequestStructure(details: "reward_shap: headPath must be a regular file or directory")
        }
        let resolved = URL(fileURLWithPath: expanded).resolvingSymlinksInPath().standardizedFileURL.path
        let insideAllowed = allowedRoots.contains { root in
            let rootPath = root.resolvingSymlinksInPath().standardizedFileURL.path
            let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
            return resolved == rootPath || resolved.hasPrefix(prefix)
        }
        guard insideAllowed else {
            throw .invalidRequestStructure(details: "reward_shap: headPath must reside inside an allowed root")
        }
        return resolved
    }
}

extension XrayController {
    static let rewardSHAPBodyLimit = 256 * 1024

    @Sendable
    func rewardSHAP(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("reward_shap", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "reward_shap")
        }
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.rewardSHAPBodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.rewardSHAPBodyLimit) byte limit.",
                path: "/v1/xray/reward-shap"
            )
        }
        var dto: RewardSHAPRequest
        do {
            dto = try JSONDecoder().decode(RewardSHAPRequest.self, from: Data(buffer.readableBytesView))
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Invalid /v1/xray/reward-shap body: \(error.localizedDescription)",
                error: error,
                shape: .openAI
            )
        }
        do {
            try dto.validate()
            if let headPath = dto.headPath {
                let roots = rewardHeadRoots ?? RewardSHAPPathPolicy.defaultAllowedRoots()
                dto.headPath = try RewardSHAPPathPolicy.validateHeadPath(headPath, allowedRoots: roots)
            }
            let finalRequest = dto
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runRewardSHAP(finalRequest)
            }
            return Self.jsonResponse(try JSONEncoder().encode(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/v1/xray/reward-shap")
        }
    }
}
