package enum StudioAdmission {
    package static let staleInspection = "studio_stale_inspection"

    package static func validModel(_ value: String) -> Bool {
        guard (1...192).contains(value.utf8.count) else { return false }
        let parts = value.split(separator: "/", maxSplits: 1, omittingEmptySubsequences: false)
        return parts.allSatisfy { validRevision(String($0)) }
    }

    package static func validRevision(_ value: String) -> Bool {
        guard (1...255).contains(value.utf8.count), SecretRedactor.redact(value) == value else { return false }
        return value.split(separator: ":", omittingEmptySubsequences: false).allSatisfy {
            let part = String($0)
            return StudioCorpus.safeName(part) && !BenchmarkSecretGuard.looksLikeSecret(part)
        }
    }
}
