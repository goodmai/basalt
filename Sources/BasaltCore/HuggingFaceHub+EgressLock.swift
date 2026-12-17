import Foundation

extension HuggingFaceHub {
    func requireAcquisitionAllowed(_ operation: String) throws(BasaltError) {
        try EgressServingLock.requireNetworkAcquisitionAllowed(
            operation: operation,
            environment: tokenEnvironment ?? ProcessInfo.processInfo.environment
        )
    }
}
