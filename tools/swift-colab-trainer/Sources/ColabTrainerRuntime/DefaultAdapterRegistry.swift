import ColabTrainerCore
import Foundation

public enum DefaultAdapterRegistry: Sendable {
    public static func buildDependencies(
        from config: TrainerConfig,
        faultInjection: NativeCPUFaultInjection = NativeCPUFaultInjection()
    ) throws(ColabTrainerError) -> TrainerDependencies {
        if config.dryRun {
            return TrainerDependencies(
                backend: NativeCPUBackendAdapter(faultInjection: faultInjection),
                checkpointStore: InMemoryCheckpointStore(),
                telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false),
                telemetrySink: NullTelemetrySink()
            )
        }
        let backend: any ComputeBackendAdapter = switch config.adapters.compute {
        case .cpuNative: NativeCPUBackendAdapter(faultInjection: faultInjection)
        case .cudaSubprocess: try makeCUDAWorker(config: config)
        }
        let store = try AtomicFileCheckpointStore(directory: config.paths.checkpointDirectory)
        let collector = SystemAndNvidiaCollector(probeNvidia: config.adapters.collector == .nvidiaSMI)
        let sink: any HostTelemetrySinkAdapter = switch config.adapters.sink {
        case .jsonlSpool:
            DurableJSONLSpoolSink(spoolPath: config.paths.spoolPath, maxSpoolBytes: config.transport.limits.maxSpoolBytes)
        case .httpPush:
            try HTTPPushTelemetrySink(transport: config.transport)
        case .composite:
            CompositeTelemetrySink(
                spool: DurableJSONLSpoolSink(spoolPath: config.paths.spoolPath, maxSpoolBytes: config.transport.limits.maxSpoolBytes),
                remote: try HTTPPushTelemetrySink(transport: config.transport),
                defaultTimeoutSeconds: config.transport.limits.timeoutSeconds
            )
        }
        return TrainerDependencies(backend: backend, checkpointStore: store, telemetryCollector: collector, telemetrySink: sink)
    }

    private static func makeCUDAWorker(config: TrainerConfig) throws(ColabTrainerError) -> SubprocessCUDAWorkerAdapter {
        guard let cmd = config.paths.workerCommand else {
            throw .invalidConfiguration("cuda-subprocess requires paths.workerCommand")
        }
        return SubprocessCUDAWorkerAdapter(workerCommand: cmd, workerArguments: config.paths.workerArguments)
    }
}
