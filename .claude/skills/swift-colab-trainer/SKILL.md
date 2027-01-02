---
name: swift-colab-trainer
description: Cross-compile, configure, deploy, and operate Basalt's standalone fault-tolerant Swift 6.4 Ubuntu x86_64 Colab training binary (`tools/swift-colab-trainer/`), hot-swap DI adapters across `train`, `finetune`, `telemetry`, and `bench` modes, and collect HMAC-authenticated telemetry on the host. Use whenever building a Swift binary for Linux/Colab, modifying Colab trainer adapters or configs, or bridging Colab telemetry back to the Mac host.
---

# Swift 6.4 Ubuntu `x86_64` Colab Trainer Skill

Use this skill for everything under `tools/swift-colab-trainer/`:
1. **3-tier Ubuntu `x86_64` compilation** (`static-sdk` -> `docker` -> `colab-remote`) with ELF header and SHA-256 manifest verification.
2. **Value Core + Actor Shell + DI Adapter architecture** allowing instant hot-swap between `train`, `finetune`, `telemetry`, and `bench`.
3. **Fault tolerance & host telemetry bridge** (`RetryPolicy`, `CircuitBreakerState`, `NumericalWatchdog`, `ChampionGuard`, `withTaskCancellationShield`, atomic checkpoints, durable WAL spool, loopback HMAC-SHA256 receiver, and `colab exec` pull fallback).

---

## 1. Package Layout (`tools/swift-colab-trainer/`)

Zero external SwiftPM dependencies (verified on macOS Swift 6.4; designed for Ubuntu Linux `x86_64` glibc/musl pending real Linux ELF build + self-check verification):

| Path | Role |
|---|---|
| `Package.swift` | Standalone `swift-tools-version: 6.4` manifest (`.swiftLanguageMode(.v6)`) |
| `Sources/ColabTrainerCore/TrainerConfig.swift` | Validated `TrainerMode`, `AdapterSelection`, `HostTransportConfig` (SSRF allowlist), `WatchdogThresholds`, `TrainerPaths`, `TrainerConfig`, typed `ColabTrainerError` |
| `Sources/ColabTrainerCore/FaultToleranceCore.swift` | `RetryPolicy`, `CircuitBreakerState`, `NumericalWatchdog`, `ChampionGuard` |
| `Sources/ColabTrainerCore/AdapterContracts.swift` | Narrow `Sendable` adapter protocols + `TrainerDependencies` DI container |
| `Sources/ColabTrainerRuntime/CrossPlatformSupport.swift` | `Darwin`/`Glibc`/`Musl` atomic temp+fsync+rename, anchored `openat`/`O_NOFOLLOW` bounded reads, pure-Swift SHA-256/HMAC-SHA256, `posix_spawn` process-group `BoundedSubprocess` with monotonic deadline & TERM->KILL reap |
| `Sources/ColabTrainerRuntime/ComputeAdapters.swift` | `NativeCPUBackendAdapter` (synthetic `sin` reference with one-shot/persistent fault injection, `isSyntheticReference = true`), `SubprocessCUDAWorkerAdapter` (stateful base64 IPC, `RetryPolicy` transient retry, OOM/NaN classification) |
| `Sources/ColabTrainerRuntime/CheckpointStoreAdapterImpl.swift` | `AtomicFileCheckpointStore` (unique immutable filenames, per-run champion reload, `O_NOFOLLOW` bounded reads, runID & checksum validation), `InMemoryCheckpointStore` (`dryRun` isolation) |
| `Sources/ColabTrainerRuntime/TelemetryAdapters.swift` | `SystemAndNvidiaCollector`, `NullTelemetrySink`, `DurableJSONLSpoolSink` (WAL tail reload + exact identity ACK), `HTTPPushTelemetrySink` (no-redirect bounded `URLSession`, remote HMAC enforcement), `CompositeTelemetrySink` (serialized FIFO drain) |
| `Sources/ColabTrainerRuntime/TrainerOrchestrator.swift` | `actor TrainerOrchestrator` with single-flight guard, monotonic `epoch`, `generationID`, `reconfigure`, and cancellation-shielded bounded flush |
| `Sources/ColabTrainerRuntime/TrainerOrchestratorLoop.swift` | Restart resume (`.train`/`.finetune`), rollback retry from known-good snapshot, monotonic pre-step deadline checks across all 4 modes |
| `Sources/ColabTrainerRuntime/DefaultAdapterRegistry.swift` | Maps JSON `AdapterSelection` to concrete `TrainerDependencies` |
| `Sources/BasaltColabTrainerCLI/main.swift` | `basalt-colab-trainer` CLI + async-signal-safe `SIGTERM`/`SIGINT` flag |
| `Tests/ColabTrainerTests/ColabTrainerCoreTests.swift` | Core invariants (`TrainerConfig`, `RetryPolicy`, `CircuitBreakerState`, `NumericalWatchdog`, `ChampionGuard`) |
| `Tests/ColabTrainerTests/ColabTrainerStorageAndTelemetryTests.swift` | SHA-256/HMAC crypto vectors, checkpoint integrity/symlinks, WAL spool replay, `dryRun` isolation |
| `Tests/ColabTrainerTests/ColabTrainerOrchestratorAndSubprocessTests.swift` | `BoundedSubprocess`, CUDA IPC worker, resume/rollback, DI `reconfigure` hot-swap |
| `Tests/ColabTrainerTests/ColabTrainerHardeningTests.swift` | Restart `generationID`, rollback-loop abort, FIFO/infinity/tamper hardening |
| `configs/*.json` | Ready-to-edit presets for `train`, `finetune`, `telemetry`, and `bench` |
| `scripts/build_linux_x86_64.sh` | 3-tier Linux `x86_64` cross-builder (`auto|static-sdk|docker|colab-remote`) |
| `scripts/deploy_and_run_colab.sh` | Supervised Colab launcher with `SIGTERM` forwarding and bounded restarts |
| `scripts/host_telemetry_receiver.py` | Strictly typed Python 3.15 loopback HMAC-SHA256 receiver + `--pull-session` spool pull |

---

## 2. Three-Tier Ubuntu `x86_64` Build Ladder

```bash
bash tools/swift-colab-trainer/scripts/build_linux_x86_64.sh --backend auto --config release
bash tools/swift-colab-trainer/scripts/build_linux_x86_64.sh --backend static-sdk --config release
bash tools/swift-colab-trainer/scripts/build_linux_x86_64.sh --backend docker --config release
bash tools/swift-colab-trainer/scripts/build_linux_x86_64.sh --backend colab-remote --colab-session photon-w13
```

Always check the printed `file` line (`ELF 64-bit`, `x86-64`) and `dist/linux-x86_64/manifest.sha256` before uploading to Colab. Note: `static-sdk` produces a self-contained static musl binary and requires OSS Swift 6.4.2 (e.g. `swift:6.4.2-noble` on Linux, not Apple Xcode's Swift); `docker` and `colab-remote` ELFs link dynamically against the matching Swift runtime libraries (and execute `self-check` inside their build environment).

### Prebuilt Release Binaries

Published automatically by `.github/workflows/release.yml` on every `v*` tag:

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-colab-trainer-linux-x86_64.tar.gz | tar -xz
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-colab-trainer-macos-arm64.tar.gz | tar -xz
```

---

## 3. Hot-Swapping Adapters via DI & Config

Swap any combination of compute, checkpointing, resource collection, and telemetry sink without touching orchestrator code:

- `adapters.compute`: `cpu-native` (synthetic `sin`-target reference backend, sets `syntheticMetrics: true` — does NOT load a PHOTON model) | `cuda-subprocess` (real external worker via stateful JSON IPC; requires `paths.workerCommand` unless `dryRun: true`)
- `adapters.checkpoint`: `atomic-fs` (automatically isolated to `in-memory` when `dryRun: true`)
- `adapters.collector`: `nvidia-smi` | `sys-fallback`
- `adapters.sink`: `jsonl-spool` | `http-push` | `composite` (WAL-first + serialized FIFO HTTP drain; isolated to `null-dry-run` when `dryRun: true`)

Programmatic DI hot-swap in Swift 6.4:

```swift
let nextDeps = try DefaultAdapterRegistry.buildDependencies(from: nextConfig)
try await orchestrator.reconfigure(dependencies: nextDeps, config: nextConfig)
let summary = try await orchestrator.run(deadlineSeconds: 3600)
```

---

## 4. Host Telemetry Bridge (Push + Pull Fallback)

Start the loopback receiver on the Mac host (strictly bound to `127.0.0.1` by default):

```bash
BASALT_TELEMETRY_SECRET="<shared-secret>" \
  python3 tools/swift-colab-trainer/scripts/host_telemetry_receiver.py \
  --host 127.0.0.1 --port 8787 --output .basalt/colab-telemetry.jsonl
```

If Colab cannot reach a tunneled endpoint, pull the durable WAL spool via bounded `colab exec`:

```bash
python3 tools/swift-colab-trainer/scripts/host_telemetry_receiver.py \
  --pull-session photon-w13 \
  --remote-spool /content/swift_trainer/telemetry_spool.jsonl \
  --output .basalt/colab-telemetry.jsonl
```

---

## 5. Verification Gates

```bash
cd tools/swift-colab-trainer
swift build -Xswiftc -warnings-as-errors
swift test --parallel
.build/debug/basalt-colab-trainer self-check
.build/debug/basalt-colab-trainer bench --config configs/bench_profile.json --dry-run
python3 -m unittest scripts/test_host_telemetry_receiver.py -v
bash -n scripts/build_linux_x86_64.sh
bash -n scripts/deploy_and_run_colab.sh
scripts/build_linux_x86_64.sh --dry-run
cd ../..
```

Security & hygiene rules (`DJ-14`, `DJ-15`, `DJ-16`, `DJ-21`):
- Keep `allowedHosts` deny-by-default (`["127.0.0.1", "localhost", "::1"]` unless an HTTPS tunnel host is explicitly added).
- Keep `HF_TOKEN` and secrets out of subprocess environments and telemetry payloads.
- Zero comments in `.swift` files (only line 1 `// swift-tools-version: 6.4` in `Package.swift`); zero banned concurrency primitives.
