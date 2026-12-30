# Mistral 5 Nano routed weights

Use `basalt models nano-route` to check a local NemoChonk Nano 95B-A7B checkpoint on disk before connecting a router. The command reads the selected expert tensors, reports logical payload bytes and exits. It does not generate tokens or run the multimodal tower.

For the example and the primary verification run below, set `NANO` to a complete local PV-MACaQ 3-bit checkpoint with `config.json`.

```sh
basalt models inspect "$NANO" --json
basalt models nano-route "$NANO" --cache-mib 27 \
  --route 12:0,1,2,3,4,5,6,7,8,9 \
  --route 12:2,3,4,5,6,7,8,9,10,11 \
  --route 12:31,32,511 --route mtp:511
```

For a complete original MXFP4 directory with only `params.json`, `models inspect` and the Nano weight test check the decoder and MTP expert set. The report identifies the 4-bit routed experts and their 32-value groups. This checks the on-disk expert layout. It does not enable generation, Compose startup or automatic downloads. A malformed standard configuration still fails the check. A partial sample belongs in the optional MXFP4 comparison below.

Run the same command with `--cache-mib 0` for the uncached path. One invocation shares a single byte limit across decoder layers and the MTP group. Each route accepts one to ten IDs in 0 through 511. The selection preserves order and repeats. Cache identity includes the layer. Keep the snapshot stable during use. An invalid route, a stamp mismatch on a requested shard or a missing tensor fails the selection without admitting a partial result.

For the 3-bit PV-MACaQ checkpoint, the first route reads 27,622,400 bytes. The next route needs 5,524,480 new bytes if the ten prior pairs fit. An MXFP4 pair uses 3,342,336 bytes, so use at least 32 MiB to hold ten pairs. The byte limit covers retained tensor payload. Caller-owned results, metadata, freshly staged misses and filesystem caching add to process or system memory. A single route can stage at most ten distinct misses.

## Checking duplicate IDs and cache reuse

Set `NANO` to the original MXFP4 checkpoint or the stacked `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` directory and run both selections in one process. Use the original layer numbers for both formats. For example, layer 12 maps to MLX block 7. The stacked reader checks all 28 routed blocks and MTP, then reads only the selected slots. It returns the same byte layout, names and shapes as the original MXFP4 reader.

```sh
basalt models nano-route "$NANO" --cache-mib 13 \
  --route 12:0,31,32,511,31 --route 12:511,32,31,0,511
```

Each result contains five IDs in request order. The first selection reads four distinct pairs (13,369,344 bytes); the second reads zero bytes. With `--cache-mib 0`, both selections read 13,369,344 bytes. These counters measure requested tensor payload, independent of the filesystem cache.

## Swift API

Use one `NemoChonkExpertStream` value per decoding session in BasaltInference. Select `.decoder(12)` or `.mtp`. Each result contains the expert ID and the original packed slices for w1 followed by w2. MXFP4 uses weight and weight_scale. PV-MACaQ uses weight, scales, biases and pre_scale. A caller must apply the encoding-specific transform before treating them as projections. `clear()` evicts payloads. `close()` also discards the directory index and stops future reads.

## Verification

The gated Swift test reads 32 routes on actual local weights. It checks every tensor against a fresh slice from LazyWeightStore and compares cached and uncached reads. The readers share the topology scanner. A second sequence requests IDs 31, 32 and 511 on two decoder layers and MTP. Shard crossings depend on how the checkpoint was split. Optionally point `BASALT_E2E_NANO_MXFP4_SAMPLE` at a directory containing complete original MXFP4 w1 and w2 tensors for experts 0 through 11 of layer 12. Header-only files are unsuitable for payload checks. Record the original sample revision separately. The log records the primary checkpoint identity and may show an unverified revision.

When both the full PV3 directory and the original MXFP4 sample are available, the test also evaluates 24 individual projections. It compares each inference-mode MACaQQuantizedLinear on deterministic BF16 inputs of one and eight rows against FP32 multiplication by its own reconstructed weights. The relative RMS error must stay below 0.02 and includes input-path rounding and kernel dispatch. Separately, it compares the reconstructed PV3 weights with the MLX MXFP4 reference for the same layer and expert. The sample threshold is above 14 dB SQNR per projection. Neither measurement establishes generation quality, router correctness, token parity or a whole-model error bound.

```sh
BASALT_E2E=1 BASALT_E2E_NANO_STREAM_MODEL_PATH="$NANO" \
  swift test -c release --filter NemoChonkModelTests
```

To compare stacked reads with the original checkpoint, set `NANO` to the complete original directory and `STACKED` to the MLX directory. This checks slots 0, 31, 32 and 511 in every routed group and MTP, including a duplicate selection and cache hits.

```sh
BASALT_E2E=1 BASALT_E2E_NANO_STREAM_MODEL_PATH="$NANO" BASALT_E2E_NANO_STACKED_PATH="$STACKED" \
  swift test --filter NemoChonkModelTests.stackedRoutes
```

Use the shared machine reservation and GPU lock protocol before running real-model checks. Timings cover warm slice selection on the host. A reduction in logical bytes does not establish a cold SSD speedup or a change in end-to-end inference throughput.
