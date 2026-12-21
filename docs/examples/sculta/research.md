# Sculta integration study for Basalt #1618

## What we are evaluating

An agent needs to turn a design request into an editable scene and to inspect model parameters as a spatial distribution. These have different sources of truth. For a design, the prompt and the reference views define the intended geometry. For a relief, numerical agreement with the logical tensor determines correctness. A render alone cannot establish either.

Target [Sculta v0.4.7](https://github.com/wrong-nebula/sculta/releases/tag/v0.4.7), upstream revision [72f85d57](https://github.com/wrong-nebula/sculta/tree/72f85d57e766fcaab7cf7d23e638c77cd653566a). Pin the tool version in evidence. The arm64 macOS release archive used for validation has SHA-256 `5dad2c36edd2341759995ee164d1462e0f54d67aeedbf73d1cc2a4467e7ae554`. Install the CLI independently. No upstream code or executable is bundled with Basalt.

## Representations and the interface boundary

| Candidate | Strength | Limitation in a model-facing interface | Decision |
|---|---|---|---|
| Direct Pipe code from the model | Full language including sketches, transforms and cuts | A prediction can introduce new operations and unbounded work. Parsing the entire language would couple Basalt to upstream revisions. | Emit a deterministic subset from validated numbers |
| Mesh tokens or point clouds | Flexible surface topology | Requires learned decoders or reconstruction. Units, part identity and editability may disappear. | Keep an explicit specialist adapter boundary at the plan file |
| Fixed primitive plan | Small, reproducible, easy to inspect and constrain | Axis-aligned solids cannot represent arbitrary shapes or holes | Use for direct prompts, reference images and compatible external predictions |
| Rust FFI or a resident MCP worker | Live editing and inspection | Adds native runtime packaging, worker lifetime, request isolation and output ownership | Exchange files with a separately installed engine in v1 |

[Text2CAD](https://arxiv.org/abs/2409.17106) studies parametric construction sequences from text. [CAD-Coder](https://arxiv.org/abs/2505.14646) studies image-conditioned generation of editable CAD programs. Both motivate retaining a construction representation. Neither establishes that an arbitrary Basalt checkpoint can generate correct Sculta geometry. [CAD-Recode](https://arxiv.org/abs/2412.14042) starts from point clouds, an input with different information from one raster image. Detecting an object in a photo leaves depth, scale and occluded parts ambiguous. For a real comparison, fix a dimension, provide the camera convention and compare both the reference view and a held-out view. Publish failures as well as examples.

## Generation contract and failure modes

1. Use the same CLI argument group for standalone and Compose. Resolve Compose variables and enabled profiles first. Require an exact local alias and use its resolved source. A cloud-only declaration or missing checkpoint fails before inference. No changes to the state of a running Compose server.
2. Bound bytes and image dimensions before decoding. Pass a validated local image as a user message. A text-only engine must refuse it. Use one fixed nonrecursive schema, deterministic decoding, no thinking and a finite generation budget. A valid JSON response can be geometrically wrong. Keep the application checks independent of the grammar.
3. Parse ordered members to detect duplicate names, including escaped spellings. Accept exactly one array under parts. Require seven integer tokens per part and check ranges before producing source. No model content is interpolated as an identifier, path, comment, material or expression. User-provided plan files follow the same parser.
4. Scale unit solids first, then translate their centres. Use a cylinder with radius 0.5 and height 1, an ellipsoid from a sphere of radius 0.5 and a unit box. This makes all three dimension fields full extents. [Sculta language and formats](https://github.com/wrong-nebula/sculta/blob/v0.4.7/docs/reference/language-and-formats.md) defines the transform and unit conventions.
5. Keep the destination directory open across inference. Create a private sibling with exclusive creation, write and sync, then publish by hard-linking to a new name. An intervening creator wins safely. A filesystem that disallows hard links fails. Parent directories are user-selected and trusted, and the final input component must be a regular file. Only feed trusted generated sources to an independently installed evaluator.
6. Evaluate with [strict scene export](https://github.com/wrong-nebula/sculta/blob/v0.4.7/docs/reference/cli.md). Validate each solid for positive volume, finite vertices, consistent winding and watertightness. Check scene node count, orientation, dimensions and millimetre-to-metre conversion. A group of individually valid solids can still intersect, float or omit features. Inspect assembly contacts separately before fabrication.

## Measurement of weight structure

[Outlier channel splitting](https://arxiv.org/abs/1901.09504) illustrates why the distribution and magnitude of weights matter in quantization. This visualization does not identify a causal feature. An isolated outlier can dominate the scale. Two equal and opposite values cancel in the mean but still yield a high RMS. Separate material and height so that this case remains visible. Report exact window bounds, tile side and peak in the source. Never compare two normalized heights without consulting their scales.

The [X-ray](../../research-tools.md) view provides logical shape and the existing row dequantizer. Accept ordinary float matrices and verified affine layouts only. Reading a packed word as a float, flattening expert dimensions into one plane or ignoring a global scale would mislabel the axes or the magnitude. Cropping follows row dequantization. At the maximum accepted width, 256 rows × 65536 columns require up to 64 MiB if expanded to FP32, before slicing. Only the cropped 256 × 256 values feed the reducer. Peak runtime storage also includes model weights, MLX buffers and conversion temporaries.

One [MLX custom Metal kernel](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html) computes the signed mean, RMS and validity flag per tile. The input is row-contiguous FP32. Every dispatch covers the requested tiles, including partial edges. A guard checks the logical tile count independently of [threadgroup size](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes). Each thread owns three outputs. There are no shared reductions or barriers. A 16 × 16 grid returns 3072 bytes versus 262144 for the largest dense FP32 crop. These are logical payload sizes, not a measured bandwidth or latency improvement. Model weights stay on the owning engine. CPU execution uses a scalar fallback.

Unsigned IEEE magnitude bits reject nonfinite inputs and values beyond 1e15 even with fast math. With up to 256 samples per tile the maximum accumulated sum of squares is about 2.56e32, below the FP32 maximum. Extremely small squares may underflow. Cancellation can change the colour of a tile whose mean is extremely close to zero. The output is descriptive. Use a higher-precision reference for quantitative attribution. Test zero, signs, singletons, odd shapes, short buffers, non-contiguous strides, mixed precision, quantization and invalid values. Compare actual GPU results against hand calculations and independent stock MLX reductions on tiny Qwen3. Check that the source tensor bytes are unchanged.

## Acceptance and evidence

| Layer | Criterion | What it establishes |
|---|---|---|
| Input and routing | Invalid plans, duplicate keys, bad modes and unsafe output paths fail. A local alias resolves to its own model. | Admission and file ownership |
| Numeric | Tiny-model signed mean and RMS absolute errors below 1e-5. Partial tiles divide by actual count. | Correct reduction for the stated fixtures |
| Engine | Strict observation OK for each solid, part count unchanged, GLB passes [Khronos Validator](https://github.com/KhronosGroup/glTF-Validator) and has a mesh node per part | Scene and [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html) integrity |
| Semantic | Known box dimensions and centre match. Compare VLM output to the reference part list and bounds. Record missing and extra shapes. | Task fidelity for the measured case only |
| Reproducibility | Record exact checkpoint revision, prompt, reference, inference settings, emitted Pipe, validator versions and model telemetry | Repeatable evidence without exporting raw checkpoints |

For model selection use a fixed suite stratified by primitive count, symmetry, touching parts, scale and occlusion. Report parse rate, strict export rate and dimension pass rate against the full denominator. For unseen shapes add silhouette intersection-over-union at fixed cameras and surface distances at a common physical scale. Do not silently drop invalid generations or align away a scale error. This integration does not train a CAD model or provide general mesh reconstruction. See the [usage guide](README.md) for executable examples.
