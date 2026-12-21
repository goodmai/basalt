# Editable 3D scenes and weight reliefs

Basalt writes editable [Sculta Pipe](https://github.com/wrong-nebula/sculta/blob/v0.4.7/docs/reference/language-and-formats.md). The user controls evaluation. Install the native [Sculta CLI v0.4.7](https://github.com/wrong-nebula/sculta/releases/tag/v0.4.7) separately for mesh export and previews. These examples use a fresh output directory and assume both CLIs are on PATH. Run from the repository root.

## Start with a specialist model's plan

```bash
set -eu
out=$(mktemp -d)
basalt sculta --plan docs/examples/sculta/orrery.json --out "$out/orrery.sculta"
sculta eval --strict --scene --json --out "$out/orrery.glb" --render "$out/orrery.png" "$out/orrery.sculta" > "$out/orrery.json"
printf '%s\n' "$out"
```

The example is a hand-authored 18-part orrery. Replace the JSON file with a prediction from any specialist model that produces this contract. The plan path is fully offline and needs no MLX model. Keep the Pipe file to edit dimensions. Use `--scene` for every assembly export. Otherwise Sculta selects the final part. Use a fresh destination for each Sculta invocation. Basalt's no-overwrite guarantee covers its own source file.

A plan has exactly one field, `parts`. Each row is `[kind, width, depth, height, x, y, z]`. Coordinates are centres in millimetres. Z points up. Dimensions are full extents, so a cylinder with a diameter of 20 and a height of 6 resting on the ground is `[1,20,20,6,0,0,3]`. Choose 0 for a box, 1 for a vertical cylinder and 2 for an ellipsoid. Unequal X and Y sizes produce an ellipse. Supply 1–32 rows of integer literals, sizes 1–1000 and coordinates from −10000 to 10000. The file must fit in 16 KiB. Duplicate fields, trailing text, expressions and extra values fail validation.

## Generate from text or an image

Use a local directory or a cached checkpoint. Replace the aliases' sources in [models.yaml](models.yaml) for other checkpoints. Compose resolves the selected profile, variables and local alias once. This command runs outside the resident server and loads only the selected model. Cloud aliases are refused. The command accepts no model-provided filenames, scripts or tools.

```bash
basalt sculta --model goodmai/Qwen3-0.6B-4bit \
  --prompt 'Build one box 60 by 30 by 4 mm centred at (0,0,2).' --out "$out/base.sculta"
basalt compose sculta -f docs/examples/sculta/models.yaml --model vision \
  --image "$out/orrery.png" --prompt 'Approximate the orrery. The base is 100 mm wide.' \
  --out "$out/from-image.sculta"
sculta eval --strict --scene --out "$out/from-image.glb" --render "$out/from-image.png" "$out/from-image.sculta"
```

The same `--prompt`, `--image` and weight options work with either command. Use a vision-capable checkpoint for a single local JPEG or PNG (20 MiB and 50 MP maximum). The prompt limit is 4096 UTF-8 bytes. The fixed schema constrains generation to at most 1024 tokens with thinking disabled. Only complete responses pass. A model can still produce wrong dimensions or omit parts. Check them against the reference before using the exported scene.

## Inspect a weight matrix

Use Model X-ray's `model_tensors` for exact names. Start with one window and change row or column offsets to compare other regions.

```bash
basalt compose sculta -f docs/examples/sculta/models.yaml --model cad \
  --tensor model.layers.0.mlp.down_proj.weight --row 1 --column 3 --grid 8 --out "$out/weights.sculta"
sculta eval --strict --scene --out "$out/weights.glb" --render "$out/weights.png" "$out/weights.sculta"
```

Each column in the relief represents one tile of at most 16×16 logical weights. X follows matrix columns, Y follows rows. The last tile may be smaller. The grid defaults to eight tiles per axis and stops at 16. The selected window's peak RMS is recorded in the source header. Height in mm equals 0.20 plus 12 times RMS divided by that peak, rounded to hundredths. All-zero windows retain a 0.20 mm floor. Teal indicates positive signed mean, orange negative and grey exact zero. A mean near zero is sensitive to rounding. Compare the numeric peak across files before comparing shapes.

Select rank-two FP32, FP16, BF16 or standard groupwise affine 4/8-bit tensors (groups of 32, 64 or 128, at most 65536 logical columns). The engine dequantizes selected rows before cropping. Raw packed integers, unsupported weight formats and higher ranks fail explicitly. Activations and feature importance require separate measurements. Keep exported reliefs local when checkpoint statistics are private.

[Design study, references and validation criteria](research.md)

## Revise an artifact in Basalt for macOS

1. Open a conversation and select **Sculta → Create in Chat**. The app prepares a draft. Complete it with a design request, for example \`/sculta Build a pedestal with a 48 × 30 × 4 mm base and a central cylinder 16 mm wide and 12 mm tall.\` Attach one PNG or JPEG only if the chosen chat model takes images. Check the active endpoint before sending private images.
2. After generation finishes, choose **Open in Sculta** under the reply. A preview appears only for complete, valid plans from Sculta turns. A superseded or interrupted reply produces no new artifact.
3. Drag either view to orbit continuously, pinch to zoom, or use the arrow and magnifier controls. With the viewport focused, hold Option + an arrow key for continuous rotation. Release either key to stop. Option + 0 resets the camera. Both views render in the same Metal pass. Choose **Edit in Chat** to prepare a draft holding the selected plan. Append the change you want on the next line and send it yourself. A correction sends the system prompt, the chosen plan with each dimension and coordinate labelled, and your edit. Earlier versions stay in the local conversation so that the model sees just one source assembly. Keep the existing parts in the plan if you want to preserve them. Reattach the original reference image if needed.
4. Choose **Before / After** when there are two versions on the active branch. Pick any earlier version as the reference. Both views use a common bounding box and the same camera. The details popover reports generation time, available model identity, tokens, preset, part count and preview triangle count. A missing measurement appears as a dash.
5. Save the selected version as editable Sculta source using the export button. Use the external evaluator for final topology and export. The preview uses 24-sided cylinders, 24 × 12 ellipsoids and solid boxes. Its triangle count and display colours belong to the viewer. The exported scene can have different tessellation and materials.

## Reproduce the local model checks

Set `BASALT_E2E=1` and `BASALT_SCULTA_MODEL` to an existing full snapshot path, then run `swift test --parallel --filter ScultaCheckpointTests` on a free Apple Silicon runner. The test takes the GPU lock and records the model revision and telemetry in the local run log. For the Qwen3 box task, set `BASALT_SCULTA_TENSOR=model.layers.0.mlp.down_proj.weight` to also sample the matrix. With `BASALT_SCULTA_CHAT=1`, the test additionally sends two requests through the app chat serializer, authenticated REST router and SSE decoder. The second request uses the first artifact as a draft and changes the width from 60 mm to 80 mm.

For a separate image run, unset the chat and tensor options and set `BASALT_SCULTA_IMAGE` to the input path. Override the reference description with `BASALT_SCULTA_REFERENCE_PROMPT` when needed. This image test checks plan admission. Check the actual geometry separately. A three-part prediction can contain three identical overlapping boxes and still pass mesh validation. Inspect per-part dimensions, types, centre coordinates and contact points against a known reference.
