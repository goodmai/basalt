extension ComposeSchema {
    package static func requiresCutsceneField(_ name: String, section: String) -> Bool {
        section != "cutscene_segments" || name != "lora"
    }

    static let cutsceneSections: [String: [Field]] = [
        "cutscene_graph": [
            Field("output_dir", .string),
            Field("stage1_master", .section("cutscene_master")),
            Field("stage2_overlay_inpaint", .section("cutscene_overlay")),
            Field("stage3_keyframes", .section("cutscene_keyframes")),
            Field("stage4_segments", .section("cutscene_segments")),
            Field("stage5_mastering", .section("cutscene_mastering")),
        ],
        "cutscene_master": [
            Field("model", .string), Field("vae", .string), Field("size", .string), Field("steps", .integer),
        ],
        "cutscene_overlay": [
            Field("enabled", .boolean), Field("blend", .choice(["multiply"])),
            Field("warp", .choice(["parabolic_surface", "bilinear_mesh"])),
            Field("inpaint_model", .string), Field("denoise", .number),
        ],
        "cutscene_keyframes": [
            Field("model", .string), Field("reference_mode", .choice(["reference_latent"])),
            Field("states", .names), Field("lock_camera_and_mask", .boolean),
        ],
        "cutscene_segments": [
            Field("model", .string), Field("lora", .string), Field("size", .string),
            Field("frames", .integer), Field("steps", .integer), Field("vae_tiling", .boolean),
            Field("sta_sparse", .boolean), Field("modes", .section("cutscene_modes")),
            Field("interpolate", .section("cutscene_interpolate")),
            Field("quality_gate", .section("cutscene_quality_gate")),
        ],
        "cutscene_modes": [
            Field("loop", .choice(["flf2v_self"])), Field("transition", .choice(["flf2v_ab"])),
            Field("chaotic_states", .names), Field("chaotic_mode", .choice(["i2v_xfade"])),
        ],
        "cutscene_interpolate": [
            Field("model", .string), Field("factor", .integer),
            Field("ensemble", .boolean), Field("target_fps", .integer),
        ],
        "cutscene_quality_gate": [
            Field("metric", .choice(["roi_motion_mae"])), Field("min_mae", .number),
            Field("max_mae", .number), Field("max_retries", .integer), Field("seed_stride", .integer),
        ],
        "cutscene_mastering": [
            Field("upscaler", .string), Field("tile_grid", .string),
            Field("downscale", .choice(["area_1080p", "area_2160p"])),
            Field("temporal_denoise", .choice(["hqdn3d_metal"])),
            Field("film_grain", .choice(["35mm_subtle"])),
            Field("codec", .choice(CutsceneMasteringSpec.supportedCodecs.sorted())),
            Field("b_frames", .integer), Field("gop_size", .integer),
            Field("lossless_concat", .boolean), Field("manifest", .string),
        ],
    ]
}
