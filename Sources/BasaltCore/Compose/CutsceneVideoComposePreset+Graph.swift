extension CutsceneVideoComposePreset {
    public var graphYAML: String {
        let keep = memoryMode == .resident ? "resident" : "on-demand"
        return """
            \(Self.renderModels(version: "2.3", budget: budget, models: models))
              interpolator:
                source: basalt-native/rife-4.9-fp16-mlx
                keep: \(keep)
            cutscene_graph:
              output_dir: scenes/scene_ai
              stage1_master:
                model: master_t2i
                vae: vae
                size: \(schedule.imageSize)
                steps: \(schedule.imageSteps)
              stage2_overlay_inpaint:
                enabled: true
                blend: multiply
                warp: parabolic_surface
                inpaint_model: master_t2i
                denoise: 0.28
              stage3_keyframes:
                model: reference_edit
                reference_mode: reference_latent
                states: [sunny, golden, night, storm]
                lock_camera_and_mask: true
              stage4_segments:
            \(segmentSettings)
              stage5_mastering:
                upscaler: upscaler
                tile_grid: \(mastering.tileGrid)
                downscale: \(mastering.targetResolution > 1_920 ? "area_2160p" : "area_1080p")
                temporal_denoise: hqdn3d_metal
                film_grain: 35mm_subtle
                codec: \(mastering.videoToolbox.codec == .hevc ? "hevc_videotoolbox" : "h264_videotoolbox_high")
                b_frames: \(mastering.videoToolbox.bFrames)
                gop_size: \(mastering.videoToolbox.gopSize)
                lossless_concat: true
                manifest: scene.json
            """
    }

    private var segmentSettings: String {
        let adapter = id == "cutscene-48gb-studio" ? "\n    lora: lightx2v_8step" : ""
        return """
                model: video_flf2v\(adapter)
                size: 1280x720
                frames: \(frames)
                steps: 8
                vae_tiling: \(vaeTiling)
                sta_sparse: true
                modes:
                  loop: flf2v_self
                  transition: flf2v_ab
                  chaotic_states: [storm]
                  chaotic_mode: i2v_xfade
                interpolate:
                  model: interpolator
                  factor: \(mastering.rifeFactor)
                  ensemble: \(mastering.rifeEnsemble)
                  target_fps: \(fps)
                quality_gate:
                  metric: roi_motion_mae
                  min_mae: 0.012
                  max_mae: 0.18
                  max_retries: 3
                  seed_stride: 1009
            """
    }
}
