#if defined(__APPLE__) && defined(__cplusplus) && defined(__OPTIMIZE__) && !defined(DEBUG) && \
    defined(MLX_USE_ACCELERATE) && defined(_METAL_) && defined(SWIFTPM_BUNDLE)
static_assert(__builtin_strcmp(SWIFTPM_BUNDLE, "mlx-swift_Cmlx") == 0, "Unexpected MLX bundle");
#ifndef NDEBUG
#define NDEBUG 1
#endif
#endif
