import Foundation

enum Qwen4UzuCacheControlMSL {
    static let header = """
        enum class CachePolicy : metal::ushort {
            Cached = 0,
            BypassL1 = 1,
            BypassL1L2 = 3
        };

        template <CachePolicy Policy, typename ValT, metal::enable_if_t<Policy == CachePolicy::Cached, int> = 0>
        inline ValT load_cache_control(const device ValT* p) {
            return *p;
        }

        template <CachePolicy Policy, typename ValT, metal::enable_if_t<Policy != CachePolicy::Cached, int> = 0>
        inline ValT load_cache_control(const device ValT* p) {
            return __builtin_nontemporal_load(p);
        }

        template <CachePolicy Policy, typename ValT>
        inline ValT load_cache_control(const constant ValT* p) {
            return *p;
        }

        template <CachePolicy Policy, typename ValT, metal::enable_if_t<Policy == CachePolicy::Cached, int> = 0>
        inline void store_cache_control(device ValT* p, ValT value) {
            *p = value;
        }

        template <CachePolicy Policy, typename ValT, metal::enable_if_t<Policy != CachePolicy::Cached, int> = 0>
        inline void store_cache_control(device ValT* p, ValT value) {
            __builtin_nontemporal_store(value, p);
        }
        """
}
