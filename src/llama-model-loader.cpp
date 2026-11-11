#include "llama-model-loader.h"

#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-hparams.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <thread>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <future>
#include <regex>
#include <unordered_set>

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_F8_E4M3:   name = LLAMA_FTYPE_PREFIX "F8_E4M3"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(llama_path_max(), 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int idx = 0; idx < n_split; ++idx) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, 3>>(enum llm_kv kid, std::array<float, 3> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint64_t>>(enum llm_kv kid, std::vector<uint64_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<int32_t>    (enum llm_kv kid, int32_t & result,     bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != arr_info.length) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = llm_kv(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);


llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;

    this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO;
    this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;

    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
        uint16_t n_split = 0;
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        // Load additional GGML contexts
        if (n_split > 1) {
            // make sure the main file is loaded first
            uint16_t idx = 0;
            const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            // generate list of splits if needed
            if (splits.empty()) {
                splits = llama_get_list_splits(fname, idx, n_split);
            }

            // in case user give a custom list of splits, check if it matches the expected number
            if (n_split != (uint16_t)splits.size()) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", splits.size(), n_split));
            }

            if (trace > 0) {
                LLAMA_LOG_INFO("%s: loading additional %d GGUFs\n", __func__, n_split);
            }

            // load other splits
            for (idx = 1; idx < n_split; idx++) {
                const char * fname_split = splits[idx].c_str();

                struct gguf_init_params split_params = {
                    /*.no_alloc = */ true,
                    /*.ctx      = */ &ctx,
                };
                gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
                if (!ctx_gguf) {
                    throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
                }

                // check idx
                {
                    const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                    if (kid < 0) {
                        throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                    }
                    int idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                    if (idx_gguf != idx) {
                        throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %d", idx_gguf, fname_split, idx));
                    }
                }

                files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
                contexts.emplace_back(ctx);

                // Save tensors data offset info of the shard.
                for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                    std::string tensor_name = std::string(cur->name);
                    // make sure there is no duplicated tensor names
                    if (weights_map.find(tensor_name) != weights_map.end()) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    n_elements += ggml_nelements(cur);
                    n_bytes    += ggml_nbytes(cur);
                    weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), idx, ctx_gguf.get(), cur));
                }
            }

            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), n_tensors);

            // sanity check
            {
                const int n_tensors_loaded = (int) weights_map.size();
                if (n_tensors != n_tensors_loaded) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %d found", n_tensors, n_tensors_loaded));
                }
            }

            LLAMA_LOG_INFO("%s: additional %d GGUFs metadata loaded.\n",  __func__, n_split - 1);
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }

        // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too
        const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0) {
            throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                __func__, gguf_get_data_offset(metadata), tensor_align));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        contexts.emplace_back(ctx);

        // Save tensors data offset info of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
    } else {
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            case GGML_TYPE_F8_E4M3: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3; break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                ftype = (llama_ftype) ftype_val;
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            const size_t MAX_VALUE_LEN = 40;
            std::string value          = gguf_kv_to_str(metadata, i, MAX_VALUE_LEN);
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (this->use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        this->use_mmap = false;
    }

    // CPU tensor parallelism shards weights with a strided (non-contiguous) per-row layout that
    // cannot be zero-copied from mmap -> force a real read into allocated buffers.
    // (upstream now sets this->use_mmap early from load_mode; operate on the member directly.)
    if (tp_cfg.enabled && this->use_mmap) {
        LLAMA_LOG_INFO("%s: tensor parallelism enabled (size=%d rank=%d) -> disabling mmap\n", __func__, tp_cfg.size, tp_cfg.rank);
        this->use_mmap = false;
    }

    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_SET_ROWS:
            {
                // w holds the row indices (e.g. d2t)
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                op_tensor = ggml_set_rows(ctx, a, b, w);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], 512, w->ne[2], w->ne[3]);
                op_tensor = ggml_mul_mat(ctx, w, b);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                // Used for either MoE expert routing or embedded adapter routing
                const int n_ids_used = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
                GGML_ASSERT(n_ids_used > 0);
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_ids_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                op_tensor = ggml_mul_mat_id(ctx, w, b, ids);
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used_max();
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// find the first buffer type in the list that can use the tensor
static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (weight_buft_supported(hparams, tensor, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

bool llama_model_loader::lazy_read::add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w) {
    if (mode == LLAMA_LAZY_MODE_OFF) {
        return false;
    }

    // do not lazy-read small tensors, it has significant overhead and is not worth it
    constexpr size_t auto_min_size = 4ull * 1024 * 1024 * 1024;
    if (mode != LLAMA_LAZY_MODE_ON && ggml_nbytes(t) <= auto_min_size) {
        return false;
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not available, so tensor %s (size = %zu MiB) is loaded into RAM in full\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
        return false;
    }

    if (w) {
        ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        tensors.insert(name);

        LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
    }

    return true;
}

// Which weights are sharded for CPU tensor parallelism, and how.
// FFN sharding (Phase 1): ffn_up/gate column-parallel (split output rows, no comm), ffn_down
// row-parallel (split the contraction -> needs an all-reduce in the graph).
// Attention sharding (Phase 2, when attn != 0): wq/wk/wv column-parallel (split output rows ==
// split Q/KV heads), wo row-parallel (split the contraction == per-head input) + all-reduce.
// Column-splitting wq/wk/wv reduces the local head counts; the loader compensates by dividing
// hparams.n_head/n_head_kv so build_qkv, build_attn and the KV cache use per-rank head counts.
// Gated-delta-net (linear attention) mixers — Qwen3-Next / Qwen3.5 / Qwen3.5-MoE — reuse the SSM
// tensor names but have a different concatenation layout and a per-head-dim (not grouped) ssm_norm,
// so they take a separate shard path (tp_gdn_plan_for) and separate output/replicate roles below.
static bool tp_is_gdn_arch(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
            return true;
        default:
            return false;
    }
}

static tp_shard_role tp_role_for_tensor(llm_arch arch, llm_tensor t, int attn, int ssm, tp_moe_mode moe_mode) {
    // Recurrent-mixer output / replicate roles. The concatenated projections are handled earlier by
    // tp_ssm_plan_for (Mamba-2) or tp_gdn_plan_for (gated-delta-net); only the simple ones are here.
    if (ssm) {
        if (tp_is_gdn_arch(arch)) {
            // gated-delta-net: ssm_out {value_dim,n_embd} -> ROW (split value_dim) + all-reduce;
            // ssm_norm {head_v_dim} is per-head-dim (identical across heads) -> replicate.
            switch (t) {
                case LLM_TENSOR_SSM_OUT:  return TP_SHARD_ROW;
                case LLM_TENSOR_SSM_NORM: return TP_SHARD_NONE;
                default: break;
            }
        } else {
            // Mamba-2: ssm_a, ssm_d {1,n_head} -> COLUMN (split n_head); ssm_norm {.,n_group} -> COLUMN
            //   (split groups); ssm_out {d_inner,n_embd} -> ROW (split d_inner) + all-reduce.
            switch (t) {
                case LLM_TENSOR_SSM_A:
                case LLM_TENSOR_SSM_D:
                case LLM_TENSOR_SSM_NORM: return TP_SHARD_COLUMN;
                case LLM_TENSOR_SSM_OUT:  return TP_SHARD_ROW;
                default: break;
            }
        }
    }
    switch (t) {
        case LLM_TENSOR_FFN_UP:
        case LLM_TENSOR_FFN_GATE:
            return TP_SHARD_COLUMN;
        case LLM_TENSOR_FFN_DOWN:
            return TP_SHARD_ROW;
        case LLM_TENSOR_ATTN_Q:
        case LLM_TENSOR_ATTN_K:
        case LLM_TENSOR_ATTN_V:
            return attn ? TP_SHARD_COLUMN : TP_SHARD_NONE;
        case LLM_TENSOR_ATTN_OUT:
            return attn ? TP_SHARD_ROW : TP_SHARD_NONE;
        // MLA (DeepSeek) per-query-head latent projections. The shared latent compressions
        // (attn_q_a, attn_kv_a_mqa, *_a_norm) stay REPLICATED. wq_b output is n_head*head_k -> COLUMN;
        // wk_b/wv_b are per-head 3D [.., .., n_head] -> slice the head dim (EXPERT-style ne[2] split).
        case LLM_TENSOR_ATTN_Q_B:
            return attn ? TP_SHARD_COLUMN : TP_SHARD_NONE;
        case LLM_TENSOR_ATTN_K_B:
        case LLM_TENSOR_ATTN_V_B:
            return attn ? TP_SHARD_EXPERT : TP_SHARD_NONE;
        // Fused MLA kv_b {kv_lora, n_head*(nope+v)} (when wk_b/wv_b are absent) -> COLUMN by head
        // (the even ne1 split lands on head boundaries). Without this it would load full-width while the
        // graph views it with the sharded n_head -> silently wrong output on rank>0.
        case LLM_TENSOR_ATTN_KV_B:
            return attn ? TP_SHARD_COLUMN : TP_SHARD_NONE;
        // K3's MLA output gate wqkv_gate {n_embd, n_head*head_v} -> COLUMN by head. Arch-gated: ATTN_GATE
        // is also the GDN mixer z-gate (qwen3next/35) and a full-attn gate (laguna/step35/afmoe) — those
        // must stay replicated / go through their own paths, so only shard it for K3.
        case LLM_TENSOR_ATTN_GATE:
            return (attn && arch == LLM_ARCH_KIMI_K3) ? TP_SHARD_COLUMN : TP_SHARD_NONE;
        // MoE routed experts. gate_inp (router) stays replicated so every rank routes identically.
        //   EXPERT mode: shard the n_expert dim (ne[2]) — each rank owns whole experts.
        //   TENSOR mode: shard each expert's intermediate n_ff like a dense FFN — gate/up COLUMN
        //     (split ne[1]), down ROW (split ne[0]); the n_expert dim (ne[2]) is kept on every rank.
        case LLM_TENSOR_FFN_UP_EXPS:
        case LLM_TENSOR_FFN_GATE_EXPS:
            if (moe_mode == TP_MOE_TENSOR) return TP_SHARD_COLUMN;
            return moe_mode == TP_MOE_EXPERT ? TP_SHARD_EXPERT : TP_SHARD_NONE;
        case LLM_TENSOR_FFN_DOWN_EXPS:
            if (moe_mode == TP_MOE_TENSOR) return TP_SHARD_ROW;
            return moe_mode == TP_MOE_EXPERT ? TP_SHARD_EXPERT : TP_SHARD_NONE;
        case LLM_TENSOR_FFN_GATE_UP_EXPS:   // merged gate+up experts: tensor mode unsupported (would
            return moe_mode == TP_MOE_EXPERT ? TP_SHARD_EXPERT : TP_SHARD_NONE; // cut the gate|up seam)
        default:
            return TP_SHARD_NONE;
    }
}

// Read this rank's shard of a tensor from the GGUF. A strided plan (nrows>1: tensor-parallel
// gate/up/down, one chunk per output row/expert) would otherwise do one read per chunk — millions of
// tiny, seek-heavy reads on a large model, pathological over a network filesystem. Instead read the
// enclosing span ONCE, sequentially, and extract the chunks in RAM. Contiguous plans (nrows==1:
// column / expert-parallel) and naturally-contiguous strides stay a single read.
static void tp_read_shard(llama_file * file, size_t offs, const tp_shard_plan & pl, uint8_t * dst) {
    // SSM concatenated-projection gather: the rank's data is a few contiguous spans (its kept
    // sub-slices of [z|x|B|C|dt]) packed in order. Each span is one sequential read.
    if (pl.n_seg > 0) {
        size_t dst_off = 0;
        for (int i = 0; i < pl.n_seg; i++) {
            file->seek(offs + pl.seg_src_off[i], SEEK_SET);
            file->read_raw(dst + dst_off, pl.seg_bytes[i]);
            dst_off += pl.seg_bytes[i];
        }
        return;
    }
    // Strided-row gather (gated-delta-net ssm_out): each output row contributes row_chunks strided
    // chunks (the rank's v-head value channels, which are R runs at stride nk*head_v_dim in ne0).
    if (pl.row_chunks > 1) {
        size_t last = 0;
        for (int c = 0; c < pl.row_chunks; c++) last = std::max(last, pl.row_chunk_off[c] + pl.chunk_bytes);
        const size_t span = (size_t) (pl.nrows - 1) * pl.src_stride + last;
        std::vector<uint8_t> buf(span);
        file->seek(offs + pl.base_off, SEEK_SET);
        file->read_raw(buf.data(), span);
        size_t dst_off = 0;
        for (int64_t r = 0; r < pl.nrows; r++) {
            for (int c = 0; c < pl.row_chunks; c++) {
                memcpy(dst + dst_off, buf.data() + (size_t) r * pl.src_stride + pl.row_chunk_off[c], pl.chunk_bytes);
                dst_off += pl.chunk_bytes;
            }
        }
        return;
    }
    if (pl.nrows <= 1 || pl.src_stride == pl.chunk_bytes) {
        const size_t n = (pl.nrows <= 1) ? pl.chunk_bytes : (size_t) pl.nrows * pl.chunk_bytes;
        file->seek(offs + pl.base_off, SEEK_SET);
        file->read_raw(dst, n);
        return;
    }
    const size_t span = (size_t) (pl.nrows - 1) * pl.src_stride + pl.chunk_bytes;
    std::vector<uint8_t> buf(span);
    file->seek(offs + pl.base_off, SEEK_SET);
    file->read_raw(buf.data(), span);
    for (int64_t r = 0; r < pl.nrows; r++) {
        memcpy(dst + (size_t) r * pl.chunk_bytes, buf.data() + (size_t) r * pl.src_stride, pl.chunk_bytes);
    }
}

// Build this rank's load plan for an SSM/Mamba-2 tensor under LLAMA_TP_SSM (channel/head sharding).
// The ssm_in / ssm_conv1d projections are CONCATENATIONS of differently-shaped sub-slices
//   ssm_in  : [ z(d_inner) | x(d_inner) | B(n_group*d_state) | C(n_group*d_state) | dt(n_head) ]
//   conv1d  : [           x(d_inner) | B(n_group*d_state) | C(n_group*d_state) ]
// so a plain even split would cut across the z|x|B|C|dt seams. Instead gather, per rank, each
// segment's own sub-range: z/x/dt split by heads (and d_inner), B/C split by groups when n_group
// divides the rank count else replicated. Returns 0 for a non-SSM tensor (use the generic path),
// 1 with the plan filled, or -1 for an SSM tensor that cannot be split this many ways.
static int tp_ssm_plan_for(llm_tensor t, const llama_hparams & hp, int rank, int size,
                           const ggml_tensor * cur, tp_shard_plan * out) {
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t n_group = hp.ssm_n_group;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t n_head  = hp.ssm_dt_rank;
    const bool    shard_g = (n_group % size == 0);   // shard B/C groups, else replicate them

    // each segment: full width along the split axis, and whether this rank takes only its slice
    struct seg_t { int64_t w; bool shard; };
    seg_t seg[5];
    int   nseg = 0;
    int   axis;   // 1 = split ne[1] (output rows of a 2D weight); 0 = split ne[0] (a 1D bias)

    switch (t) {
        case LLM_TENSOR_SSM_IN:
            seg[nseg++] = { d_inner,           true   };
            seg[nseg++] = { d_inner,           true   };
            seg[nseg++] = { n_group * d_state, shard_g };
            seg[nseg++] = { n_group * d_state, shard_g };
            seg[nseg++] = { n_head,            true   };
            axis = 1;
            break;
        case LLM_TENSOR_SSM_CONV1D:   // weight {d_conv, x|B|C} (2D) or bias {x|B|C} (1D)
            seg[nseg++] = { d_inner,           true   };
            seg[nseg++] = { n_group * d_state, shard_g };
            seg[nseg++] = { n_group * d_state, shard_g };
            axis = ggml_n_dims(cur) >= 2 ? 1 : 0;
            break;
        case LLM_TENSOR_SSM_DT:       // bias {n_head} (1D)
            seg[nseg++] = { n_head, true };
            axis = 0;
            break;
        default:
            return 0;
    }

    const int64_t block = ggml_blck_size(cur->type);
    const size_t  tsz   = ggml_type_size(cur->type);
    // bytes per unit of the split axis: a whole ne[0] row for a 2D weight; one element for a 1D bias
    // (1D ssm tensors are F32 -> block 1). For axis 0 with block>1 the seam wouldn't be block-aligned.
    if (axis == 0 && block != 1) return -1;
    const size_t unit = axis == 1 ? (size_t)(cur->ne[0] / block) * tsz : tsz;

    int64_t run = 0, kept = 0;
    out->n_seg = 0;
    for (int i = 0; i < nseg; i++) {
        int64_t off, w;
        if (seg[i].shard) {
            if (seg[i].w % size != 0) return -1;     // can't split this segment evenly
            w   = seg[i].w / size;
            off = run + (int64_t) rank * w;
        } else {
            w   = seg[i].w;                          // replicated: every rank keeps the whole segment
            off = run;
        }
        out->seg_src_off[out->n_seg] = (size_t) off * unit;
        out->seg_bytes[out->n_seg]   = (size_t) w   * unit;
        out->n_seg++;
        kept += w;
        run  += seg[i].w;
    }
    out->total_bytes = (size_t) kept * unit;
    out->ne2 = cur->ne[2];
    if (axis == 1) { out->ne0 = cur->ne[0]; out->ne1 = kept; }
    else           { out->ne0 = kept;       out->ne1 = cur->ne[1]; }
    out->nrows = 0; out->chunk_bytes = 0; out->base_off = 0; out->src_stride = 0;  // unused (n_seg>0)
    return 1;
}

// Build this rank's load plan for a FUSED QKV attention weight (LLM_TENSOR_ATTN_QKV). The tensor is
// [ Wq(n_head*head_dim) | Wk(n_head_kv*head_dim) | Wv(n_head_kv*head_dim) ] concatenated along the
// output dim, so the per-head shard is the same multi-segment column gather used for ssm_in: this
// rank takes its query-head slice of Wq and kv-head slice of Wk/Wv. Only applies to a *standard*
// fused QKV (identified by the output dim matching n_head*hd + 2*n_head_kv*hd); anything else with an
// ATTN_QKV name (e.g. a gated-delta-net mixer's wqkv) has a different width -> returns 0 so it stays
// replicated. Returns 0 (not a standard fused QKV), 1 (plan filled), or -1 (can't split this way).
static int tp_qkv_plan_for(llm_tensor t, const llama_hparams & hp, int rank, int size,
                           const ggml_tensor * cur, tp_shard_plan * out) {
    if (t != LLM_TENSOR_ATTN_QKV) return 0;
    const int64_t hd = hp.n_embd_head_k();
    const int64_t nq = (int64_t) hp.n_head()    * hd;
    const int64_t nk = (int64_t) hp.n_head_kv() * hd;
    const int64_t seg[3] = { nq, nk, nk };            // Wq, Wk, Wv output widths
    const bool    is_1d  = ggml_n_dims(cur) < 2;      // the bias is 1D
    const int64_t axis   = is_1d ? cur->ne[0] : cur->ne[1];
    if (axis != nq + 2 * nk) return 0;                // not a standard fused QKV -> leave replicated
    if (hp.n_head() % size != 0 || hp.n_head_kv() % size != 0) return -1;

    const int64_t block = ggml_blck_size(cur->type);
    const size_t  tsz   = ggml_type_size(cur->type);
    if (is_1d && block != 1) return -1;               // 1D bias must be block 1 (F32) to slice by head
    const size_t unit = is_1d ? tsz : (size_t)(cur->ne[0] / block) * tsz;

    int64_t run = 0, kept = 0;
    out->n_seg = 0;
    for (int i = 0; i < 3; i++) {
        if (seg[i] % size != 0) return -1;
        const int64_t w = seg[i] / size, off = run + (int64_t) rank * w;
        out->seg_src_off[out->n_seg] = (size_t) off * unit;
        out->seg_bytes[out->n_seg]   = (size_t) w   * unit;
        out->n_seg++;
        kept += w;
        run  += seg[i];
    }
    out->total_bytes = (size_t) kept * unit;
    out->ne2 = cur->ne[2];
    if (is_1d) { out->ne0 = kept;       out->ne1 = cur->ne[1]; }
    else       { out->ne0 = cur->ne[0]; out->ne1 = kept; }
    out->nrows = 0; out->chunk_bytes = 0; out->base_off = 0; out->src_stride = 0;
    return 1;
}

// Build this rank's load plan for a FUSED gate/up FFN weight (LLM_TENSOR_FFN_UP holding [gate|up]
// concatenated, ne[1] == 2*n_ff — e.g. Phi-3, used with LLM_FFN_SWIGLU). A plain COLUMN split would
// cut the gate|up seam (giving one rank all of gate, another all of up); instead take this rank's
// column slice of EACH half so the swiglu stays channel-aligned. Returns 0 if not a fused gate/up
// (normal separate ffn_up, ne[1]==n_ff -> generic COLUMN), 1 with plan, or -1 if it can't split.
static int tp_gate_up_plan_for(llm_tensor t, const llama_hparams & hp, int rank, int size,
                               const ggml_tensor * cur, tp_shard_plan * out) {
    if (t != LLM_TENSOR_FFN_UP) return 0;
    const int64_t n_ff = hp.n_ff();
    if (cur->ne[1] != 2 * n_ff) return 0;             // not a fused gate|up -> generic COLUMN path
    if (n_ff % size != 0) return -1;
    const int64_t block = ggml_blck_size(cur->type);
    const size_t  tsz   = ggml_type_size(cur->type);
    const size_t  unit  = (size_t)(cur->ne[0] / block) * tsz;   // bytes per output row (ne0 = n_embd)
    const int64_t w = n_ff / size;
    out->n_seg = 0;
    for (int i = 0; i < 2; i++) {                     // half 0 = gate, half 1 = up
        const int64_t off = (int64_t) i * n_ff + (int64_t) rank * w;
        out->seg_src_off[out->n_seg] = (size_t) off * unit;
        out->seg_bytes[out->n_seg]   = (size_t) w   * unit;
        out->n_seg++;
    }
    out->total_bytes = (size_t) (2 * w) * unit;
    out->ne0 = cur->ne[0]; out->ne1 = 2 * w; out->ne2 = cur->ne[2];
    out->nrows = 0; out->chunk_bytes = 0; out->base_off = 0; out->src_stride = 0;
    return 1;
}

// Build this rank's load plan for a gated-delta-net (linear attention) mixer weight — Qwen3-Next /
// Qwen3.5 / Qwen3.5-MoE. GDN is head-parallel: shard the k-heads (ssm_n_group) and v-heads
// (ssm_dt_rank) across ranks. The concatenated projections are gathered per-segment like ssm_in:
//   wqkv (ATTN_QKV) : [ q(key_dim) | k(key_dim) | v(value_dim) ]  key_dim=d_state*n_k, value_dim=d_inner
//   ssm_conv1d      : [ q(key_dim) | k(key_dim) | v(value_dim) ]  (depthwise; channels in q|k|v order)
//   ssm_beta_alpha  : per-k-group [beta|alpha] blocks (interleaved) -> contiguous by k-group (qwen3next)
//   ssm_beta, ssm_alpha : {n_embd, n_v} separate per-v-head projections (qwen35 / qwen35moe)
//   wqkv_gate (ATTN_GATE) : [ z(value_dim) ]                       (single sharded segment)
//   ssm_dt / ssm_a  : {n_v} 1-D per-v-head vectors
// ssm_out (ROW split) and ssm_norm ({head_v_dim}, replicated) go through tp_role_for_tensor instead.
// The legacy fused ssm_in ([q|k|v|z]) path is not supported yet -> refuse. Returns 0 for a non-GDN
// arch / unrecognised tensor (fall through), 1 with the plan, or -1 if a segment can't split N ways.
static int tp_gdn_plan_for(llm_arch arch, llm_tensor t, const llama_hparams & hp, int rank, int size,
                           const ggml_tensor * cur, tp_shard_plan * out) {
    if (!tp_is_gdn_arch(arch)) return 0;
    const int64_t d_state   = hp.ssm_d_state;
    const int64_t nk        = hp.ssm_n_group;             // num k-heads
    const int64_t nv        = hp.ssm_dt_rank;             // num v-heads
    const int64_t value_dim = hp.ssm_d_inner;             // = head_v_dim * nv

    // GDN GQA: k-heads (num_k = ssm_n_group) are shared across v-heads (num_v = ssm_dt_rank) via a
    // MODULAR pairing — the mixer ggml_repeat's q/k up to num_v, so v-head p uses k-head (p mod num_k).
    // Shard by K-GROUP: rank r owns k-heads [r*nk_loc, (r+1)*nk_loc) plus the v-heads that pair to them,
    // which are R = num_v/num_k STRIDED runs of nk_loc heads (runs at stride num_k in v-head index). This
    // keeps the local ratio num_v_loc/num_k_loc == R (integer) on every rank, so the graph repeat and the
    // fused op work unchanged. Requires num_k % size == 0 and num_v % num_k == 0 (also guarded in
    // llama.cpp before load) — refuse here otherwise.
    if (nk == 0 || nv == 0 || nk % size != 0 || nv % nk != 0) return -1;
    const int64_t R      = nv / nk;
    const int64_t nk_loc = nk / size;
    const int64_t hv     = value_dim / nv;                // head_v_dim

    // Two GDN head-pairing conventions decide how v-heads map to k-heads and thus how to shard:
    //  - MODULAR (qwen35 / qwen35moe): the mixer tiles q/k so v-head p uses k-head (p mod num_k) — v-heads
    //    are v-head-major, so this rank's v-heads are R STRIDED runs (stride num_k). Separate ssm_beta/alpha.
    //  - BLOCK/interleave (qwen3next): the mixer repeat-interleaves so v-head p uses k-head (p / R) — v-heads
    //    are k-group-major, so this rank's v-heads are ONE CONTIGUOUS run, ssm_out is a plain ROW split, and
    //    beta/alpha are a single fused ssm_ba tensor laid out per-k-group ([beta(R)|alpha(R)] each k-head).
    const bool block_pairing = (arch == LLM_ARCH_QWEN3NEXT);

    // ssm_out (row-parallel {value_dim, n_embd}): its contraction dim ne0 = head_v_dim*num_v is v-head-
    // structured. Block pairing -> the rank's v-heads are contiguous -> a plain contiguous ROW split works
    // (fall through to tp_role_for_tensor). Modular -> R strided runs along ne0, gathered per output row.
    if (t == LLM_TENSOR_SSM_OUT) {
        if (block_pairing) return 0;   // contiguous ROW split via the generic path
        const int64_t block = ggml_blck_size(cur->type);
        if ((nk_loc*hv) % block != 0 || (nk*hv) % block != 0) return -1;   // runs must be block-aligned
        out->n_seg      = 0;
        out->row_chunks = (int) R;
        out->chunk_bytes = ggml_row_size(cur->type, nk_loc*hv);
        out->src_stride  = ggml_row_size(cur->type, cur->ne[0]);           // full ne0 row
        out->base_off    = 0;
        out->nrows       = cur->ne[1];
        for (int64_t run = 0; run < R; run++) {
            out->row_chunk_off[run] = (size_t) run  * ggml_row_size(cur->type, nk*hv)
                                    + (size_t) rank * ggml_row_size(cur->type, nk_loc*hv);
        }
        out->ne0 = R*nk_loc*hv; out->ne1 = cur->ne[1]; out->ne2 = cur->ne[2];
        out->total_bytes = (size_t) out->nrows * out->row_chunks * out->chunk_bytes;
        return 1;
    }

    // The remaining tensors are ordered concatenations of per-head FIELDS. Each field is K-type (num_k
    // heads) or V-type (num_v heads), with a per-head width in axis units. A K-field -> one contiguous
    // slice of nk_loc heads; a V-field -> R strided runs of nk_loc heads (run r'th group of this rank's
    // k-heads). phw = per-head width along the split axis.
    struct field_t { int is_v; int64_t phw; };
    field_t field[3];
    int nf = 0;
    int axis;   // 1 = split ne[1] (2D weight rows); 0 = split ne[0] (1D vector)
    switch (t) {
        case LLM_TENSOR_ATTN_QKV:                          // [ q(k-heads) | k(k-heads) | v(v-heads) ]
            field[nf++] = {0, d_state}; field[nf++] = {0, d_state}; field[nf++] = {1, hv}; axis = 1; break;
        case LLM_TENSOR_SSM_CONV1D:                        // depthwise conv, channels [q|k|v]
            field[nf++] = {0, d_state}; field[nf++] = {0, d_state}; field[nf++] = {1, hv};
            axis = ggml_n_dims(cur) >= 2 ? 1 : 0; break;
        case LLM_TENSOR_ATTN_GATE:                         // z gate [v-heads]
            field[nf++] = {1, hv}; axis = 1; break;
        case LLM_TENSOR_SSM_BETA:                          // {n_embd, n_v} per-v-head, separate
        case LLM_TENSOR_SSM_ALPHA:                         // (qwen35 / qwen35moe)
            field[nf++] = {1, 1}; axis = 1; break;
        case LLM_TENSOR_SSM_DT:                            // bias {n_v} (1D)
        case LLM_TENSOR_SSM_A_NOSCAN:                      // {n_v} (1D)
            field[nf++] = {1, 1}; axis = 0; break;
        case LLM_TENSOR_SSM_BETA_ALPHA:                    // qwen3next fused ssm_ba {n_embd, 2*num_v}: per
            // k-head block of [beta(R)|alpha(R)] (k-group-major) -> shard contiguously by k-group, width 2R.
            if (!block_pairing) return -1;                 // modular archs use separate ssm_beta / ssm_alpha
            field[nf++] = {0, 2*R}; axis = 1; break;
        case LLM_TENSOR_SSM_IN:                            // legacy fused [q|k|v|z] not supported
            return -1;
        default:
            return 0;
    }

    const int64_t block = ggml_blck_size(cur->type);
    const size_t  tsz   = ggml_type_size(cur->type);
    if (axis == 0 && block != 1) return -1;   // 1D vectors are F32; can't slice a quant block by element
    const size_t unit = axis == 1 ? (size_t)(cur->ne[0] / block) * tsz : tsz;

    int64_t base = 0, kept = 0;
    out->n_seg = 0; out->row_chunks = 0;
    for (int f = 0; f < nf; f++) {
        const int64_t phw = field[f].phw;
        if (!field[f].is_v) {                              // K-field: one contiguous nk_loc-head slice
            if (out->n_seg >= TP_MAX_SEG) return -1;
            out->seg_src_off[out->n_seg] = (size_t)(base + (int64_t) rank * nk_loc * phw) * unit;
            out->seg_bytes[out->n_seg]   = (size_t)(nk_loc * phw) * unit;
            out->n_seg++; kept += nk_loc * phw;
            base += nk * phw;
        } else if (block_pairing) {                        // V-field, block: ONE contiguous nv_loc run
            const int64_t nv_loc = R * nk_loc;
            if (out->n_seg >= TP_MAX_SEG) return -1;
            out->seg_src_off[out->n_seg] = (size_t)(base + (int64_t) rank * nv_loc * phw) * unit;
            out->seg_bytes[out->n_seg]   = (size_t)(nv_loc * phw) * unit;
            out->n_seg++; kept += nv_loc * phw;
            base += nv * phw;
        } else {                                           // V-field, modular: R strided runs of nk_loc heads
            for (int64_t run = 0; run < R; run++) {
                if (out->n_seg >= TP_MAX_SEG) return -1;
                out->seg_src_off[out->n_seg] = (size_t)(base + (run*nk + (int64_t) rank*nk_loc) * phw) * unit;
                out->seg_bytes[out->n_seg]   = (size_t)(nk_loc * phw) * unit;
                out->n_seg++; kept += nk_loc * phw;
            }
            base += nv * phw;
        }
    }
    out->total_bytes = (size_t) kept * unit;
    out->ne2 = cur->ne[2];
    if (axis == 1) { out->ne0 = cur->ne[0]; out->ne1 = kept; }
    else           { out->ne0 = kept;       out->ne1 = cur->ne[1]; }
    out->nrows = 0; out->chunk_bytes = 0; out->base_off = 0; out->src_stride = 0;
    if (getenv("LLAMA_TP_GDN_DEBUG")) {
        LLAMA_LOG_INFO("tp_gdn: '%s' %s ne=[%lld,%lld] axis=%d unit=%zu R=%lld nseg=%d ->", ggml_get_name(cur),
            ggml_type_name(cur->type), (long long)cur->ne[0], (long long)cur->ne[1], axis, unit,
            (long long)R, out->n_seg);
        for (int i = 0; i < out->n_seg; i++) {
            LLAMA_LOG_INFO(" [off=%zu bytes=%zu]", out->seg_src_off[i], out->seg_bytes[i]);
        }
        LLAMA_LOG_INFO(" -> ne=[%lld,%lld]\n", (long long)out->ne0, (long long)out->ne1);
    }
    return 1;
}

// K3-only: shard the KDA (Kimi delta-net) GATE tensors by head under --tp-attn. K3's KDA is R=1
// (num_k == num_v == n_head, no GQA), so every split is a single contiguous whole-head slice — far
// simpler than tp_gdn_plan_for's strided runs. The head-carrying projections wq/wk/wv (ATTN_Q/K/V)
// and wo (ATTN_OUT) shard via their existing attention roles; ssm_f_a and ssm_o_norm stay REPLICATED
// (return 0 -> role NONE). These SSM_* tensor names are shared with real SSM/GDN archs, so gate on
// KIMI_K3 and fire only under --tp-attn. Returns 0 for non-K3 / unhandled tensors (fall through),
// 1 with the plan filled, or -1 on a divisibility / block-alignment refusal.
static int tp_kda_plan_for(llm_arch arch, llm_tensor t, int rank, int size,
                           const ggml_tensor * cur, tp_shard_plan * out) {
    if (arch != LLM_ARCH_KIMI_K3) return 0;
    tp_shard_role role;
    switch (t) {
        case LLM_TENSOR_SSM_BETA:      // {n_embd, n_head}     -> split n_head  (ne1)
        case LLM_TENSOR_SSM_F_B:       // {head_dim, d_inner}  -> split d_inner (ne1)
        case LLM_TENSOR_SSM_G:         // {n_embd, d_inner}    -> split d_inner (ne1)
            role = TP_SHARD_COLUMN; break;
        case LLM_TENSOR_SSM_CONV1D_Q:
        case LLM_TENSOR_SSM_CONV1D_K:
        case LLM_TENSOR_SSM_CONV1D_V:  // {d_conv, 1, d_inner} -> split d_inner (ne2 depthwise channels)
            role = TP_SHARD_EXPERT; break;
        case LLM_TENSOR_SSM_DT:        // bias {d_inner} (1-D F32) -> split d_inner (ne0)
            role = TP_SHARD_ROW; break;
        case LLM_TENSOR_SSM_A:         // {n_head} or {1,n_head} (1-D F32) -> split n_head
            role = (cur->ne[1] > 1) ? TP_SHARD_COLUMN : TP_SHARD_ROW; break;
        default:
            return 0;  // wq/wk/wv/wo (attn roles), ssm_f_a / ssm_norm (replicate), MLA tensors
    }
    return tp_shard_plan_make(role, rank, size, cur->ne[0], cur->ne[1], cur->ne[2],
                              ggml_blck_size(cur->type), ggml_type_size(cur->type), out) == 0 ? 1 : -1;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // set below, before buft_for_tensor() runs
    bool is_lazy = false;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy };

        auto it = ctx_map.find(key);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            if (files.empty()) {
                max_n_tensors += hparams.n_layer()*256; // this should be well above what any model actually uses
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(key, ctx);

            return ctx;
        }
        return it->second.get();
    };

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            const size_t nbytes = ggml_nbytes(t_meta);
            LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", tn.str().c_str(), nbytes);

            size_data -= nbytes;
            n_created++;

            return nullptr;
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors are always used with GGML_OP_MUL_MAT_ID
        ggml_op op;
        if (tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0) {
            op = info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD;
        } else if (hparams.router_layer >= 0 && tn.suffix != nullptr &&
                (strcmp(tn.suffix, "lora_a") == 0 || strcmp(tn.suffix, "lora_b") == 0)) {
            op = GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        if (is_lazy) {
            return lazy_read::buft();
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                buft_list = buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_buffer_type_t buft = nullptr;

        // check overrides
        if (tensor_buft_overrides) {
            std::string tensor_name = tn.str();
            for (const auto * overrides = tensor_buft_overrides; overrides->pattern != nullptr; ++overrides) {
                std::regex pattern(overrides->pattern);
                if (std::regex_search(tensor_name, pattern)) {
                    if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                        // when overriding to a CPU buffer, consider the extra buffer types
                        buft = select_weight_buft(hparams, t_meta, op, buft_list_cpu);
                        if (use_mmap) {
                            static std::once_flag once;
                            std::call_once(once, [] {
                                LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                            });
                        }
                    } else {
                        buft = overrides->buft;
                    }

                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                            tensor_name.c_str(),
                            ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                            ggml_backend_buft_name(buft));
                    break;
                }
            }
        }

        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        // avoid using a host buffer when using mmap
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        if (use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("no CPU backend found");
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        return buft;
    };

    if (files.empty()) {
        if (flags & TENSOR_SKIP_IF_VIRTUAL) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        GGML_ASSERT(buft != nullptr);
        ggml_context * ctx = ctx_for_buft(buft);
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        return ret;
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    if (flags & TENSOR_READ_LAZY) {
        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()));
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (buft == nullptr) {
        return nullptr;
    }

    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    // CPU tensor parallelism: create this rank's SHARD of the tensor (smaller ne), and record
    // the load plan so load_data_for reads only the rank's slice from the GGUF.
    // (upstream reshapes into t_meta; shard the final allocated shape, not the raw cur.)
    struct ggml_tensor * tensor = nullptr;
    tp_shard_plan tp_plan = {};   // zero-init: n_seg/row_chunks default off unless a plan builder sets them
    bool tp_sharded = false;
    bool tp_refused = false;          // a TP role applied but the shape can't be split this many ways
    const char * tp_why = "";
    if (tp_cfg.enabled) {
        // Fused gate|up FFN weight needs the 2-segment gather (else the swiglu seam is cut). Always-on.
        const int r = tp_gate_up_plan_for(tn.tensor, hparams, tp_cfg.rank, tp_cfg.size, cur, &tp_plan);
        if (r == 1)       { tp_sharded = true; }
        else if (r == -1) { tp_refused = true; }
    }
    if (!tp_sharded && !tp_refused && tp_cfg.enabled && tp_cfg.attn) {
        // Fused QKV attention weight/bias needs the per-head multi-segment gather (hparams-aware).
        const int r = tp_qkv_plan_for(tn.tensor, hparams, tp_cfg.rank, tp_cfg.size, cur, &tp_plan);
        if (r == 1)       { tp_sharded = true; }
        else if (r == -1) { tp_refused = true; }
    }
    if (!tp_sharded && !tp_refused && tp_cfg.enabled && tp_cfg.attn) {
        // K3 KDA (delta-net) gate tensors are SSM-named, so the attn roles below don't touch them;
        // shard them by head here (contiguous whole-head slices) so they match the divided n_head.
        const int r = tp_kda_plan_for(get_arch(), tn.tensor, tp_cfg.rank, tp_cfg.size, cur, &tp_plan);
        if (r == 1)       { tp_sharded = true; }
        else if (r == -1) { tp_refused = true; }
    }
    if (!tp_sharded && !tp_refused && tp_cfg.enabled && tp_cfg.ssm) {
        // Gated-delta-net (Qwen3-Next/3.5) mixer projections: per-head multi-segment gather. Checked
        // before the Mamba-2 path since GDN reuses the SSM tensor names with a different layout.
        // Use the loader's arch (from the GGUF): tn.arch is bound at model construction, before the
        // real arch is known, so it can be UNKNOWN here.
        const int r = tp_gdn_plan_for(get_arch(), tn.tensor, hparams, tp_cfg.rank, tp_cfg.size, cur, &tp_plan);
        if (r == 1)       { tp_sharded = true; }
        else if (r == -1) { tp_refused = true; }
    }
    if (!tp_sharded && !tp_refused && tp_cfg.enabled && tp_cfg.ssm) {
        // SSM/Mamba-2 concatenated projections need the multi-segment gather (hparams-aware).
        const int r = tp_ssm_plan_for(tn.tensor, hparams, tp_cfg.rank, tp_cfg.size, &t_meta, &tp_plan);
        if (r == 1)       { tp_sharded = true; }
        else if (r == -1) { tp_refused = true; }
    }
    if (!tp_sharded && !tp_refused && tp_cfg.enabled) {
        tp_shard_role tp_role = tp_role_for_tensor(get_arch(), tn.tensor, tp_cfg.attn, tp_cfg.ssm, tp_cfg.moe_mode);
        if (tp_role != TP_SHARD_NONE) {
            // Dense (non-expert) FFN block-alignment fallback. gate/up split COLUMN (needs only
            // n_ff % size == 0) but ffn_down splits ROW on the contraction (n_ff), which must stay
            // quant-block-aligned: n_ff % (size*block) == 0. At TP sizes where those disagree (e.g.
            // K3 n_ff=33792, q4_K block 256: gate/up shard at size 8 but ffn_down's row-split would
            // cut a quant block and refuse) we'd load an inconsistent gate/up-sharded + down-refused
            // FFN. Rather than fail the load, REPLICATE the whole dense FFN on every rank: each rank
            // computes it in full and the graph skips the ffn_down all-reduce (see build_ffn). This is
            // only the leading dense layer(s) (n_layer_dense_lead — 1 for K3), so the redundant read is
            // <1% of the per-token bytes, and it unblocks 8/16-way TP that the dense FFN alone gates.
            // Only fires when the shape actually requires it — sizes that divide cleanly (2,4 for K3)
            // still shard as before. Test against block 256 (the max quant block) so the decision is
            // identical for gate/up/down regardless of their individual quant types; a coarser type is
            // then guaranteed shardable too. (Fused gate/up — Phi-3 — is handled earlier by
            // tp_gate_up_plan_for and never reaches here, so no shard/replicate mix is possible.)
            // TODO: group-replicate (shard to the largest block-aligned divisor, replicate across the
            // leftover rank groups) would cut this to n_ff/4 per rank; not worth the complexity yet.
            // TODO(hardening): key the block on ffn_down's actual type (look up the sibling meta) so
            // block<256 FFNs (q8_0/q4_0/f16) shard when they can instead of over-replicating; and
            // propagate this decision to the graph explicitly (a replicated-layer flag) rather than the
            // build_ffn heuristic down->ne[0]==n_ff(il), which misfires on archs whose dense ffn_down
            // width != n_ff (Arctic residual MLP, Qwen-1 n_ff/2). Also mirror this replicate criterion
            // into tp_gate_up_plan_for for fused gate/up so a fused-up shard + down replicate can't mix.
            // Restrict to 2-D weight matrices: 1-D FFN biases/scalars share these enums and must not
            // take the replicate path (a replicated bias against a sharded activation asserts in add).
            const bool dense_ffn = (tn.tensor == LLM_TENSOR_FFN_GATE ||
                                    tn.tensor == LLM_TENSOR_FFN_UP   ||
                                    tn.tensor == LLM_TENSOR_FFN_DOWN) &&
                                   ggml_n_dims(&t_meta) == 2 &&
                                   tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0;
            const int64_t n_ff_axis = (tp_role == TP_SHARD_ROW) ? t_meta.ne[0] : t_meta.ne[1];
            const bool dense_ffn_replicate = dense_ffn &&
                (n_ff_axis % ((int64_t) tp_cfg.size * 256) != 0);
            if (dense_ffn_replicate) {
                // leave tp_sharded=false, tp_refused=false -> falls through to the replicate (dup) path
            } else if (tp_shard_plan_make(tp_role, tp_cfg.rank, tp_cfg.size, t_meta.ne[0], t_meta.ne[1], t_meta.ne[2],
                                   ggml_blck_size(t_meta.type), ggml_type_size(t_meta.type), &tp_plan) == 0) {
                tp_sharded = true;
            } else {
                tp_refused = true;
                if (tp_role == TP_SHARD_ROW) tp_why = " — n_ff/size not quant-block-aligned; try a smaller size or EP mode";
            }
        }
    }
    if (tp_sharded) {
        int64_t sne[GGML_MAX_DIMS] = { tp_plan.ne0, tp_plan.ne1, tp_plan.ne2, t_meta.ne[3] };
        tensor = ggml_new_tensor(ctx, t_meta.type, ggml_n_dims(&t_meta), sne);
        ggml_set_name(tensor, ggml_get_name(&t_meta));
        tp_plans[ggml_get_name(&t_meta)] = tp_plan;
        if (getenv("LLAMA_TP_GDN_DEBUG")) {
            LLAMA_LOG_INFO("tp_shard: '%s' %s [%lld,%lld,%lld] -> [%lld,%lld,%lld]\n", ggml_get_name(&t_meta),
                ggml_type_name(t_meta.type), (long long)t_meta.ne[0], (long long)t_meta.ne[1], (long long)t_meta.ne[2],
                (long long)tp_plan.ne0, (long long)tp_plan.ne1, (long long)tp_plan.ne2);
        }
    } else if (tp_refused) {
        // fail loudly so the loader and graph stay consistent (and the user picks a valid TP size or
        // mode) rather than silently loading the full tensor.
        throw std::runtime_error(format(
            "CPU TP: cannot shard tensor '%s' [%lld,%lld,%lld] (%s) %d ways%s",
            ggml_get_name(&t_meta), (long long)t_meta.ne[0], (long long)t_meta.ne[1], (long long)t_meta.ne[2],
            ggml_type_name(t_meta.type), tp_cfg.size, tp_why));
    } else {
        tensor = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(tensor, ggml_get_name(&t_meta));
        if (getenv("LLAMA_TP_GDN_DEBUG")) {
            const char * nm = ggml_get_name(&t_meta);
            if (strstr(nm, "_exps") || strstr(nm, "shexp")) {
                tp_shard_role r = tp_cfg.enabled
                    ? tp_role_for_tensor(get_arch(), tn.tensor, tp_cfg.attn, tp_cfg.ssm, tp_cfg.moe_mode)
                    : TP_SHARD_NONE;
                LLAMA_LOG_INFO("tp_replicate(FULL): '%s' [%lld,%lld,%lld] role=%d moe_mode=%d enabled=%d\n",
                    nm, (long long)t_meta.ne[0], (long long)t_meta.ne[1], (long long)t_meta.ne[2],
                    (int)r, (int)tp_cfg.moe_mode, (int)tp_cfg.enabled);
            }
        }
    }

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    return tensor;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    if (n_created > n_tensors) {
        throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
    }
    if (n_created < n_tensors) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
        }
        LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    // note: read_lazy also requires mmap; this condition make sure it's usable even when --load-mode is not set to mmap
    if (use_mmap || lazy.any()) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    is_numa = is_numa_fn();
                }
            }

            const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;

            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch_size, is_numa,
                    lazy.for_file(idx));
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    // compute the total size of all tensors for progress reporting
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// merge a list of [first, last) ranges into a sorted, non-overlapping list
static mapping_ranges merge_ranges(mapping_ranges ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    mapping_ranges res;
    for (const auto & range : ranges) {
        if (!res.empty() && range.first <= res.back().last) {
            res.back().last = std::max(res.back().last, range.last);
        } else {
            res.push_back(range);
        }
    }

    return res;
}

// subtract the sorted, non-overlapping ranges 'sub' from 'a'
static mapping_ranges sub_ranges(const mapping_ranges & a, const mapping_ranges & sub) {
    mapping_ranges res;

    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.last <= cur || y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.push_back({ cur, y.first });
            }
            cur = std::max(cur, y.last);
        }
        if (cur < x.last) {
            res.push_back({ cur, x.last });
        }
    }

    return res;
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // data of this context, and data of the other contexts that share the same file
    // a weight that is mapped in several contexts (e.g. the token embedding) is not foreign data
    std::unordered_set<const llama_tensor_weight *> own;
    mapping_ranges own_ranges;
    mapping_ranges other;

    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx) {
            continue;
        }
        own.insert(weight);
        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
    }

    for (const auto & it : ctx_map) {
        if (!it.second || it.second.get() == ctx) {
            continue;
        }

        for (ggml_tensor * tensor = ggml_get_first_tensor(it.second.get()); tensor; tensor = ggml_get_next_tensor(it.second.get(), tensor)) {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx || own.count(weight)) {
                continue;
            }
            other.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    }

    return sub_ranges(merge_ranges(std::move(own_ranges)), merge_ranges(std::move(other)));
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (!use_mmap) { return; }
    mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;

    // note: CPU tensor parallelism does not shard here — this path serves the quantizer
    // (llama-quant), which reads full tensors. Sharded reads happen in load_all_data().

    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs + offs, SEEK_SET);
        file->read_raw(buf, size);
    }

    if (check_tensors && !ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
    // NVMe raid configurations might require more / larger buffers.
    constexpr size_t n_buffers = 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency
    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1 * 1024 * 1024;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        if (use_mmap || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.empty() ? nullptr : bufs[0];
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs[0])),
            ggml_backend_name(upload_backend));
    }

    std::vector<ggml_tensor *> tensors;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        tensors.push_back(cur);
    }

    // without mmap, tensors in non-host buffers are staged through a temporary buffer sized like the tensor
    // load them biggest-first so the largest staging buffer is allocated while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
            const bool staged_b = b->buffer && !ggml_backend_buffer_is_host(b->buffer);
            if (staged_a != staged_b) {
                return staged_a;
            }
            return staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

    // PARALLEL PREPASS for host-buffer tensors.
    //
    // The serial loop below reads each host tensor with a blocking seek+read on one thread, which
    // cannot keep a parallel filesystem or an NVMe array busy: measured here at ~0.9 GB/s against
    // ~4 GB/s available, so a 381 GB model takes tens of minutes to load. These reads are mutually
    // independent (distinct file offsets, distinct destination memory, destination already
    // allocated), so they parallelise cleanly via read_raw_at, which is positioned and therefore
    // does not touch the shared file offset.
    //
    // Deliberately narrow. A tensor is only eligible when it needs no staging, no transform and no
    // ordering: host buffer, already allocated, not mmap (mmap does not read at all -- it faults
    // lazily), not a TP shard (those go through a strided gather and a backend set so a repack
    // buffer transforms them), not direct I/O (pread there needs aligned buffers and offsets), and
    // not check_tensors (which owns its own async validation). Everything else falls through to
    // the serial loop unchanged.
    std::unordered_set<const ggml_tensor *> preloaded;
    const int n_load_threads = [&]() -> int {
        if (use_mmap || check_tensors) {
            return 1;
        }
        const char * env = getenv("LLAMA_LOAD_THREADS");
        if (env == nullptr) {
            return 1;  // opt-in until measured; see LLAMA_LOAD_THREADS
        }
        const int n = atoi(env);
        return std::max(1, std::min(n, 64));
    }();

    if (n_load_threads > 1) {
        struct load_job { ggml_tensor * tensor; llama_file * file; size_t offs; size_t size; };
        std::vector<load_job> jobs;
        for (ggml_tensor * cur : tensors) {
            const auto * weight = get_weight(ggml_get_name(cur));
            if (weight == nullptr || cur->buffer == nullptr || cur->data == nullptr) {
                continue;
            }
            if (!ggml_backend_buffer_is_host(cur->buffer)) {
                continue;
            }
            // Mirror the serial loop's `from_mapping = use_mmap || lazy.has(cur)` exactly. A lazy
            // tensor is served from an mmap even when use_mmap is false, and its buffer type is
            // the plain CPU one, so it LOOKS like an ordinary host tensor here. Reading it eagerly
            // would both fault in the whole thing -- precisely what lazy exists to avoid, e.g. a
            // 105 GiB Engram table -- and write into the mapped region. Today such tensors also
            // have data == nullptr until ggml_backend_tensor_alloc runs inside the loop, so the
            // check above happens to exclude them, but that is allocation order, not a guarantee.
            if (lazy.has(cur)) {
                continue;
            }
            if (tp_plans.find(ggml_get_name(cur)) != tp_plans.end()) {
                continue;
            }
            llama_file * f = files.at(weight->idx).get();
            if (f->read_alignment() != 1) {
                continue;  // direct I/O: positioned reads need alignment, leave to the serial path
            }
            jobs.push_back({ cur, f, weight->offs, ggml_nbytes(cur) });
        }

        if (!jobs.empty()) {
            // biggest first, so the tail of the run is small jobs and threads finish together
            std::stable_sort(jobs.begin(), jobs.end(),
                [](const load_job & a, const load_job & b) { return a.size > b.size; });

            LLAMA_LOG_INFO("%s: loading %zu host tensors with %d threads\n",
                __func__, jobs.size(), n_load_threads);

            std::atomic<size_t> next_job{0};
            std::mutex err_mutex;
            std::string err;
            std::vector<std::thread> workers;
            for (int t = 0; t < n_load_threads; ++t) {
                workers.emplace_back([&]() {
                    for (;;) {
                        const size_t i = next_job.fetch_add(1);
                        if (i >= jobs.size()) {
                            return;
                        }
                        const load_job & j = jobs[i];
                        try {
                            j.file->read_raw_at(j.tensor->data, j.size, j.offs);
                        } catch (const std::exception & e) {
                            std::lock_guard<std::mutex> lock(err_mutex);
                            if (err.empty()) {
                                err = format("tensor '%s': %s", ggml_get_name(j.tensor), e.what());
                            }
                            return;
                        }
                    }
                });
            }
            for (auto & w : workers) {
                w.join();
            }
            if (!err.empty()) {
                throw std::runtime_error(format("parallel tensor load failed: %s", err.c_str()));
            }
            for (const load_job & j : jobs) {
                preloaded.insert(j.tensor);
            }
        }
    }

    // staging buffer for non-host buffers without async uploads, reused because a fresh allocation per tensor page faults on every load
    std::vector<no_init<uint8_t>> read_buf;
    for (struct ggml_tensor * cur : tensors) {
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            continue;
        }

        if (progress_callback) {
            if (!progress_callback((float) size_done / size_data, progress_callback_user_data)) {
                return false;
            }
        }

        size_t n_size = ggml_nbytes(cur);

        const bool from_mapping = use_mmap || lazy.has(cur);

        if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            // the tensors of a file can be spread across several buffers - find the one containing this tensor's data
            ggml_backend_buffer_t buf_mmap = nullptr;
            for (const auto & buf : bufs) {
                const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    break;
                }
            }

            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                    return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                }));
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);

                // locking a lazy tensor would fault all of it in, which is what lazy avoids
                if (lmlocks && !lazy.has(cur)) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    lmlock->grow_to(weight->offs + n_size);
                }

                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
        } else {
            const auto & file = files.at(weight->idx);

            // CPU tensor parallelism: gather this rank's (possibly strided) shard into a staging buffer
            // and set it via the backend, so a repack/extra (non-host) buffer transforms it the same way
            // it would a full tensor. Writing straight to tensor->data would skip that transform and a
            // repack buffer would then read raw quant bytes as repacked -> garbage (Q4_K on VNNI hosts).
            auto tp_it = tp_plans.find(ggml_get_name(cur));
            if (tp_it != tp_plans.end()) {
                std::vector<uint8_t> shard(n_size);
                tp_read_shard(file.get(), weight->offs, tp_it->second, shard.data());
                if (check_tensors && !ggml_validate_row_data(cur->type, shard.data(), n_size)) {
                    throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                }
                ggml_backend_tensor_set(cur, shard.data(), 0, n_size);
            } else if (ggml_backend_buffer_is_host(cur->buffer)) {
                if (preloaded.find(cur) == preloaded.end()) {
                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(cur->data, n_size);
                }
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(buffer_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // with direct IO read the aligned range around the tensor and use the data inside it, so no bounce buffer is needed
                    const size_t align          = file->read_alignment();
                    const size_t aligned_offset = weight->offs & ~(align - 1);
                    const size_t pad            = weight->offs - aligned_offset;
                    const size_t read_size      = (pad + n_size + align - 1) & ~(align - 1);
                    const size_t buf_size       = read_size + align - 1;

                    // tensors come biggest-first: shrink the buffer when it gets too large, so peak memory stays close to one tensor
                    if (read_buf.size() < buf_size || read_buf.size() > 2*buf_size) {
                        // free the old buffer first, `read_buf = {}` would keep its capacity
                        read_buf = std::vector<no_init<uint8_t>>();
                        read_buf.resize(buf_size);
                    }
                    uint8_t * read_dst = (uint8_t *) GGML_PAD((uintptr_t) read_buf.data(), align);
                    file->seek(aligned_offset, SEEK_SET);
                    file->read_raw_unsafe(read_dst, read_size);

                    const uint8_t * data = read_dst + pad;
                    ggml_backend_tensor_set(cur, data, 0, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, data, n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        size_done += n_size;
    }

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
    }
}
