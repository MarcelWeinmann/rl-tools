#include "../../../version.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_LAYER_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_LAYER_H
#include "../../../nn/activation_functions.h"
#include "../../../utils/generic/typing.h"
#include "../../../containers/matrix/matrix.h"

#include "../../../nn/capability/capability.h"
#include "../../../nn/parameters/parameters.h"

/*
    Perceiver-style cross-attention encoder over a set of opponent tokens
    (arXiv:2605.22748 "Superhuman Safe and Agile Racing through Multi-Agent RL").

    The input feature vector is interpreted as:
        [ passthrough prefix (TOKEN_OFFSET) | N_TOKENS x TOKEN_DIM | passthrough suffix ]
    The suffix is whatever remains after the tokens (e.g. the action dims appended to the
    observation in the critic input). NUM_LATENTS learned latent queries attend to the
    tokens (keys/values) via NUM_HEADS-head cross-attention with HEAD_DIM per head. The
    flattened latent outputs replace the token block:
        [ prefix | NUM_LATENTS x MODEL_DIM | suffix ]
    which makes the opponent representation permutation-invariant in the tokens.

    Inactive tokens. The key and value projections have no bias, so an all-zero (inactive)
    token has key 0 and value 0: it adds nothing to the weighted sum, but its logit is 0, not
    -inf, so it still takes a share of the softmax. Without masking, one opponent among four
    empty slots gets ~1/5 of the weight it would get alone, and the encoding of the same scene
    depends on how many empty slots there are. MASK_ZERO_TOKENS = true excludes all-zero
    tokens from the softmax (probability 0, no gradient). With no active token at all the
    attention output is 0 and the latents are b_o, the same as without masking.
    The default (false) keeps the unmasked behaviour bit for bit, so networks trained without
    the mask still compute the function they were trained as.
*/

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::nn::layers::cross_attention {
    template<typename T_TYPE_POLICY, typename T_TI, T_TI T_N_TOKENS, T_TI T_TOKEN_DIM, T_TI T_TOKEN_OFFSET, T_TI T_NUM_LATENTS, T_TI T_NUM_HEADS, T_TI T_HEAD_DIM, typename T_PARAMETER_GROUP=parameters::groups::Input, bool T_MASK_ZERO_TOKENS=false>
    struct Configuration{
        using TYPE_POLICY = T_TYPE_POLICY;
        using TI = T_TI;
        static constexpr TI N_TOKENS = T_N_TOKENS;
        static constexpr TI TOKEN_DIM = T_TOKEN_DIM;
        static constexpr TI TOKEN_OFFSET = T_TOKEN_OFFSET;
        static constexpr TI NUM_LATENTS = T_NUM_LATENTS;
        static constexpr TI NUM_HEADS = T_NUM_HEADS;
        static constexpr TI HEAD_DIM = T_HEAD_DIM;
        static constexpr TI MODEL_DIM = NUM_HEADS * HEAD_DIM;
        static constexpr TI ENCODING_DIM = NUM_LATENTS * MODEL_DIM;
        using PARAMETER_GROUP = T_PARAMETER_GROUP;
        // exclude all-zero (inactive) tokens from the softmax, see the comment at the top
        static constexpr bool MASK_ZERO_TOKENS = T_MASK_ZERO_TOKENS;
    };
    template <typename T_CONFIG, typename T_CAPABILITY, typename T_INPUT_SHAPE>
    struct Specification: T_CAPABILITY, T_CONFIG{
        using CONFIG = T_CONFIG;
        using TYPE_POLICY = typename CONFIG::TYPE_POLICY;
        using TI = typename CONFIG::TI;
        using CAPABILITY = T_CAPABILITY;
        using INPUT_SHAPE = T_INPUT_SHAPE;
        static constexpr TI INPUT_DIM = get_last(INPUT_SHAPE{});
        static_assert(INPUT_DIM >= CONFIG::TOKEN_OFFSET + CONFIG::N_TOKENS * CONFIG::TOKEN_DIM, "cross_attention: input does not contain the token block");
        static constexpr TI SUFFIX_DIM = INPUT_DIM - CONFIG::TOKEN_OFFSET - CONFIG::N_TOKENS * CONFIG::TOKEN_DIM;
        static constexpr TI OUTPUT_DIM = CONFIG::TOKEN_OFFSET + CONFIG::ENCODING_DIM + SUFFIX_DIM;
        template <typename NEW_INPUT_SHAPE>
        struct OUTPUT_SHAPE_FACTORY{
            static constexpr TI NEW_INPUT_DIM = get_last(NEW_INPUT_SHAPE{});
            static_assert(NEW_INPUT_DIM == INPUT_DIM);
            using SHAPE = tensor::Replace<NEW_INPUT_SHAPE, OUTPUT_DIM, length(NEW_INPUT_SHAPE{})-1>;
        };
        using OUTPUT_SHAPE = typename OUTPUT_SHAPE_FACTORY<INPUT_SHAPE>::SHAPE;
        // Broadcast over all leading dimensions (like the dense layer, matrix_view based)
        static constexpr TI INTERNAL_BATCH_SIZE = get<0>(tensor::CumulativeProduct<tensor::PopBack<INPUT_SHAPE>>{});
        static constexpr TI NUM_WEIGHTS = CONFIG::NUM_LATENTS * CONFIG::MODEL_DIM + 2 * CONFIG::MODEL_DIM * CONFIG::TOKEN_DIM + CONFIG::MODEL_DIM * CONFIG::MODEL_DIM + CONFIG::MODEL_DIM;
    };
    template<typename SPEC_1, typename SPEC_2>
    constexpr bool check_spec_memory =
            SPEC_1::INPUT_DIM == SPEC_2::INPUT_DIM
            && SPEC_1::OUTPUT_DIM == SPEC_2::OUTPUT_DIM
            && SPEC_1::CONFIG::N_TOKENS == SPEC_2::CONFIG::N_TOKENS
            && SPEC_1::CONFIG::TOKEN_DIM == SPEC_2::CONFIG::TOKEN_DIM
            && SPEC_1::CONFIG::TOKEN_OFFSET == SPEC_2::CONFIG::TOKEN_OFFSET
            && SPEC_1::CONFIG::NUM_LATENTS == SPEC_2::CONFIG::NUM_LATENTS
            && SPEC_1::CONFIG::NUM_HEADS == SPEC_2::CONFIG::NUM_HEADS
            && SPEC_1::CONFIG::HEAD_DIM == SPEC_2::CONFIG::HEAD_DIM;

    template <typename LAYER_SPEC, typename INPUT_SPEC, typename OUTPUT_SPEC>
    constexpr bool check_input_output_f(){
        static_assert(INPUT_SPEC::COLS == LAYER_SPEC::INPUT_DIM);
        static_assert(INPUT_SPEC::ROWS == OUTPUT_SPEC::ROWS);
        static_assert(OUTPUT_SPEC::COLS == LAYER_SPEC::OUTPUT_DIM);
        return true;
    }
    template <typename LAYER_SPEC, typename INPUT_SPEC, typename OUTPUT_SPEC>
    constexpr bool check_input_output = check_input_output_f<LAYER_SPEC, INPUT_SPEC, OUTPUT_SPEC>();

    struct State{};
    namespace buffers{
        // Rows of the batch handled by one thread block in the CUDA kernels (operations_cuda.h).
        // Sizes the per-block partial sums of the parameter gradients below.
        template <typename T>
        constexpr int CUDA_ROWS_PER_BLOCK = sizeof(T) <= 4 ? 4 : 2;
        template <typename T_SPEC, bool T_DYNAMIC_ALLOCATION>
        struct Specification{
            using SPEC = T_SPEC;
            static constexpr bool DYNAMIC_ALLOCATION = T_DYNAMIC_ALLOCATION;
        };
        // Batch-level intermediates of the attention forward pass, laid out gemm-friendly:
        // tokens/k/v have one row per (batch row, token), attn/out_latents one row per (batch row, latent).
        // Only used by the BLAS paths — the generic path works on stack-allocated per-row intermediates.
        template <typename T_BUFFER_SPEC>
        struct Evaluation{
            using BUFFER_SPEC = T_BUFFER_SPEC;
            using SPEC = typename BUFFER_SPEC::SPEC;
            using CONFIG = typename SPEC::CONFIG;
            using T = typename SPEC::TYPE_POLICY::DEFAULT;
            using TI = typename SPEC::TI;
            static constexpr TI BATCH_SIZE = SPEC::INTERNAL_BATCH_SIZE;
            static constexpr bool DYNAMIC_ALLOCATION = BUFFER_SPEC::DYNAMIC_ALLOCATION;
            Matrix<matrix::Specification<T, TI, BATCH_SIZE * CONFIG::N_TOKENS, CONFIG::TOKEN_DIM, DYNAMIC_ALLOCATION>> tokens;
            Matrix<matrix::Specification<T, TI, BATCH_SIZE * CONFIG::N_TOKENS, CONFIG::MODEL_DIM, DYNAMIC_ALLOCATION>> k, v;
            Matrix<matrix::Specification<T, TI, BATCH_SIZE, CONFIG::NUM_LATENTS * CONFIG::NUM_HEADS * CONFIG::N_TOKENS, DYNAMIC_ALLOCATION>> probs;
            Matrix<matrix::Specification<T, TI, CONFIG::NUM_LATENTS, BATCH_SIZE * CONFIG::N_TOKENS, DYNAMIC_ALLOCATION>> logits; // per-head scratch, also holds d_logits in the backward pass
            Matrix<matrix::Specification<T, TI, BATCH_SIZE * CONFIG::NUM_LATENTS, CONFIG::MODEL_DIM, DYNAMIC_ALLOCATION>> attn;
            Matrix<matrix::Specification<T, TI, BATCH_SIZE * CONFIG::NUM_LATENTS, CONFIG::MODEL_DIM, DYNAMIC_ALLOCATION>> out_latents;
            // Folded parameters, used by the CUDA and the BLAS paths. With TOKEN_DIM << MODEL_DIM the key
            // projection folds into the latent queries and the value and output projections into
            // one matrix (the queries are parameters, not activations):
            //   fold_q[l*NUM_HEADS + h][f] = 1/sqrt(HEAD_DIM) * sum_{d in head h} latents[l][d] * w_k[d][f]
            //   fold_m[e][h*TOKEN_DIM + f] = sum_{d in head h} w_o[e][d] * w_v[d][f]
            // so logits = tokens @ fold_q^T and out = b_o + (probs @ tokens) @ fold_m^T.
            static constexpr TI FOLD_DIM = CONFIG::NUM_HEADS * CONFIG::TOKEN_DIM;
            Matrix<matrix::Specification<T, TI, CONFIG::NUM_LATENTS * CONFIG::NUM_HEADS, CONFIG::TOKEN_DIM, DYNAMIC_ALLOCATION>> fold_q;
            Matrix<matrix::Specification<T, TI, CONFIG::MODEL_DIM, FOLD_DIM, DYNAMIC_ALLOCATION>> fold_m;
            // BLAS path: pt[b][l*FOLD_DIM + h*TOKEN_DIM + f] = sum_j probs[b][l,h,j] tokens[b][j][f]
            Matrix<matrix::Specification<T, TI, BATCH_SIZE, CONFIG::NUM_LATENTS * FOLD_DIM, DYNAMIC_ALLOCATION>> fold_pt;
        };
        template <typename T_BUFFER_SPEC>
        struct Backward: Evaluation<T_BUFFER_SPEC>{
            using BUFFER_SPEC = T_BUFFER_SPEC;
            using SPEC = typename BUFFER_SPEC::SPEC;
            using CONFIG = typename SPEC::CONFIG;
            using T = typename SPEC::TYPE_POLICY::DEFAULT;
            using TI = typename SPEC::TI;
            static constexpr TI BATCH_SIZE = SPEC::INTERNAL_BATCH_SIZE;
            static constexpr bool DYNAMIC_ALLOCATION = BUFFER_SPEC::DYNAMIC_ALLOCATION;
            Matrix<matrix::Specification<T, TI, BATCH_SIZE * CONFIG::NUM_LATENTS, CONFIG::MODEL_DIM, DYNAMIC_ALLOCATION>> d_out_latents, d_attn;
            Matrix<matrix::Specification<T, TI, BATCH_SIZE * CONFIG::N_TOKENS, CONFIG::MODEL_DIM, DYNAMIC_ALLOCATION>> d_k, d_v;
            Matrix<matrix::Specification<T, TI, BATCH_SIZE * CONFIG::N_TOKENS, CONFIG::TOKEN_DIM, DYNAMIC_ALLOCATION>> d_tokens;
            // CUDA path: every parameter gradient follows from three batch sums, the gradient wrt
            // fold_m (MODEL_DIM x FOLD_DIM), wrt fold_q (NUM_LATENTS*NUM_HEADS x TOKEN_DIM) and wrt b_o.
            // Each thread block writes its partial sums into one row of fold_partials, a second
            // kernel reduces them into fold_reduced. No atomics are involved.
            static constexpr TI FOLD_DIM = CONFIG::NUM_HEADS * CONFIG::TOKEN_DIM;
            static constexpr TI FOLD_N_BLOCKS = (BATCH_SIZE + CUDA_ROWS_PER_BLOCK<T> - 1) / CUDA_ROWS_PER_BLOCK<T>;
            static constexpr TI FOLD_PARTIAL_DIM = CONFIG::MODEL_DIM * FOLD_DIM + CONFIG::NUM_LATENTS * CONFIG::NUM_HEADS * CONFIG::TOKEN_DIM + CONFIG::MODEL_DIM;
            Matrix<matrix::Specification<T, TI, FOLD_N_BLOCKS, FOLD_PARTIAL_DIM, DYNAMIC_ALLOCATION>> fold_partials;
            Matrix<matrix::Specification<T, TI, 1, FOLD_PARTIAL_DIM, DYNAMIC_ALLOCATION>> fold_reduced;
            // BLAS path: gradient wrt fold_pt (dM, dQ and db_o of the BLAS path go into fold_reduced)
            Matrix<matrix::Specification<T, TI, BATCH_SIZE, CONFIG::NUM_LATENTS * FOLD_DIM, DYNAMIC_ALLOCATION>> fold_dpt;
        };
    }

    template<typename T_SPEC>
    struct LayerForward {
        using SPEC = T_SPEC;
        using CONFIG = typename SPEC::CONFIG;
        using TYPE_POLICY = typename SPEC::TYPE_POLICY;
        using TI = typename SPEC::TI;
        static constexpr TI INPUT_DIM = SPEC::INPUT_DIM;
        static constexpr TI OUTPUT_DIM = SPEC::OUTPUT_DIM;
        static constexpr TI NUM_WEIGHTS = SPEC::NUM_WEIGHTS;
        static constexpr TI INTERNAL_BATCH_SIZE = SPEC::INTERNAL_BATCH_SIZE;
        using INPUT_SHAPE = typename SPEC::INPUT_SHAPE;
        template <typename NEW_INPUT_SHAPE>
        using OUTPUT_SHAPE_FACTORY = typename SPEC::template OUTPUT_SHAPE_FACTORY<NEW_INPUT_SHAPE>::SHAPE;
        using OUTPUT_SHAPE = typename SPEC::OUTPUT_SHAPE;

        // Learned latent queries
        using LATENTS_SHAPE = tensor::Shape<TI, CONFIG::NUM_LATENTS, CONFIG::MODEL_DIM>;
        using LATENTS_PARAMETER_SPEC = typename SPEC::PARAMETER_TYPE::template Specification<TYPE_POLICY, TI, LATENTS_SHAPE, typename SPEC::PARAMETER_GROUP, nn::parameters::categories::Weights, SPEC::DYNAMIC_ALLOCATION, SPEC::CONST>;
        typename SPEC::PARAMETER_TYPE::template Instance<LATENTS_PARAMETER_SPEC> latents;
        // Key projection (no bias: a bias shared by all keys cancels in the softmax)
        using W_K_SHAPE = tensor::Shape<TI, CONFIG::MODEL_DIM, CONFIG::TOKEN_DIM>;
        using W_K_PARAMETER_SPEC = typename SPEC::PARAMETER_TYPE::template Specification<TYPE_POLICY, TI, W_K_SHAPE, typename SPEC::PARAMETER_GROUP, nn::parameters::categories::Weights, SPEC::DYNAMIC_ALLOCATION, SPEC::CONST>;
        typename SPEC::PARAMETER_TYPE::template Instance<W_K_PARAMETER_SPEC> w_k;
        // Value projection (no bias: zero tokens contribute zero value)
        using W_V_SHAPE = tensor::Shape<TI, CONFIG::MODEL_DIM, CONFIG::TOKEN_DIM>;
        using W_V_PARAMETER_SPEC = typename SPEC::PARAMETER_TYPE::template Specification<TYPE_POLICY, TI, W_V_SHAPE, typename SPEC::PARAMETER_GROUP, nn::parameters::categories::Weights, SPEC::DYNAMIC_ALLOCATION, SPEC::CONST>;
        typename SPEC::PARAMETER_TYPE::template Instance<W_V_PARAMETER_SPEC> w_v;
        // Output projection
        using W_O_SHAPE = tensor::Shape<TI, CONFIG::MODEL_DIM, CONFIG::MODEL_DIM>;
        using W_O_PARAMETER_SPEC = typename SPEC::PARAMETER_TYPE::template Specification<TYPE_POLICY, TI, W_O_SHAPE, typename SPEC::PARAMETER_GROUP, nn::parameters::categories::Weights, SPEC::DYNAMIC_ALLOCATION, SPEC::CONST>;
        typename SPEC::PARAMETER_TYPE::template Instance<W_O_PARAMETER_SPEC> w_o;
        using B_O_SHAPE = tensor::Shape<TI, CONFIG::MODEL_DIM>;
        using B_O_PARAMETER_SPEC = typename SPEC::PARAMETER_TYPE::template Specification<TYPE_POLICY, TI, B_O_SHAPE, typename SPEC::PARAMETER_GROUP, nn::parameters::categories::Biases, SPEC::DYNAMIC_ALLOCATION, SPEC::CONST>;
        typename SPEC::PARAMETER_TYPE::template Instance<B_O_PARAMETER_SPEC> b_o;

        template<bool DYNAMIC_ALLOCATION=true>
        using Buffer = cross_attention::buffers::Evaluation<cross_attention::buffers::Specification<SPEC, DYNAMIC_ALLOCATION>>;
        template<bool DYNAMIC_ALLOCATION=true>
        using State = cross_attention::State;
    };
    template<typename SPEC>
    struct LayerBackward: public LayerForward<SPEC>{
        template<bool DYNAMIC_ALLOCATION=true>
        using Buffer = cross_attention::buffers::Backward<cross_attention::buffers::Specification<SPEC, DYNAMIC_ALLOCATION>>;
        // Caches the token block of the input during forward so that backward_input
        // (which does not receive the input) can recompute the attention internals
        using PARENT = LayerForward<SPEC>;
        using T = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Activation>;
        using TOKEN_CACHE_CONTAINER_SPEC = matrix::Specification<T, typename SPEC::TI, SPEC::INTERNAL_BATCH_SIZE, SPEC::CONFIG::N_TOKENS * SPEC::CONFIG::TOKEN_DIM, SPEC::DYNAMIC_ALLOCATION, matrix::layouts::DEFAULT<typename SPEC::TI>, SPEC::CONST>;
        using TOKEN_CACHE_CONTAINER_TYPE = Matrix<TOKEN_CACHE_CONTAINER_SPEC>;
        TOKEN_CACHE_CONTAINER_TYPE token_cache;
    };
    template<typename SPEC>
    struct LayerGradient: public LayerBackward<SPEC>{
        // Stores the output (required by the sequential model to feed the next layer during backward)
        using PARENT = LayerBackward<SPEC>;
        using T = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Activation>;
        using OUTPUT_CONTAINER_SPEC = matrix::Specification<T, typename SPEC::TI, SPEC::INTERNAL_BATCH_SIZE, SPEC::OUTPUT_DIM, SPEC::DYNAMIC_ALLOCATION, matrix::layouts::DEFAULT<typename SPEC::TI>, SPEC::CONST>;
        using OUTPUT_CONTAINER_TYPE = Matrix<OUTPUT_CONTAINER_SPEC>;
        OUTPUT_CONTAINER_TYPE output;
    };
    template<typename CONFIG, typename CAPABILITY, typename INPUT_SHAPE>
    using Layer =
        typename utils::typing::conditional_t<CAPABILITY::TAG == nn::LayerCapability::Forward,
            LayerForward<Specification<CONFIG, CAPABILITY, INPUT_SHAPE>>,
        typename utils::typing::conditional_t<CAPABILITY::TAG == nn::LayerCapability::Backward,
            LayerBackward<Specification<CONFIG, CAPABILITY, INPUT_SHAPE>>,
        typename utils::typing::conditional_t<CAPABILITY::TAG == nn::LayerCapability::Gradient,
            LayerGradient<Specification<CONFIG, CAPABILITY, INPUT_SHAPE>>, void>>>;

    template <typename CONFIG>
    struct BindConfiguration{
        template <typename CAPABILITY, typename INPUT_SHAPE>
        using Layer = nn::layers::cross_attention::Layer<CONFIG, CAPABILITY, INPUT_SHAPE>;
    };
}
RL_TOOLS_NAMESPACE_WRAPPER_END

#endif
