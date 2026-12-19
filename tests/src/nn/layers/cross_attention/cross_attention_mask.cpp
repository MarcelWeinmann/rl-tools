// Masking of all-zero (inactive) tokens, Configuration<..., MASK_ZERO_TOKENS = true> (see layer.h)
#undef RL_TOOLS_ENABLE_TRACY
#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_generic.h>
#include <rl_tools/nn/layers/cross_attention/operations_generic.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn/optimizers/adam/operations_generic.h>

namespace rlt = rl_tools;

#include <gtest/gtest.h>

using DEVICE_GENERIC = rlt::devices::DefaultCPU;
using DEVICE_BLAS = rlt::devices::DEVICE_FACTORY<>;
using TI = DEVICE_GENERIC::index_t;

template <typename T, TI N_TOKENS, TI TOKEN_DIM, TI TOKEN_OFFSET, TI NUM_LATENTS, TI NUM_HEADS, TI HEAD_DIM, TI SUFFIX_DIM, TI T_BATCH_SIZE, bool MASK>
struct Setup{
    using TYPE_POLICY = rlt::numeric_types::Policy<T>;
    using CONFIG = rlt::nn::layers::cross_attention::Configuration<TYPE_POLICY, TI, N_TOKENS, TOKEN_DIM, TOKEN_OFFSET, NUM_LATENTS, NUM_HEADS, HEAD_DIM, rlt::nn::parameters::groups::Input, MASK>;
    static constexpr TI INPUT_DIM = TOKEN_OFFSET + N_TOKENS * TOKEN_DIM + SUFFIX_DIM;
    static constexpr TI BATCH_SIZE = T_BATCH_SIZE;
    using INPUT_SHAPE = rlt::tensor::Shape<TI, BATCH_SIZE, INPUT_DIM>;
    using CAPABILITY = rlt::nn::capability::Gradient<rlt::nn::parameters::Adam>;
    using LAYER = rlt::nn::layers::cross_attention::Layer<CONFIG, CAPABILITY, INPUT_SHAPE>;
    using INPUT = rlt::Tensor<rlt::tensor::Specification<T, TI, typename LAYER::INPUT_SHAPE>>;
    using OUTPUT = rlt::Tensor<rlt::tensor::Specification<T, TI, typename LAYER::OUTPUT_SHAPE>>;
};

// Row r keeps r % (N_TOKENS + 1) active tokens and zeroes the others, so the batch covers every
// count from all slots empty to all slots taken. The active ones are spread over the slots
// (not only the first ones), as the opponent slots fill in distance order but empty out anywhere.
template <typename SETUP>
bool token_kept(TI row_i, TI token_i){
    constexpr TI N = SETUP::CONFIG::N_TOKENS;
    const TI n_active = row_i % (N + 1);
    return ((token_i + row_i) % N) < n_active;
}
template <typename SETUP, typename DEVICE, typename INPUT>
void zero_inactive_tokens(DEVICE& device, INPUT& input){
    using CONFIG = typename SETUP::CONFIG;
    for(TI row_i = 0; row_i < SETUP::BATCH_SIZE; row_i++){
        for(TI token_i = 0; token_i < CONFIG::N_TOKENS; token_i++){
            if(!token_kept<SETUP>(row_i, token_i)){
                for(TI feature_i = 0; feature_i < CONFIG::TOKEN_DIM; feature_i++){
                    rlt::set(device, input, 0, row_i, CONFIG::TOKEN_OFFSET + token_i * CONFIG::TOKEN_DIM + feature_i);
                }
            }
        }
    }
}
template <typename DEVICE, typename L1, typename L2>
void copy_parameters(DEVICE& device, L1& source, L2& target){
    // parameter shapes do not depend on N_TOKENS / TOKEN_OFFSET / the mask
    rlt::copy(device, device, source.latents.parameters, target.latents.parameters);
    rlt::copy(device, device, source.w_k.parameters, target.w_k.parameters);
    rlt::copy(device, device, source.w_v.parameters, target.w_v.parameters);
    rlt::copy(device, device, source.w_o.parameters, target.w_o.parameters);
    rlt::copy(device, device, source.b_o.parameters, target.b_o.parameters);
}

// With every token active the masked layer computes exactly (bit for bit) what the unmasked one does
template <typename DEVICE, typename T>
void mask_is_a_no_op_without_inactive_tokens(DEVICE& device){
    using S_OFF = Setup<T, 5, 8, 126, 4, 4, 32, 2, 32, false>;
    using S_ON  = Setup<T, 5, 8, 126, 4, 4, 32, 2, 32, true>;
    typename S_OFF::LAYER layer_off; typename S_ON::LAYER layer_on;
    typename S_OFF::LAYER::template Buffer<true> buffer_off; typename S_ON::LAYER::template Buffer<true> buffer_on;
    typename DEVICE::SPEC::RANDOM::ENGINE<> rng;
    rlt::malloc(device, rng); rlt::init(device, rng, 3);
    typename S_OFF::INPUT input, d_input_off, d_input_on;
    typename S_OFF::OUTPUT output_off, output_on, d_output;
    rlt::malloc(device, layer_off); rlt::malloc(device, layer_on); rlt::malloc(device, buffer_off); rlt::malloc(device, buffer_on);
    rlt::malloc(device, input); rlt::malloc(device, d_input_off); rlt::malloc(device, d_input_on);
    rlt::malloc(device, output_off); rlt::malloc(device, output_on); rlt::malloc(device, d_output);
    rlt::init_weights(device, layer_off, rng);
    copy_parameters(device, layer_off, layer_on);
    rlt::randn(device, input, rng);  // no exact zero tokens
    rlt::randn(device, d_output, rng);
    rlt::forward(device, layer_off, input, output_off, buffer_off, rng);
    rlt::forward(device, layer_on, input, output_on, buffer_on, rng);
    ASSERT_EQ(rlt::abs_diff(device, output_off, output_on), 0);
    rlt::zero_gradient(device, layer_off); rlt::zero_gradient(device, layer_on);
    rlt::backward_full(device, layer_off, input, d_output, d_input_off, buffer_off);
    rlt::backward_full(device, layer_on, input, d_output, d_input_on, buffer_on);
    ASSERT_EQ(rlt::abs_diff(device, d_input_off, d_input_on), 0);
    ASSERT_EQ(rlt::abs_diff(device, layer_off.latents.gradient, layer_on.latents.gradient), 0);
    ASSERT_EQ(rlt::abs_diff(device, layer_off.w_k.gradient, layer_on.w_k.gradient), 0);
    ASSERT_EQ(rlt::abs_diff(device, layer_off.w_v.gradient, layer_on.w_v.gradient), 0);
    ASSERT_EQ(rlt::abs_diff(device, layer_off.w_o.gradient, layer_on.w_o.gradient), 0);
    ASSERT_EQ(rlt::abs_diff(device, layer_off.b_o.gradient, layer_on.b_o.gradient), 0);
    rlt::free(device, layer_off); rlt::free(device, layer_on); rlt::free(device, buffer_off); rlt::free(device, buffer_on);
    rlt::free(device, input); rlt::free(device, d_input_off); rlt::free(device, d_input_on);
    rlt::free(device, output_off); rlt::free(device, output_on); rlt::free(device, d_output);
}
TEST(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_MASK, NO_OP_WITHOUT_INACTIVE_TOKENS_GENERIC){
    DEVICE_GENERIC device;
    mask_is_a_no_op_without_inactive_tokens<DEVICE_GENERIC, double>(device);
    mask_is_a_no_op_without_inactive_tokens<DEVICE_GENERIC, float>(device);
}
TEST(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_MASK, NO_OP_WITHOUT_INACTIVE_TOKENS_BLAS){
    DEVICE_BLAS device;
    mask_is_a_no_op_without_inactive_tokens<DEVICE_BLAS, double>(device);
    mask_is_a_no_op_without_inactive_tokens<DEVICE_BLAS, float>(device);
}

// The encoding of a scene does not depend on the number or the position of the empty slots: one
// layer with 5 slots of which only some are taken gives the same latents as one layer whose only
// slots are the taken ones
template <typename DEVICE>
void independent_of_empty_slots(DEVICE& device){
    using T = double;
    // 16 rows x 5 x 8 token elements: above BLAS_DISPATCH_MIN_ELEMENTS, so the BLAS device runs the BLAS path
    constexpr TI BATCH_SIZE = 16;
    using S5 = Setup<T, 5, 8, 3, 4, 4, 8, 2, BATCH_SIZE, true>;
    using S2 = Setup<T, 2, 8, 3, 4, 4, 8, 2, BATCH_SIZE, true>;
    using CONFIG = typename S5::CONFIG;
    typename S5::LAYER layer5; typename S2::LAYER layer2;
    typename S5::LAYER::template Buffer<true> buffer5; typename S2::LAYER::template Buffer<true> buffer2;
    typename DEVICE::SPEC::RANDOM::ENGINE<> rng;
    rlt::malloc(device, rng); rlt::init(device, rng, 4);
    typename S5::INPUT input5; typename S5::OUTPUT output5;
    typename S2::INPUT input2; typename S2::OUTPUT output2;
    rlt::malloc(device, layer5); rlt::malloc(device, layer2); rlt::malloc(device, buffer5); rlt::malloc(device, buffer2);
    rlt::malloc(device, input5); rlt::malloc(device, output5); rlt::malloc(device, input2); rlt::malloc(device, output2);
    rlt::init_weights(device, layer5, rng);
    copy_parameters(device, layer5, layer2);
    rlt::randn(device, input2, rng);
    for(TI slot_a = 0; slot_a < CONFIG::N_TOKENS; slot_a++){
        for(TI slot_b = 0; slot_b < CONFIG::N_TOKENS; slot_b++){
            if(slot_a == slot_b) continue;
            rlt::set_all(device, input5, 0);
            for(TI row_i = 0; row_i < BATCH_SIZE; row_i++){
                for(TI feature_i = 0; feature_i < CONFIG::TOKEN_OFFSET; feature_i++){
                    rlt::set(device, input5, rlt::get(device, input2, row_i, feature_i), row_i, feature_i);
                }
                for(TI feature_i = 0; feature_i < CONFIG::TOKEN_DIM; feature_i++){
                    rlt::set(device, input5, rlt::get(device, input2, row_i, CONFIG::TOKEN_OFFSET + feature_i), row_i, CONFIG::TOKEN_OFFSET + slot_a * CONFIG::TOKEN_DIM + feature_i);
                    rlt::set(device, input5, rlt::get(device, input2, row_i, CONFIG::TOKEN_OFFSET + CONFIG::TOKEN_DIM + feature_i), row_i, CONFIG::TOKEN_OFFSET + slot_b * CONFIG::TOKEN_DIM + feature_i);
                }
            }
            rlt::evaluate(device, static_cast<const rlt::nn::layers::cross_attention::LayerForward<typename S5::LAYER::SPEC>&>(layer5), input5, output5, buffer5, rng);
            rlt::evaluate(device, static_cast<const rlt::nn::layers::cross_attention::LayerForward<typename S2::LAYER::SPEC>&>(layer2), input2, output2, buffer2, rng);
            T max_diff = 0;
            for(TI row_i = 0; row_i < BATCH_SIZE; row_i++){
                for(TI dim_i = 0; dim_i < CONFIG::ENCODING_DIM; dim_i++){
                    max_diff = rlt::math::max(device.math, max_diff, rlt::math::abs(device.math, rlt::get(device, output5, row_i, CONFIG::TOKEN_OFFSET + dim_i) - rlt::get(device, output2, row_i, CONFIG::TOKEN_OFFSET + dim_i)));
                }
            }
            ASSERT_LT(max_diff, 1e-12) << "slots " << slot_a << ", " << slot_b;
        }
    }
    rlt::free(device, layer5); rlt::free(device, layer2); rlt::free(device, buffer5); rlt::free(device, buffer2);
    rlt::free(device, input5); rlt::free(device, output5); rlt::free(device, input2); rlt::free(device, output2);
}
TEST(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_MASK, INDEPENDENT_OF_EMPTY_SLOTS_GENERIC){
    DEVICE_GENERIC device;
    independent_of_empty_slots(device);
}
TEST(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_MASK, INDEPENDENT_OF_EMPTY_SLOTS_BLAS){
    DEVICE_BLAS device;
    independent_of_empty_slots(device);
}

// Finite differences on a batch with 0..N active tokens per row. A feature of an inactive token
// is not perturbed (that would switch the token on, the function is discontinuous there); its
// gradient has to be exactly 0. Rows without any active token give latents = b_o.
template <typename DEVICE>
void gradient_check_masked(DEVICE& device, double threshold){
    using T = double;
    // 18 rows x 5 x 8 token elements: above BLAS_DISPATCH_MIN_ELEMENTS, so the BLAS device runs the BLAS path
    using SETUP = Setup<T, 5, 8, 4, 2, 2, 4, 2, 18, true>;
    using LAYER = typename SETUP::LAYER;
    using CONFIG = typename SETUP::CONFIG;
    LAYER layer;
    typename LAYER::template Buffer<true> buffer;
    typename DEVICE::SPEC::RANDOM::ENGINE<> rng;
    rlt::malloc(device, rng); rlt::init(device, rng, 5);
    typename SETUP::INPUT input, d_input;
    typename SETUP::OUTPUT output, loss_weights;
    rlt::malloc(device, layer); rlt::malloc(device, buffer);
    rlt::malloc(device, input); rlt::malloc(device, d_input); rlt::malloc(device, output); rlt::malloc(device, loss_weights);
    rlt::init_weights(device, layer, rng);
    rlt::randn(device, input, rng);
    zero_inactive_tokens<SETUP>(device, input);
    rlt::randn(device, loss_weights, rng);
    constexpr TI BATCH_SIZE = SETUP::BATCH_SIZE;
    auto loss = [&](){
        rlt::evaluate(device, static_cast<const rlt::nn::layers::cross_attention::LayerForward<typename LAYER::SPEC>&>(layer), input, output, buffer, rng);
        T acc = 0;
        for(TI row_i = 0; row_i < BATCH_SIZE; row_i++){
            for(TI col_i = 0; col_i < LAYER::OUTPUT_DIM; col_i++){
                acc += rlt::get(device, loss_weights, row_i, col_i) * rlt::get(device, output, row_i, col_i);
            }
        }
        return acc;
    };
    // all-empty rows: latents = b_o
    loss();
    for(TI row_i = 0; row_i < BATCH_SIZE; row_i += CONFIG::N_TOKENS + 1){
        for(TI latent_i = 0; latent_i < CONFIG::NUM_LATENTS; latent_i++){
            for(TI dim_i = 0; dim_i < CONFIG::MODEL_DIM; dim_i++){
                ASSERT_EQ(rlt::get(device, output, row_i, CONFIG::TOKEN_OFFSET + latent_i * CONFIG::MODEL_DIM + dim_i), rlt::get(device, layer.b_o.parameters, dim_i));
            }
        }
    }
    rlt::zero_gradient(device, layer);
    rlt::backward_full(device, layer, input, loss_weights, d_input, buffer);
    ASSERT_FALSE(rlt::is_nan(device, layer));
    const T eps = 1e-6;
    T max_rel_error = 0;
    auto fd_check = [&](auto get_value, auto set_value, T analytic){
        const T original = get_value();
        set_value(original + eps); const T loss_plus = loss();
        set_value(original - eps); const T loss_minus = loss();
        set_value(original);
        const T fd = (loss_plus - loss_minus) / (2 * eps);
        max_rel_error = rlt::math::max(device.math, max_rel_error, rlt::math::abs(device.math, fd - analytic) / rlt::math::max(device.math, (T)1, rlt::math::abs(device.math, fd)));
    };
    for(TI row_i = 0; row_i < BATCH_SIZE; row_i++){
        for(TI col_i = 0; col_i < SETUP::INPUT_DIM; col_i++){
            const bool in_tokens = col_i >= CONFIG::TOKEN_OFFSET && col_i < CONFIG::TOKEN_OFFSET + CONFIG::N_TOKENS * CONFIG::TOKEN_DIM;
            if(in_tokens && !token_kept<SETUP>(row_i, (col_i - CONFIG::TOKEN_OFFSET) / CONFIG::TOKEN_DIM)){
                ASSERT_EQ(rlt::get(device, d_input, row_i, col_i), 0) << "inactive token feature row " << row_i << " col " << col_i;
                continue;
            }
            fd_check([&](){ return rlt::get(device, input, row_i, col_i); }, [&](T v){ rlt::set(device, input, v, row_i, col_i); }, rlt::get(device, d_input, row_i, col_i));
        }
    }
    auto check_param_2d = [&](auto& parameter, TI rows, TI cols){
        for(TI row_i = 0; row_i < rows; row_i++){
            for(TI col_i = 0; col_i < cols; col_i++){
                fd_check([&](){ return rlt::get(device, parameter.parameters, row_i, col_i); }, [&](T v){ rlt::set(device, parameter.parameters, v, row_i, col_i); }, rlt::get(device, parameter.gradient, row_i, col_i));
            }
        }
    };
    check_param_2d(layer.latents, CONFIG::NUM_LATENTS, CONFIG::MODEL_DIM);
    check_param_2d(layer.w_k, CONFIG::MODEL_DIM, CONFIG::TOKEN_DIM);
    check_param_2d(layer.w_v, CONFIG::MODEL_DIM, CONFIG::TOKEN_DIM);
    check_param_2d(layer.w_o, CONFIG::MODEL_DIM, CONFIG::MODEL_DIM);
    for(TI dim_i = 0; dim_i < CONFIG::MODEL_DIM; dim_i++){
        fd_check([&](){ return rlt::get(device, layer.b_o.parameters, dim_i); }, [&](T v){ rlt::set(device, layer.b_o.parameters, v, dim_i); }, rlt::get(device, layer.b_o.gradient, dim_i));
    }
    std::cout << "masked gradient check max relative error: " << max_rel_error << std::endl;
    ASSERT_LT(max_rel_error, threshold);
    rlt::free(device, layer); rlt::free(device, buffer);
    rlt::free(device, input); rlt::free(device, d_input); rlt::free(device, output); rlt::free(device, loss_weights);
}
TEST(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_MASK, GRADIENT_CHECK_GENERIC){
    DEVICE_GENERIC device;
    gradient_check_masked(device, 1e-6);
}
TEST(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_MASK, GRADIENT_CHECK_BLAS){
    DEVICE_BLAS device;
    gradient_check_masked(device, 1e-6);
}

// Generic and BLAS agree on batches with inactive tokens, in the training configuration of tam_sophy
template <typename T>
void masked_equivalence(T threshold){
    using SETUP = Setup<T, 5, 8, 126, 4, 4, 32, 2, 64, true>;
    using LAYER = typename SETUP::LAYER;
    DEVICE_GENERIC device_generic; DEVICE_BLAS device_blas;
    LAYER layer_generic, layer_blas;
    typename LAYER::template Buffer<true> buffer;
    DEVICE_GENERIC::SPEC::RANDOM::ENGINE<> rng;
    rlt::malloc(device_generic, rng); rlt::init(device_generic, rng, 6);
    typename SETUP::INPUT input, d_input_generic, d_input_blas;
    typename SETUP::OUTPUT output_generic, output_blas, d_output;
    rlt::malloc(device_generic, layer_generic); rlt::malloc(device_generic, layer_blas); rlt::malloc(device_generic, buffer);
    rlt::malloc(device_generic, input); rlt::malloc(device_generic, d_input_generic); rlt::malloc(device_generic, d_input_blas);
    rlt::malloc(device_generic, output_generic); rlt::malloc(device_generic, output_blas); rlt::malloc(device_generic, d_output);
    rlt::init_weights(device_generic, layer_generic, rng);
    rlt::copy(device_generic, device_blas, layer_generic, layer_blas);
    rlt::randn(device_generic, input, rng);
    zero_inactive_tokens<SETUP>(device_generic, input);
    rlt::randn(device_generic, d_output, rng);
    rlt::forward(device_generic, layer_generic, input, output_generic, buffer, rng);
    rlt::forward(device_blas, layer_blas, input, output_blas, buffer, rng);
    ASSERT_LT(rlt::abs_diff(device_generic, output_generic, output_blas) / decltype(output_generic)::SPEC::SIZE, threshold);
    rlt::zero_gradient(device_generic, layer_generic); rlt::zero_gradient(device_blas, layer_blas);
    rlt::backward_full(device_generic, layer_generic, input, d_output, d_input_generic, buffer);
    rlt::backward_full(device_blas, layer_blas, input, d_output, d_input_blas, buffer);
    ASSERT_LT(rlt::abs_diff(device_generic, d_input_generic, d_input_blas) / decltype(d_input_generic)::SPEC::SIZE, threshold);
    ASSERT_LT(rlt::abs_diff(device_generic, layer_generic.latents.gradient, layer_blas.latents.gradient) / (4 * 128), threshold);
    ASSERT_LT(rlt::abs_diff(device_generic, layer_generic.w_k.gradient, layer_blas.w_k.gradient) / (128 * 8), threshold);
    ASSERT_LT(rlt::abs_diff(device_generic, layer_generic.w_v.gradient, layer_blas.w_v.gradient) / (128 * 8), threshold);
    ASSERT_LT(rlt::abs_diff(device_generic, layer_generic.w_o.gradient, layer_blas.w_o.gradient) / (128 * 128), threshold);
    ASSERT_LT(rlt::abs_diff(device_generic, layer_generic.b_o.gradient, layer_blas.b_o.gradient) / 128, threshold);
    // backward_input recomputes the attention from the token cache
    rlt::set_all(device_generic, d_input_generic, 0); rlt::set_all(device_generic, d_input_blas, 0);
    rlt::backward_input(device_generic, static_cast<const rlt::nn::layers::cross_attention::LayerBackward<typename LAYER::SPEC>&>(layer_generic), d_output, d_input_generic, buffer);
    rlt::backward_input(device_blas, static_cast<const rlt::nn::layers::cross_attention::LayerBackward<typename LAYER::SPEC>&>(layer_blas), d_output, d_input_blas, buffer);
    ASSERT_LT(rlt::abs_diff(device_generic, d_input_generic, d_input_blas) / decltype(d_input_generic)::SPEC::SIZE, threshold);
    rlt::free(device_generic, layer_generic); rlt::free(device_generic, layer_blas); rlt::free(device_generic, buffer);
    rlt::free(device_generic, input); rlt::free(device_generic, d_input_generic); rlt::free(device_generic, d_input_blas);
    rlt::free(device_generic, output_generic); rlt::free(device_generic, output_blas); rlt::free(device_generic, d_output);
}
TEST(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_MASK, EQUIVALENCE_DOUBLE){ masked_equivalence<double>(1e-10); }
TEST(RL_TOOLS_NN_LAYERS_CROSS_ATTENTION_MASK, EQUIVALENCE_FLOAT){ masked_equivalence<float>(1e-4); }
