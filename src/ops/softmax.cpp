#include <string>
#include <vector>

namespace mini_llm
{
    enum class LayerType : uint8_t
    {
        mLayerUnknown,
        mLayerLinear,
        mLayerEncode,
        mLayerEmbedding,
        mLayerRMSNorm,
        mLayerMatmul,
        mLayerRoPE,
        mLayerMHA,
        mLayerSoftmax,
        mLayerAdd,
        mLayerSwiGLU,
        mLayerFlashAttn
    };
    class BaseLayer
    {
    protected:
        std::string layer_name_;
        LayerType layer_type_ = LayerType::mLayerUnknown;
    };
};