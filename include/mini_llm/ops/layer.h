#pragma once

#include <base/status.h>
#include <base/data_type.h>
#include <buffer.h>
#include <vector>
#include <memory>
#include <string>
#include <tensor/tensor.h>

namespace ops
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
        std::vector<std::shared_ptr<BaseLayer>> srcs_;
        std::vector<tensor::Tensor> tensors_;
    };
};