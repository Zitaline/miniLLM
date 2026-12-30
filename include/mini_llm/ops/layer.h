#pragma once

#include <mini_llm/base/status.h>
#include <mini_llm/base/data_type.h>
#include <mini_llm/tensor/tensor.h>
#include <mini_llm/memory/buffer.h>
#include <vector>
#include <memory>
#include <string>

namespace ops
{
    enum class NodeType : uint8_t
    {
        op_None, // 输入或权重
        op_Linear,
        op_Encode,
        op_Embedding,
        op_RMSNorm,
        op_Matmul,
        op_RoPE,
        op_MHA,
        op_Softmax,
        op_Add,
        op_SwiGLU,
        op_FlashAttn,
        op_QuantInt8,
        op_Unknown,
    };
    enum class Cgraph_eval_order
    {
    };
    class Node
    {
    public:
        Node(std::string layer_name, NodeType node_type, std::vector<Node> srcs)
            : layer_name_(layer_name), node_type_(node_type), srcs_(srcs) {}
        Node(std::string layer_name, NodeType node_type, std::vector<Node> srcs, tensor::Tensor &tensor)
            : layer_name_(layer_name), node_type_(node_type), srcs_(srcs), tensor_(tensor) {}

        std::string layer_name() const { return layer_name_; }
        NodeType node_type() const { return node_type_; }
        std::vector<Node> srcs() const { return srcs_; }
        tensor::Tensor tensor() const { return tensor_; }

    protected:
        std::string layer_name_;
        NodeType node_type_ = NodeType::op_None;
        std::vector<Node> srcs_;
        tensor::Tensor tensor_;
    };
    class mHashSet
    {
    public:
        size_t size;
        uint32_t *used;
        std::vector<Node> nodes;
    };
    class ComputeGraph
    {
        base::Status build_forward_expand();

    private:
        int size; // max number of nodes/leafs/grads/grad_accs
        int n_nodes;
        int n_leafs;
        mHashSet visited_hash_set_;
        Cgraph_eval_order order_;
        std::vector<Node> nodes;
        std::vector<Node> leafs;
        std::vector<Node> grads;
        std::vector<Node> grads_accs;
    };
};