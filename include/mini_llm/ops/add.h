#pragma once
#include <mini_llm/ops/layer.h>

namespace ops
{
    Node *add(Node a, Node &b)
    {
        Node *res = alloc();
        res->node_type_ = NodeType::op_Add;
        res->srcs_.push_back(a);
        res->srcs_.push_back(b);
        return res;
    }
};