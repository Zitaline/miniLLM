#pragma once
#include <cstddef>
namespace mini_llm
{
    enum class DataType
    {
        mFloat32,
        mFloat32,
        mBFloat16,
        mInt8,
        mInt32
    };
    size_t data_type_sz(DataType dtype);
};