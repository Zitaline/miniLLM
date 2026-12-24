#pragma once
#include <cstdint>
#include <string>
namespace mini_llm
{
    enum class DataType
    {
        mFloat32,
        mFloat16,
        mBFloat16,
        mInt8,
        mInt32
    };
    size_t data_type_sz(DataType dtype)
    {
        if (dtype == DataType::mFloat32)
        {
            return sizeof(float);
        }
        else if (dtype == DataType::mFloat16)
        {
            return 2;
        }
        else if (dtype == DataType::mBFloat16)
        {
            return 2;
        }
        else if (dtype == DataType::mInt8)
        {
            return 2;
        }
        else if (dtype == DataType::mInt32)
        {
            return 2;
        }
        else
        {
            return 0;
        }
    }
};