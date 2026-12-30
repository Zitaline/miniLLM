#pragma once
#include <cstdint>
#include <string>
#include <cstddef>

namespace base
{
    enum class DataType
    {
        mFloat32,
        mFloat16,
        mBFloat16,
        mInt8,
        mInt32,
        mUnknown
    };
    inline size_t data_type_sz(DataType dtype) // must inline
    {
        switch (dtype)
        {
        case DataType::mFloat32:
            return sizeof(float);
        case DataType::mFloat16:
            return sizeof(uint16_t); // IEEE 754 half
        case DataType::mBFloat16:
            return sizeof(uint16_t); // bfloat16
        case DataType::mInt8:
            return sizeof(int8_t);
        case DataType::mInt32:
            return sizeof(int32_t);
        case DataType::mUnknown:
        default:
            return 0;
        }
    }
};