#pragma once

namespace mini_llm
{
    enum class DeviceType
    {
        mCPU,
        mCUDA
    };
    struct Device
    {
        /* data */
        DeviceType deviceType;
        int deviceId;
    };

};