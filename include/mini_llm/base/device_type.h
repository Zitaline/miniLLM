#pragma once

namespace base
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