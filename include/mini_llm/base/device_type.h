#pragma once

namespace base
{
    enum class DeviceType
    {
        mCPU,
        mCUDA,
        mUnknown
    };
    class Device
    {
    public:
        static Device &device(DeviceType device_type)
        {
            static Device cpu_device(DeviceType::mCPU);
            static Device cuda_device(DeviceType::mCUDA);
            static Device unknown_device(DeviceType::mUnknown);
            switch (device_type)
            {
            case DeviceType::mCPU:
                return cpu_device;
            case DeviceType::mCUDA:
                return cuda_device;
            case DeviceType::mUnknown:
            default:
                return unknown_device;
            }
        }

        DeviceType type() const { return device_type_; }
        bool operator==(const Device &other) const { return this == &other; }
        bool operator!=(const Device &other) const { return this != &other; }

    private:
        explicit Device(DeviceType device_type) : device_type_(device_type) {}
        DeviceType device_type_ = DeviceType::mUnknown;
    };

};
extern base::Device *g_cpuDevice;
extern base::Device *g_cudaDevice;