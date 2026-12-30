#pragma once
#include <memory/allocator.h>

namespace base
{
    enum class DeviceType
    {
        mCPU,
        mCUDA,
        mUnknown
    };
    class Device : NoCopyable
    {
    public:
        static Device &device(DeviceType device_type)
        {
            static Device device(device_type);
            return device;
        }

        static DeviceType deviceType_;
        static std::shared_ptr<memory::Allocator> allocator_;

    private:
        Device(DeviceType device_type)
        {
            deviceType_ = device_type;
            switch (device_type)
            {
            case DeviceType::mCPU:
                allocator_ = memory::BaseCPUAllocatorFactory().get_instance();
                break;
            case DeviceType::mCUDA:
                allocator_ = memory::BaseCUDAAllocatorFactory().get_instance();
                break;
            case DeviceType::mUnknown:
            default:
                break;
            }
        }
        ~Device()
        {
            allocator_->~Allocator();
            deviceType_ = DeviceType::mUnknown;
        }
    };

};
extern base::Device *g_cpuDevice = &base::Device::device(base::DeviceType::mCPU);
extern base::Device *g_cudaDevice = &base::Device::device(base::DeviceType::mCUDA);