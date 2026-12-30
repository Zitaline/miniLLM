#pragma once

#include <string>
#include <spdlog/spdlog.h>

namespace base
{
    class NoCopyable
    {
    protected:
        NoCopyable() = default; // 禁止外部构造

        // 禁止移动
        NoCopyable(NoCopyable &&) = delete;

        ~NoCopyable() = default;

        NoCopyable(const NoCopyable &) = delete; // 禁止拷贝构造

        NoCopyable &operator=(const NoCopyable &) = delete; // 禁止赋值
    };
    enum class StatusCode
    {
        mSuccess = 0,
        mInvalidArgument,
        mOutOfMemory,
        mIOError,
        mUnsupported,
        mRuntimeError
    };
    class Status
    {
    public:
        Status(StatusCode code, std::string message = "") : code_(code), message_(std::move(message)) {}
        bool ok() const
        {
            return code_ == StatusCode::mSuccess;
        }
        StatusCode code() const { return code_; }
        const std::string &message() const { return message_; }

    private:
        StatusCode code_;
        std::string message_;
    };
    class LOGGER
    {
        static void LOG(Status &status)
        {
            spdlog::set_pattern("%^[%Y-%m-%d %H:%M:%S.%e] [%l] [%s:%#] %v%$");
            switch (status.code())
            {
            case StatusCode::mSuccess:
                spdlog::info("[Status {}]: {}", status.code(), status.message());
                break;
            case StatusCode::mInvalidArgument:
            case StatusCode::mUnsupported:
                spdlog::warn("[Status {}]: {}", status.code(), status.message());
                break;
            case StatusCode::mOutOfMemory:
            case StatusCode::mIOError:
            case StatusCode::mRuntimeError:
                spdlog::error("[Status {}]: {}", status.code(), status.message());
                break;
            }
        }
    };
};