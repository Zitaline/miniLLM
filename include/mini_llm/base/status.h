#pragma once

#include <string>
#include <utility>
#include <spdlog/spdlog.h>

namespace base
{
    class NoCopyable
    {
    protected:
        NoCopyable() = default;             // 禁止外部构造
        NoCopyable(NoCopyable &&) = delete; // 禁止移动
        ~NoCopyable() = default;
        NoCopyable(const NoCopyable &) = delete; // 禁止拷贝构造
        NoCopyable &operator=(NoCopyable &&) = delete;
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
    inline const char *status_code_name(StatusCode code)
    {
        switch (code)
        {
        case StatusCode::mSuccess:
            return "Success";
        case StatusCode::mInvalidArgument:
            return "InvalidArgument";
        case StatusCode::mOutOfMemory:
            return "OutOfMemory";
        case StatusCode::mIOError:
            return "IOError";
        case StatusCode::mUnsupported:
            return "Unsupported";
        case StatusCode::mRuntimeError:
            return "RuntimeError";
        }
        return "Unknown";
    }
    class LOGGER
    {
    public:
        static void LOG(const Status &status)
        {
            switch (status.code())
            {
            case StatusCode::mSuccess:
                spdlog::info("[Status {}]: {}", status_code_name(status.code()), status.message());
                break;
            case StatusCode::mInvalidArgument:
            case StatusCode::mUnsupported:
                spdlog::warn("[Status {}]: {}", status_code_name(status.code()), status.message());
                break;
            case StatusCode::mOutOfMemory:
            case StatusCode::mIOError:
            case StatusCode::mRuntimeError:
                spdlog::error("[Status {}]: {}", status_code_name(status.code()), status.message());
                break;
            }
        }
    };
};