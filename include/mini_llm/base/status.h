#pragma once

#include <string>

namespace mini_llm
{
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
};