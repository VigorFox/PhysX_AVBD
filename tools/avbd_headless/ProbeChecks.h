#pragma once
#include "PxPhysicsAPI.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace physx;
struct Errors : PxErrorCallback
{
    std::atomic<unsigned> count{0};
    void reportError(PxErrorCode::Enum code, const char* msg, const char* file, int line) override
    {
        if(code != PxErrorCode::eDEBUG_INFO && count.fetch_add(1) == 0)
            std::fprintf(stderr, "%s(%d) %s\n", file, line, msg);
    }
};

inline void require(bool ok, const char* message)
{
    if(!ok) throw std::runtime_error(message);
}
