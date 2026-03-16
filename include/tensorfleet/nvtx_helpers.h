#pragma once

#include <nvToolsExt.h>

#include <string>

namespace tensorfleet {

class NvtxRange {
public:
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    explicit NvtxRange(const std::string& name) { nvtxRangePushA(name.c_str()); }
    ~NvtxRange() { nvtxRangePop(); }

    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace tensorfleet

#define TF_NVTX_RANGE(name) ::tensorfleet::NvtxRange _tf_nvtx_scope_##__LINE__(name)
