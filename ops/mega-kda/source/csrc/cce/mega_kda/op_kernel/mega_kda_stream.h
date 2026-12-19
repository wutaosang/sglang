#pragma once

#include <cstdint>
#include <acl/acl.h>
#include <ATen/Tensor.h>

extern "C" {
aclrtStream megakda_get_npu_stream_for_device(int32_t dev_id);
int32_t megakda_get_effective_ai_cores(int32_t dev_id, aclrtStream stream);
}

namespace megakda {
int64_t get_tensor_npu_format(const at::Tensor& t);
void record_tensor_on_current_stream(const at::Tensor& t, int32_t dev_id);
}  // namespace megakda
