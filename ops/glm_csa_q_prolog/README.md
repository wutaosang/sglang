# glm_csa_q_prolog

GLM-CSA Q 路径融合算子。将两次 MXFP8 量化、两次量化 GEMM、中间 RMSNorm 和逐头 UnitRmsNorm 合并为一个 Ascend C/CCE `__global__ __mix__(1,2)` Kernel，返回 `q` 和 `q_lora`。本目录为已有 v4.1 验证材料的源码基线。

## 目录

```text
include/          Kernel 公共常量、同步、量化、GEMM 与主编排
src/              Launch 路由与独立直调测试/Benchmark 主程序
op_extension/     C++17 PyTorch 扩展和 TORCH_LIBRARY 注册
sglang_patch/     Python/SGLang 接口及历史测试
benchmarks/qpath/ 三实现精度、性能与 Profiling 脚本
CMakeLists.txt   独立可执行程序及 PyTorch .so 构建
build_and_run.sh 独立构建与运行入口
```

## 实现与接口

- D=512 路径通过 L0C→UB 消除 `q_raw` 跨 Kernel GM 往返；其他中间 Tensor 仍存在。
- 默认直接在当前 NPU Stream Launch；NPUGraph 使用调用方持久 Workspace。
- 行流水实现保留但默认关闭；v4.2 未验证变体不在此目录。
- 接口：`torch.ops.cce.glm_csa_q_prolog`，参数与默认值见 `op_extension/register.cpp`。
- 典型 Shape：`x [T,7168]` BF16、`R=1536`、`D=512`、`H=16/128`；K_a/R 须为 64 的倍数。

## 构建环境

历史验证环境记录为 Ascend 950DT / Ascend950DT_9582（`dav-3510`），CANN 9.3.0 或 9.3.0-beta.1，具体以各实验为准。其他设备或 CANN 版本不能直接视为兼容。

独立直调构建：

```bash
cd operators/glm_csa_q_prolog
source /usr/local/Ascend/cann-9.3.0/set_env.sh  # 按实际安装路径与版本调整
cmake -S . -B build -DCMAKE_ASC_ARCHITECTURES=dav-3510 -DBUILD_TORCH_SO=OFF
cmake --build build -j"$(nproc)" --target glm_csa_q_prolog
```

也可使用 `build_and_run.sh`。PyTorch `.so` 构建需 `BUILD_TORCH_SO=ON`，并提供兼容的 PyTorch、torch_npu、CANN 与编译环境。仓库不包含二进制 `.so`。

## 正确性与精度

独立程序包含 CPU FP64/OCP-MXFP8 Reference 和当前源码的 15 个用例：

```bash
./build/glm_csa_q_prolog --device 0 --no-bench
```

覆盖空输入、decode/prefill、尾块、行流水、D=256 fallback 和 H=128 部署形状。现有判据为 cosine≥0.999、L2 相对误差≤0.02。

历史 2026-12-12 的 目标机器记录中，15 个用例通过；这属于历史证据，不是本分支在新环境的复测结论。

### 已知测试接口问题

`tests/sglang/test_sglang_q_prolog_cce.py` 调用 `qprolog_ops.q_prolog_cce` 与 `load_q_prolog_cce_library`，而当前 `sglang_patch/glm_csa_q_prolog_ops.py` 未定义这两个公开名称。保留原测试以记录该版本错位，**不能将其视为当前可直接运行的接口验证入口**。使用前必须核对配套版本并补充 SGLang/NPUGraph 验证。

## Benchmark 与 Profiling

独立直调：

```bash
./build/glm_csa_q_prolog --device 0 --bench-t 1,8,12,192,6832,13648
```

三实现脚本位于 `benchmarks/qpath/`：

- `qpath_accuracy_105_20261212.py`
- `qpath_benchmark_105_20261212.py`
- `qpath_profile_driver_20261212.py`

这些脚本保留历史实验配置，依赖 `/root/work`、大融合 `.so`、外部 `pre_compress_unit_norm` 和其 `.so`，以及兼容的 torch/torch_npu。并非 clone 后即可在所有环境直接执行；使用前需准备依赖并核对路径。

历史主实验为 2026-12-12 在 host 上进行的 NPUGraph replay，15 批×20 replay。9 个已测 Shape 的大融合 P50 均优于对应 eager 和 5+7 基线；这些数字不与独立 launcher 或其他机器的数据混合。

## 文档

- `docs/verification.md`：历史验证范围、性能摘要和证据边界。
- `docs/verification_report_20261212.md`：2026-12-12 主实验原始报告，保留原内容。

大体量原始 Profiling、历史迁移审计和 AI workspace 不进入本仓库；研发证据保存在 OperatorLab 对应算子项目中。
