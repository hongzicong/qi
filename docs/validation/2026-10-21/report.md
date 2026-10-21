# Qi v2 验证报告 — 2026-10-21

用户已授权恢复验证。本轮完成回归、打包、三模型单样本推理和部分精度/复用组合验证，
修复发现的问题。没有执行机器人动作、模拟器闭环或正式性能基准。

## 环境与资源

- 使用物理 GPU 2/3；CUDA 返回 capability `(9, 0)`，按 H200/SM90 路由。
  NVML 显示的 `NVIDIA L20X` 未用于架构判断。
- 主环境 Python 3.11、PyTorch 2.10.0+cu130、NumPy 1.26.4；Cosmos 隔离环境 Python 3.13、NumPy 2.2.6。
- 所有模型均使用本地资产，验证进程设置 `HF_HUB_OFFLINE=1`；没有额外下载模型。
- GPU 0/1 原有 VLLM PID 978211/978212 未调整。结束时 GPU 2/3 显存占用回到 0 MiB，见
  [GPU 状态](final-gpu.csv) 和 [进程清单](final-processes.csv)。

## 回归与安装

JUnit 按 `classname + name` 去重后覆盖 **105 个不同用例，全部通过，无跳过**，详见
[test-summary.json](test-summary.json)。不同批次有重叠，不能把各次 passed 相加。

- 初始 v2 + contracts：92 passed，包含 12 个低位宽 GPU 用例和 4 个 tensor execution 模式；
  14 个 PyTorch `jit.script_method` deprecation warnings。
- 旧 FastWAM adapter：2 passed。
- 修复后 CPU 汇总：88 passed；之后新增的进程组清理用例及配置/IPC 修改完成定向复测。
- 实际 NumPy 1.26.4 ↔ 2.2.6 子进程数组往返通过，见 [cross-numpy.json](cross-numpy.json)。
- 主包和 native 源码分别通过 Python 3.11/3.13 compileall；1,381 个 vendor 文件哈希匹配。
- 最终 wheel 全量来源文件逐项核验通过，包含许可证、锁文件、提示模板、URDF/XML 和辅助脚本。
  隔离安装及基础导入通过，基础能力查询不导入 torch，见 [complete-package.json](complete-package.json)。
- 安装后的 Edge/Nano 服务 ABI 已分别在隔离子进程导入成功。最终增加的资源文件只扩展包内容。
- wheel 位于 `dist/validation-20261021/qi-0.1.0-py3-none-any.whl`；没有编译可选 CUTLASS C++ 扩展。

## 完整权重单样本检查

所有组合均经过 `Engine.load → prepare → session.infer → close`，输出尺寸正确且值有限。
除最初 FastWAM BF16 baseline 外，其余组合还执行 reset 后同 seed 重跑，最大绝对差均为 0。

| 组合 | 输出形状 | reset 重跑最大绝对差 | 证据 |
|---|---|---|---|
| FastWAM BF16 none | [32, 7] | 未重复 | [fastwam.json](fastwam.json) |
| FastWAM BF16 Sparse-WAM | [32, 7] | 0.0 | [fastwam-bf16-sparse_wam.json](fastwam-bf16-sparse_wam.json) |
| FastWAM INT4 none | [32, 7] | 0.0 | [fastwam-int4-none.json](fastwam-int4-none.json) |
| FastWAM INT8 none | [32, 7] | 0.0 | [fastwam-int8-none.json](fastwam-int8-none.json) |
| FastWAM FP8 none | [32, 7] | 0.0 | [fastwam-fp8-none.json](fastwam-fp8-none.json) |
| FastWAM INT4 Sparse-WAM | [32, 7] | 0.0 | [fastwam-int4-sparse_wam.json](fastwam-int4-sparse_wam.json) |
| Edge BF16 none | [32, 8] | 0.0 | [edge-none.json](edge-none.json) |
| Edge BF16 Sparse-WAM | [32, 8] | 0.0 | [edge-sparse_wam.json](edge-sparse_wam.json) |
| Nano BF16 none | [32, 8] | 0.0 | [nano-none.json](nano-none.json) |
| Nano BF16 Sparse-WAM | [32, 8] | 0.0 | [nano-sparse_wam.json](nano-sparse_wam.json) |

FastWAM 使用 224×448 合成 RGB、8 维零状态和合成文本 embedding；这只验证形状及运行路径。
Cosmos 使用 DROID `episode_055464.npz` 的真实观测，但提示词为测试固定文本 `pick up the cup`，
没有与任务标签配对，也未计算任务成功率。**以上不是任务质量或原生实现数值对齐验收。**

FastWAM INT4/INT8/FP8 实际替换 120 个 FFN Linear，PrecisionPlan 共 121 个区域（含 BF16 默认区域）。
FastWAM Sparse-WAM 实际使用 K56；Edge/Nano 统计为 1 dense + 7 sparse forwards、Core80+Stable104。
Nano 的输入打包统计显示缓存命中；这些统计说明走到了策略路径，不代表策略质量合格。

## 验证发现并修复

1. Cosmos 原生 loader 忽略已有 VAE 缓存而调用缺失的 `uvx`：优先解析固定 revision 的本地 HF 缓存，
   离线缺失时明确报错；增加 `model.assets.hf_cache`。示例明确关闭可选文本 guardrails，原生默认值未改。
2. 隔离工作目录：子进程使用对应 vendored runtime 根目录，避免相对配置路径依赖启动位置。
3. NumPy 跨主版本 pickle：改为显式 dtype/shape/bytes 数组编码，支持非连续数组、标量、结构化 dtype，拒绝 object 数组。
4. Edge 稀疏 profile 仍导入外部 `sparse_wam`：改为 qi 内部路径，并更新来源变更说明和哈希。
5. LIBERO 夹爪描述与真实输出不一致：示例保留模型 `open=1,closed=0`，环境 codec 转换为控制器 `-1=open,+1=closed`。
6. Cosmos 退出遗漏 NCCL process group 销毁：worker close 显式销毁拥有的组；新增幂等清理回归。
7. 初始 wheel 漏装非 Python 资源：补齐 lock、TXT、XML、URDF、SH 文件，再按完整来源清单核验。

初始失败日志保留在本目录；最终通过证据以模型 JSON、`batch.json` 和 `complete-package.json` 为准。

## 性能与未完成项

没有进行 30 warmups / 200 calls / 3 fresh processes 的正式基准，也没有测量完整任务质量。
单样本计时中，FastWAM BF16 约 0.62 s，INT4 约 5.17 s，INT4+Sparse 约 2.51 s；
这些数据不是严谨速度对比，但已足以说明不能因位宽下降而宣布加速。INT4 不晋级为默认加速路径。
Nano 当前原生 reasoner offload 初始化耗时约 195 s，整模型加载约 250–260 s，仍有冷启动优化空间。

后续必须完成：同权重/同输入/同 seed 的独立原生输出对齐；真实数据上的量化与复用质量评估；
Cosmos 低位宽完整组合；FastWAM INT8/FP8+Sparse；固定步完整模型检查；video/joint 模式；
长时间资源稳定性；LIBERO/RoboTwin/真机闭环；正式延迟、峰值显存与性能验收。
完整模型 compile/graph 和 FP4 仍未实现，不因这次通过而开放能力声明。

## 复现入口

回归命令：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/tmp/qi-test-deps:src \
  /mnt/conda-store/envs/qi/bin/python -m pytest tests/v2 tests/test_contracts.py tests/test_fastwam_adapter.py -q
QI_BUILD_INT8_W8A8=0 /mnt/conda-store/envs/qi/bin/python -m pip wheel . --no-deps --no-build-isolation -w /tmp/qi-wheels
```

模型脚本保存在 [cosmos_smoke.py](cosmos_smoke.py)、[fastwam_smoke.py](fastwam_smoke.py)，
使用本机明确资产路径；Cosmos 参数为 `edge|nano` 与 `none|sparse_wam`，FastWAM 参数为精度与复用名。
设置 `CUDA_VISIBLE_DEVICES` 为选定的空闲卡，`OMP_NUM_THREADS=8`、`MKL_NUM_THREADS=8`、
`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`；FastWAM 另设 `DIFFSYNTH_SKIP_DOWNLOAD=true`。
脚本输出写入 `/tmp/qi-validation-20261021/`，需要先创建该目录。
最终 wheel 校验脚本见 [check_wheel.py](check_wheel.py)。
