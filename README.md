# Qi：面向 WAM 的边缘推理引擎

Qi v2 将模型、硬件、精度、执行方式、缓存复用和环境适配分开。
当前优先目标是 **NVIDIA H200 / SM90**：设备路由读取 CUDA capability，
不根据 NVML/驱动显示的产品名称判断架构。

本轮实现状态与待验证项见 [实施记录](docs/implementation-v2.md)，验证证据见 [验证报告](docs/validation/2026-10-21/report.md)，接口和生命周期见
[架构说明](docs/architecture-v2.md)。**2026-10-21 已获授权恢复验证；结果范围见实施记录。**

Orin 上的 SpaceDreamer 叠杯 Dense BF16 配置、录制观测对齐方法与算子对照表见[开发机离线基线](docs/spacedreamer-dense.md)。

### 在 Jetson Orin 安装已验证的算子

在 CUDA 12.2、NVIDIA Torch 2.4 的现有环境中，从 Qi 仓库根目录运行。第一条命令准备 Qi 的 INT8 GEMM 所用的固定版本 CUTLASS。FA2 所需的 FlashRT 源码、头文件和许可证已经随 Qi 入库。

```bash
git submodule update --init third_party/cutlass
QI_BUILD_ORIN_OPS=1 QI_BUILD_INT8_W8A8=1 TORCH_CUDA_ARCH_LIST=8.7 MAX_JOBS=3 \
    python -m pip install --no-build-isolation --no-deps .
python tests/test_orin_install.py
```

可将最后的安装命令换成 `python -m pip wheel --no-build-isolation --no-deps -w dist .` 并保留相同环境变量。拿到 wheel 的开发者，在相同 Python、架构、Torch/CUDA ABI 的环境中执行 `python -m pip install --no-deps /path/to/qi.whl`（替换为实际文件名）。上述开关显式要求两项 CUDA 扩展成功构建。`QI_BUILD_ORIN_OPS=0` 可用于纯 Python 安装，已有 INT8 扩展独立使用 `QI_BUILD_INT8_W8A8=0` 控制。

```python
import torch
from qi.kernels.orin import load_orin_ops

ops = load_orin_ops()
q = torch.randn(1, 32, 24, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 608, 24, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)
out = torch.empty_like(q)
lse = torch.empty(1, 24, 32, device="cuda", dtype=torch.float32)
ops.attention_out(q, k, v, out, lse)
```

`load_orin_ops()` 注册 `torch.ops.qi_flashrt` 的 CUDA / Meta 实现。注意力适用于全可见、非因果输入，batch 1、24 头、每头 128 维，输出与 LSE 由调用方预分配。`quant_out` 写入 INT8 激活和逐行 FP32 尺度，`dequant_out` 用两个标量尺度还原 INT32 累加值。带逐行和逐输出通道尺度的线性层走既有的 `torch.ops.qi_int8_w8a8.linear`，先调用 `qi.quantization.backends.int8_w8a8_ops.load_int8_w8a8_ops()` 注册。基准中的原生 W4A8 仍由 SteerQuant 提供。

## 接口

```python
from qi.configuration import EngineConfig
from qi import InferenceRequest, Observation

config = EngineConfig.read("configs/engine/fastwam_joint_libero_h200.json")
# cameras/state/context 必须来自与检查点匹配的预处理。
request = InferenceRequest(
    observation=Observation(
        cameras={"condition": image}, state=state,
        context=context, context_mask=context_mask,
    ),
    sampler={"num_inference_steps": 10}, seed=42,
)
with config.load() as engine:
    engine.prepare([request])
    with engine.open_session() as session:
        result = session.infer(request)
        handle = session.submit(request)
        next_result = handle.result()
        session.reset()
```

`prepare` 完成校准、打包和预热。未准备的形状、提示词或采样配置会抛出
`NeedsPrepare`。`submit` 复制输入；执行由一个工作线程串行管理。
`ExecutionSpec.max_pending_requests` 控制在途请求上限（默认 16），超限抛出 `QueueFull`。
`reset` 使旧结果失效；取消已经启动的任务会丢弃输出，待计算结束后释放队列容量。
动作是独立的 float32 数组，携带单位、坐标系、夹爪编码、观测序号和会话来源。
使用 `session.dispatch(chunk, adapter, sink)` 可在动作输出边界检查会话代次。

## 目录

| 模块 | 职责 |
|---|---|
| `specs.py`、`interfaces.py` | 公共数据类型与扩展协议 |
| `engine.py` | prepare、会话、异步任务和资源生命周期 |
| `registry.py`、`hardware.py` | 插件注册与 CUDA 能力识别 |
| `pipelines/` | FastWAM、Cosmos Edge/Nano 模型边界 |
| `precision.py`、`kernels/` | 精度计划、FP8 校准、低位宽 Linear |
| `reuse.py`、`_vendor/sparse_wam/` | 复用接口与固定版本 Sparse-WAM |
| `torch_execution.py` | 独立张量区域的 eager/compile/CUDA Graph 后端 |
| `environments/` | Piper、LIBERO、RoboTwin 编解码和独立 source/sink |
| `deployment/engine_policy.py` | v2 prepare/infer 服务协议 |

## 模型与精度边界

- FastWAM 使用现有模型数学实现与归一化代码；FastWAM-Joint 稀疏路径来自固定提交。
- Cosmos Edge/Nano 的原生 ABI 隔离在不同子进程；代码随 qi 分发，不依赖外部 Sparse-WAM 工作区。
- BF16 是基线。INT4 是 group-wise W4A16；INT8 是 per-token/per-channel W8A8；FP8 是静态校准的 E4M3 W8A8。
- 本阶段低位宽替换 **生成主干 FFN Linear**。注意力、VAE、归一化、采样器和输出头保持 BF16；`precision_plan` 记录真实区域。
- FP4 必须指定编码，但目前没有可用实现；H200 请求 FP4 会明确报错。
- FastWAM 稀疏低位宽路径使用原生 MoT 的模块 FFN 分支；INT4+Sparse-WAM 已通过单样本检查，其他稀疏精度组合待验证。
- 模型管线当前开放 eager；独立张量执行后端已有 compile/graph 实现，尚未接入完整模型能力声明。
- 三模型 BF16 与 Sparse-WAM 已通过完整权重单样本检查；量化×复用完整矩阵和闭环效果仍待验证。运行通过不等于质量或性能验收。

## 安装和资产

基础包只依赖 NumPy；按用途选择 `fastwam`、`cuda`、`training`、`piper`、`robotwin`、`test` extras。
旧 CUTLASS INT8 扩展仍可选构建，目标已补充 `9.0`；新低位宽实现不要求该扩展。
Cosmos 使用独立 Python 环境和其原生依赖；在 `model.assets.python` 中指定解释器。
上游部分代码需要 Python 3.12+ 的 typing 接口，旧 Python 3.10 环境不能直接运行。

`configs/engine/` 包含本机 H200 的三个示例配置。FastWAM 未加载文本编码器时，
输入 NPZ 必须提供 `context`/`context_mask`，或配置实际可用的 `context_cache_dir`。
FastWAM LIBERO 示例保留模型输出的 `open=1,closed=0` 编码；`LiberoAdapter` 在动作派发时
转换为控制器的 `-1=open,+1=closed`，不会修改原结果。
DROID 与 LIBERO 的动作语义不同；不要把 DROID 检查点直接接到 Piper。
Cosmos 离线示例通过 `model.assets.hf_cache` 指定已下载的 VAE 缓存，并显式设置
`native_config.guardrails=false`，不加载额外文本检查模型。

验证和离线推理入口：

```bash
python -m qi describe --config configs/engine/cosmos3_edge_droid_h200.json
python -m qi infer --config configs/engine/cosmos3_edge_droid_h200.json \
  --observation episode.npz --sample-format droid --prompt "pick up the cup"
python scripts/serve_policy.py --engine-config configs/engine/cosmos3_edge_droid_h200.json
```

服务使用 `EngineRemoteClient`，显式发送 `prepare` 后再 `infer`；v2 返回完整结果及动作 schema。
断开连接会释放会话，再连接需要重新 `prepare`。
原有研究脚本的 `create_runner` 入口暂时保留，尚未全部迁移到会话接口。

## 来源

迁移代码、许可证和哈希见 [`src/qi/_vendor/SOURCES.json`](src/qi/_vendor/SOURCES.json)。
Sparse-WAM/Cosmos 保留 OpenMDW-1.1，FastWAM-Joint 稀疏代码保留原 MIT 许可。
模型权重和第三方运行库不包含在 qi 包中。
