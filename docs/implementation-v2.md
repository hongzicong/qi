# Qi v2 实施记录（2026-10-20）

## 当前状态

2026-10-21，用户明确授权恢复验证，使用空闲物理 GPU 2/3；已有 GPU 0/1 服务保持运行。
完整报告与原始证据已归档至 [2026-10-21 验证报告](validation/2026-10-21/report.md)。

- 105 个不同回归用例通过（分批执行、按 JUnit 去重），包含低位宽 GPU 算子和张量执行后端。
- FastWAM-Joint、Cosmos Edge/Nano 的 BF16 及 Sparse-WAM 单样本链路通过。
- FastWAM INT4/INT8/FP8 及 INT4+Sparse-WAM 通过完整权重冒烟检查；均实际量化 120 个 FFN Linear。
- 除初次 FastWAM baseline 外，其余九个组合的 reset 同 seed 重跑最大绝对差均为 0。
- 最终 wheel 构建、隔离安装和 1,381 个来源文件逐项哈希检查通过。
- 修复了 NumPy 跨版本 IPC、本地 VAE 缓存解析、稀疏路径外部导入、LIBERO 夹爪编码、
  NCCL 清理和包内资源遗漏。

这些结果证明所测路径可以运行，不代表任务质量、原生输出对齐或正式性能验收。
单样本 INT4 计时慢于 BF16，尚不晋级为默认加速路径。Cosmos 低位宽完整模型矩阵、
video/joint、闭环和正式性能测试仍待完成；FP4 和完整模型 compile/graph 仍未开放。
以下 2026-10-20 暂停记录保留为历史。

## 2026-10-20 暂停约束（历史）

当时用户要求：**只修改代码，新增实验验证必须等待当前实验结束。**
收到该要求后，已停止本次仍在进行的 Edge ABI 导入检查；未再启动测试、模型推理、
图编译或性能实验。已有推理服务/实验进程未调整。本记录不是性能或完整模型验收报告。

## 代码实施（2026-10-20）

- 公共接口：Model/Device/Precision/Execution/Reuse 规格、Observation、Request、
  ActionSchema/ActionChunk、InferenceResult、CapabilityReport。
- Engine：显式 prepare、单工作线程、会话代次、异步句柄、输入快照、取消、reset、
  输出所有权、幂等 close；动作派发校验来源会话和 schema。
- 模型：FastWAM 复用现有数学与归一化；Cosmos Edge/Nano 使用独立子进程和本地固定 ABI。
- 复用：FastWAM-Joint 的固定 K56 路径；Cosmos 的 Core80/Stable104 路径。
  原生 controller/sampler 按 chunk 创建，不跨 chunk 保存 mask/velocity。
- 精度：Qi 自有 Triton INT4/INT8 算子与 PyTorch cuBLASLt FP8；prepare 阶段替换生成 FFN，
  FP8 收集静态 scale，失败回滚模块替换。保留旧 CUTLASS 扩展并补充 SM90 构建目标。
- 执行：独立 tensor region 的 eager/compile/CUDA Graph/compile+graph 后端；完整模型仍仅声明 eager。
- 环境：Piper、LIBERO、RoboTwin 的 codec，独立 source/sink 和 replay loop；不包含自动机器人运动。
- 配置/入口：EngineConfig JSON、三个 H200 示例、`python -m qi`、服务 `--engine-config`。
- 依赖：基础 NumPy，推理/训练/机器人/模拟器/test extras 分离。

模型精度接口中的 INT4/INT8/FP8 是**生成 FFN 的混合精度配置**，不是所有算子的统一位宽。
真实区域通过 PrecisionPlan 返回。没有声称注意力/VAE/输出头已量化。
INT8 初始实现使用 Triton，FP8 使用 PyTorch 的 cuBLASLt 接口；尚未把 FlashRT 的 C++
GemmRunner 迁移为新默认路径。没有据此宣称相对 FlashRT 的速度改善。

## 源码与资产

- Sparse-WAM：`13e4d4829b889e25b5c36fe51af5749e3b97689f`。
- FastWAM-Joint：`88fed984c03ea963ee6cc24f7753c59c20908c2d`。
- 许可证、原始 notice、迁移文件哈希位于 `src/qi/_vendor/`。
- Edge-DROID 已下载到 `/mnt/others/model/Cosmos3-Edge-Policy-DROID`，官方 revision：
  `a7c7288f9b6ac1684e993007b0f9703dd26e58ef`。下载发生在暂停实验指示之前。
- Nano 和 FastWAM 使用已有本地资产；本轮没有运行完整检查点。

## 暂停前已有证据（历史）

以下任务均在暂停指示前启动；后续修改**没有复测**：

| 检查 | 当时结果 | 能证明什么 |
|---|---|---|
| runtime + 原 contracts/adapter 回归 | 18 passed | 当时版本的接口和模拟执行行为 |
| INT4/INT8/FP8 GPU 算子组 | 11 passed | 小型 GEMM 与量化数学参考、奇数维度、序列化 |
| tests/v2 汇总 | 64 passed，14 个 PyTorch deprecation warnings | 当时版本的 runtime、算子、tensor graph、稀疏策略单元行为 |
| Nano 原生服务导入 | 成功 | 当时环境的导入依赖，不代表模型加载成功 |
| Edge 旧 Python 3.10 环境 | 导入失败：typing.Self | 旧解释器不适用；新解释器检查已停止 |

这些测试组有重叠，不应相加。用户暂停后的修改包括接口方法整理、服务协议、配置、
strict checkpoint 校验、设备存储修正、IPC 修正和追加测试，尚未获得测试证据。

## 暂停期间继续实施：运行时与缓存边界（历史）

- `ExecutionSpec.max_pending_requests` 默认 16；提交前预留容量，覆盖输入复制、排队及运行中的请求。
  队列满时抛出 `QueueFull`；取消排队任务、完成或提交失败时归还容量。运行中取消不提前释放容量。
- `prepare` / `close` 用独立维护锁串行化，等待工作线程时释放会话状态锁，避免关闭会话后重新
  prepare 的锁等待循环。prepare 失败会撤销旧的请求准入；准备过程中不能打开新会话。
- 取消的完成边界受锁保护，结果携带排队、推理、端到端耗时；清理失败不覆盖原始推理异常。
- 采样配置使用完整、顺序无关的映射键，拒绝非有限数值和放在 sampler 中的张量。
- FastWAM 保留检查点的 `load_text_encoder` 设置，仅在 assets 显式指定时覆盖。
- FastWAM/Cosmos 仅保留活跃会话的指令缓存；重置其他会话不误清理活跃缓存。Cosmos 同时
  检查提示词及输入布局；校准/预热无论成功失败都会清理临时缓存。
- Cosmos worker 支持加载前/重复关闭和 EOF 清理；协议损坏时结束该 worker，关闭响应等待上限
  为 10 秒，随后走 terminate/kill 清理。这里的上限不是完整模型推理时限。
- 服务断线释放会话；新连接必须重新 prepare，不能沿用旧连接的会话。
- 已补写 `test_runtime.py`、`test_pipeline_lifecycle.py`、`test_engine_policy.py` 回归用例，
  **本轮未运行这些测试，也未启动模型导入、GPU 检查、推理、编译或实验**。

## 原验收清单（2026-10-20 制定，最新状态见本页开头）

1. 重新运行 `tests/v2`、旧 contracts/adapter 测试及打包检查；验证安装后的 Cosmos 数据文件齐全。
2. 用各自匹配的原生依赖确认 Edge/Nano ABI，检查 VAE/tokenizer/normalization 资产。
3. 三模型 BF16 同权重、同输入、同 seed/noise 的原生输出对齐；目前适配器仅实现 seed，
   显式 noise 输入会拒绝。
4. 检查量化区域与 scale，完成三模型精度×复用组合的数值/任务效果评估。
5. 验证会话切换、提示词改变、重复 prepare/reset 下的显存、缓存和子进程资源有界。
6. LIBERO 匹配检查点的闭环；Piper/RoboTwin 先用 replay/mock，待匹配机器人资产就绪后再做物理闭环。
7. 30 warmups、200 calls、3 个新进程，报告 load/cold/GPU/E2E p50/p95/p99、显存和硬件软件元数据。
   当前没有新性能数据，没有候选被性能晋级。

## 尚未完成的代码迁移/能力

- 完整模型 compile/graph 路由没有开放；仅独立 tensor region 后端实现了这些模式。
- FastWAM Sparse-WAM 的原生 FFN 代码已经区分普通 Linear 与模块调用；低位宽使用模块分支，
  未宣称已经完成融合优化或全模型验证。
- 旧研究/评估调用仍有 `create_runner`，保留原实现；新 CLI/服务使用 Engine，尚未全仓迁移。
- FP4 仅接口；sm87/sm89/sm110/sm120/sm121 仅目标保留，不宣称在这些卡上可运行。
- 目前通过 pipeline 适配原生 Sparse controller；统一 ForwardContext 事件接口仍需逐步取代原生 hook。

截至 2026-10-20 暂停时，交付是可继续集成的 v2 代码候选，**不是“全部计划已验收”或“H200 完整模型已跑通”**。
