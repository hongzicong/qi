# Qi WAM 重构文件与调用关系说明

日期：2026-07-30

## 概述

这次重构的核心变化是：调用方不再直接持有并操作 `FastWAM` 模型，
而是统一通过 `WAMRunner + WAMRequest + PredictionArtifact` 交互。
FastWAM 的模型特定逻辑被集中到 Adapter 内部。

## 修改了哪些文件

### 1. 新增公共契约层

- [`src/qi/contracts.py`](../src/qi/contracts.py)

新增了：

- `InferenceMode`：`ACTION`、`VIDEO`、`JOINT`
- `ObservationBundle`：相机图像、condition frame、状态、prompt、来源信息
- `InferenceOptions`：推理步数、seed、cache、CUDA Graph 等
- `WAMRequest`：完整推理请求
- `PredictionArtifact`：统一的 action/video 输出
- `WAMCapabilities`：显式描述模型支持的能力
- `ModelProfile`：模型及 checkpoint 信息
- `ResourceSpec`：device、dtype、显存预算、compile/graph 配置
- `WAMAdapter`、`WAMExecutor` Protocol

其中 action artifact 被约束为反归一化后的 `float32 [T,D]`。

### 2. 新增执行与资源层

- [`src/qi/execution.py`](../src/qi/execution.py)

主要组件：

- `AdapterRegistry`：按名称注册和创建 Adapter
- `DeviceWorker`：持有 Adapter，管理生命周期、资源和串行推理
- `WAMRunner`：公共同步推理入口
- capability 检查
- artifact provenance、modality、profile 校验
- `close()` 和 context manager 生命周期

### 3. 新增公共创建入口

- [`src/qi/factory.py`](../src/qi/factory.py)
- [`src/qi/__init__.py`](../src/qi/__init__.py)

新的公共入口是：

```python
runner = qi.create_runner(...)
artifacts = runner.infer(request)
```

`qi.__init__` 现在导出契约、Runner 和 `create_runner`，不再导出具体模型
loader。

### 4. 新增 FastWAM Adapter

- [`src/qi/adapters/__init__.py`](../src/qi/adapters/__init__.py)
- [`src/qi/adapters/fastwam.py`](../src/qi/adapters/fastwam.py)

这里集中了此前分散在调用方和 `runtime.py` 中的逻辑：

- Hydra 配置加载
- `create_fastwam`、`create_fastwam_joint`、`create_fastwam_idm`
- checkpoint 和量化 checkpoint 加载
- processor 和 dataset stats 加载
- 图像、状态、文本预处理
- text embedding cache
- mode 到具体模型方法的映射
- action 反归一化
- artifact 封装
- capability 和 model profile 描述

具体分发关系：

```text
ACTION
  -> model.infer_action()

JOINT / VIDEO + FastWAM
  -> model.infer()

JOINT / VIDEO + FastWAMJoint/FastWAMIDM
  -> model.infer_joint()
```

### 5. 删除旧架构文件

删除了：

- `src/qi/api.py`
- `src/qi/runtime.py`

这是有意的破坏性 API 更新，没有保留 `qi.load_model()` 兼容层。

旧 `runtime.py` 里的 FastWAM factory 已移动到 Adapter 文件；旧 `api.py`
的加载职责则由 `create_runner()`、`DeviceWorker` 和
`FastWAMAdapter.from_config()` 分担。

### 6. 更新 Hydra 配置

- [`configs/model/fastwam.yaml`](../configs/model/fastwam.yaml)
- [`configs/model/fastwam_joint.yaml`](../configs/model/fastwam_joint.yaml)
- [`configs/model/fastwam_idm.yaml`](../configs/model/fastwam_idm.yaml)

旧 target：

```yaml
_target_: qi.runtime.create_fastwam
```

新 target：

```yaml
_target_: qi.adapters.fastwam.create_fastwam
```

另外两个 variant 同理。

### 7. 迁移调用方

| 调用方 | 以前 | 现在 |
| --- | --- | --- |
| [`tests/test_dry_run.py`](../tests/test_dry_run.py) | `load_model()`，直接读取 `model.device/cfg/torch_dtype`，调用 `model.infer*()` | `create_runner()`，构造 `WAMRequest`，读取 artifacts |
| [`src/qi/deployment/wam_policy_client.py`](../src/qi/deployment/wam_policy_client.py) | `load_model_from_config()`，自己加载 processor、处理 cache、探测签名、反归一化 | Runner + Adapter 统一处理 |
| [`tests/libero/eval_libero_single.py`](../tests/libero/eval_libero_single.py) | 直接 `instantiate(cfg.model)`、加载 checkpoint、判断方法签名 | 创建 Runner，提交 action/joint request |
| [`tests/robotwin/fastwam_policy/deploy_policy.py`](../tests/robotwin/fastwam_policy/deploy_policy.py) | 直接实例化 FastWAM，自己归一化/反归一化，并用 `inspect.signature()` 判断参数 | 持有 Runner，提交 action request |
| [`tests/quantize_checkpoint.py`](../tests/quantize_checkpoint.py) | 从 `qi.api`/`qi.runtime` 导入 loader/factory | 从 FastWAM Adapter 边界导入具体 factory |
| [`src/qi/deployment/wam_policy_server.py`](../src/qi/deployment/wam_policy_server.py) | 服务退出时没有释放本地模型 Runner | `finally` 中调用 `policy.close()` |

LIBERO 仍保留一个 evaluation processor，用于读取相机布局和图像尺寸元数据；
模型加载、state/action 处理和推理已经进入 Adapter。

### 8. 新增测试与文档

测试：

- [`tests/test_contracts.py`](../tests/test_contracts.py)：能力检查、错误传播、
  provenance、生命周期等
- [`tests/test_fastwam_adapter.py`](../tests/test_fastwam_adapter.py)：mode
  分发、反归一化、9 帧视频、artifact

文档：

- [`docs/qi_refactor_baseline.md`](qi_refactor_baseline.md)：重构前正式延迟基线
- [`docs/draft.md`](draft.md)：候选、原始样本、正确性和延迟结果
- [`docs/plan.md`](plan.md)：架构边界与最终决策
- [`docs/README.md`](README.md)：更新公共 API 示例
- [`docs/libero.md`](libero.md)、[`docs/robotwin.md`](robotwin.md)：更新执行流说明

## 以前的调用关系

以前存在两种模型加载方式，但最后都会把“具体 FastWAM 对象”暴露给调用方。

dry-run 和 `WAMPolicyClient` 的加载路径：

```text
dry-run / WAMPolicyClient
        |
        v
qi.load_model() / qi.load_model_from_config()
        |
        v
Hydra instantiate(cfg.model)
        |
        v
qi.runtime.create_fastwam*
        |
        v
具体 FastWAM 模型对象
```

LIBERO 和 RoboTwin 更直接：

```text
LIBERO / RoboTwin
        |
        v
Hydra instantiate(cfg.model)
        |
        v
qi.runtime.create_fastwam*
        |
        v
具体 FastWAM 模型对象
```

拿到模型后，每个调用方分别负责：

```text
读取 model.device / model.torch_dtype / model.cfg
        |
加载 processor 和 dataset stats
        |
图像、状态、prompt/context 预处理
        |
inspect.signature(model.infer_action)
        |
拼装不同的 infer kwargs
        |
model.infer_action() / infer() / infer_joint()
        |
各自反归一化 action
        |
保存或执行 action/video
```

因此上层代码直接依赖：

- FastWAM 的具体方法名
- 不同 variant 的参数差异
- 模型的 `device/cfg/torch_dtype`
- processor 内部结构
- action 归一化规则
- CUDA Graph、cache 参数是否存在

这也是之前必须使用 `inspect.signature()` 的原因。

## 现在的调用关系

### 模型加载

```text
调用方
  |
  v
qi.create_runner()
  |
  +-- 构造 ResourceSpec
  |
  +-- AdapterRegistry["fastwam"]
  |
  v
DeviceWorker.load()
  |
  v
build_fastwam_adapter()
  |
  v
FastWAMAdapter.from_config()
  |
  +-- Hydra instantiate(cfg.model)
  +-- 加载 checkpoint
  +-- 设置 CUDA Graph / torch.compile
  +-- 加载 processor
  +-- 加载 dataset stats
  +-- 创建 capabilities / model profile
  |
  v
WAMRunner
```

当前 `create_runner()` 的四个生产入口是：

- dry-run
- `WAMPolicyClient`
- LIBERO evaluator
- RoboTwin policy

### 单次推理

```text
原始 observation
  |
  v
ObservationBundle
  |
  v
WAMRequest(mode, options, request_id, source)
  |
  v
WAMRunner.infer()
  |
  +-- 检查 capabilities 是否支持 mode
  |
  v
DeviceWorker.infer()
  |
  +-- 检查生命周期
  +-- 串行化设备访问
  |
  v
FastWAMAdapter.infer()
  |
  +-- 图像预处理
  +-- state 变换和归一化
  +-- prompt/context 处理
  +-- mode/variant 分发
  |
  v
FastWAM.infer_action / infer / infer_joint
  |
  v
FastWAMAdapter
  |
  +-- action 反归一化为 float32 [T,D]
  +-- 封装 action/video artifacts
  |
  v
WAMRunner
  |
  +-- 校验 request_id
  +-- 校验 sequence/source
  +-- 校验 model profile
  +-- 校验所需 modality
  |
  v
PredictionArtifact[]
  |
  v
调用方保存视频、执行 action 或继续 rollout
```

## 最本质的区别

以前是：

```text
调用方 -> 具体 FastWAM
```

现在是：

```text
调用方 -> 稳定契约 -> Runner -> Adapter -> 具体 FastWAM
```

上层现在只关心“输入是什么、要 action/video/joint 中哪一种、输出 artifacts
是什么”。FastWAM 的参数差异、预处理和反归一化都封装在 Adapter 内。

这轮没有修改真正的
[`src/qi/models/wan22/fastwam.py`](../src/qi/models/wan22/fastwam.py)
内部的 denoise、cache、CUDA Graph 或量化算法；修改的是它外面的加载、
编排和资源边界。
