# DeepSeek‑V4‑Flash BF16 LoRA GRPO 设计方案

定稿 · 2026-12-09（已并入阶段 0 的接收端源码调研结论）
对应需求：[需求说明书](deepseek-v4-lora-rl-requirements.md)。开发基线为 `origin/dev-swift-v5`，当前实现分支为 `dsv4-lora-grpo`。

## 1. 结论与已确认的决策

基线已经具备“首次发 base、之后只发 LoRA”的协议（`sync_weights(merge_and_sync=False)`），本方案不另起同步机制，只做三件事：把这条协议补严，把 DSV4 专用逻辑收拢到 converter 和布局模块，解决全层加载的主存重叠。`dsv4-colocate-rl` 分支跑通的是全参 colocate，只移植其中的通用修复。

| 决策项 | 结论 |
|---|---|
| LoRA 训练范围 | 首版同时包含 attention 投影和 routed experts。 |
| 全层部署优先级 | 先验收 colocate，再做 standalone 2+2。 |
| 主存重叠 | 直接实现按张量流式物化，不走“先去克隆”的过渡方案。 |
| 全参训练路径 | 新分支只做 LoRA，全参专用逻辑留在旧分支。 |
| 接收端命名确认 | 已按使用方提供的 vLLM 与 vLLM‑Ascend 源码完成调研。转换规则见 3.2，依据见附录 A。 |
| 集群版本 | 远端使用 vLLM 0.28.x。按附录 A 的源码核对接口，实际 vLLM、Ascend 插件与 CANN 组合在集群验收时记录。 |
| attention 训练目标 | 首版只训练 `q_a_proj`、`q_b_proj`、`kv_proj`、`o_b_proj` 四个投影，不改 vLLM‑Ascend。 |

## 2. 实施前的基线评估

### 2.1 问题

| 问题 | 位置 | 影响 |
|---|---|---|
| direct IPC 收到 adapter 后没有刷新默认 LoRA 请求 | `vllm_sampler.py` 的 `receive_weights_direct`（channel 路径的 `receive_weights` 有刷新） | colocate 下发布了 adapter，默认采样仍走裸基模。 |
| 在线导出 adapter 不感知 EP | `transformers.py` 的 `_get_weight_generator` 用 `get_peft_model_state_dict`，保存走 `strategy.get_adapter_state_dict` | 训练专家 LoRA 时，发布的只是 rank 0 的本地专家分片。 |
| converter 只在全量合并发布时生效 | `_get_weight_generator` 末尾的 `if merge_and_sync and weight_format` | LoRA 协议下的首次 base 与后续 adapter 都不经过转换。 |
| 接收格式靠隐式约定传递 | `manager.py` 的 `_weight_export_kwargs`、`mixin.py` 写死的 `weight_format='vllm'`、`for_vllm` 兼容参数 | 三条传输路径各自决定格式。 |
| direct 路径失败不作废状态 | `manager.py` 的 `_sync_weights_direct_vllm` | 失败后可能带着半更新的权重继续采样。 |
| DSV4 判断散落在通用策略里 | `native_fsdp.py` 的 `wrap_model` 按类名判断 `v4_bf16` | 通用代码被模型专用分支污染。 |
| 加载时完整克隆 state dict | `native_fsdp.py` 的 `capture_pre_ep_state_if_needed` | 约 529 GiB 变约 1,058 GiB，超过 800 GiB。 |
| cookbook 流程不符合需求 | `cookbook/rl/grpo/deepseek_v4_ascend.py` | 先用磁盘权重采样再建 actor；全参；保存被注释；变长对齐写在脚本里。 |
| EP 下专家 LoRA 的 B 收集顺序不是 PEFT 布局 | `native_fsdp.py` 的 `_gather_ep_state_tensor` 对 `lora_B` 沿 dim 1 直接拼接 | PEFT 的 B 列按 rank 优先排列。rank 大于 1 且 EP 大于 1 时，保存或发布的 B 只有 Twinkle 以相同 EP 规模读回才正确，PEFT 和 vLLM 读到的是错位的值。 |
| vLLM LoRA 加载补丁漏传字段 | `patch/vllm_lora_weights.py` 的 `patched_load_adapter` | 上游加载后会设置 `lora.is_3d_lora_weight`，补丁没有，融合格式的专家 adapter 不会被转换。 |
| LoRA 示例的目标模块过宽 | `cookbook/transformers/ep_fsdp2_lora_deepseek_v4.py` 用 `target_modules='all-linear'` | 包含接收端不应用 LoRA 的模块（如 `o_a_proj`）。用于 RL 时 actor 与 rollout 的策略会不一致。 |

### 2.2 从旧分支移植的内容

- DSV4 base 转换规则及测试（`weight_converters/deepseek_v4.py`）。
- `iter_ep_expert_shards`：按全局顺序逐块访问专家，不在单设备聚合全部专家。
- EP 空 token 时保留反向图的修复（`kernel/ops/ep/__init__.py`）。
- `all_gather_into_tensor` 的 view 修复（`moe/ep_utils.py`）。
- bucket 内按元素大小对齐偏移（`weight_transfer.py`）。
- NPU 设备 UUID 加主机名（`utils/platforms/npu.py`）。
- PP>1 时使用 `mp` 执行后端（`vllm_engine.py`）。

不移植：`v4_bf16` 的 FSDP 按 dtype 分组、RMSNorm 输出 hook、专家梯度缩放 hook、`_align_v4_meta_dtypes`、`checkpoint_weight_format` 属性、全参 cookbook。

## 3. 设计

### 3.1 串行发布与采样

每次调用 `manager.sync_weights(merge_and_sync=False)` 只传一轮权重。首次调用发冻结的 BF16 base，以后每次发当前 LoRA。新训练的 adapter 初始增量为零，首次 base 同步完成后即可开始采样。从 checkpoint 续训时，driver 在首次采样前显式调用第二次同步，加载恢复的 adapter。

每轮 GRPO 更新后，driver 调用一次同步。所有目标 worker 确认加载、sampler 刷新默认 LoRA 请求后才开始下一批采样。日志通过 `manager.version()` 记录已完成的同步次数，base 同步也计一次。同步异常会中断训练循环。

colocate 在每次同步前让 sampler 进入 level 1 睡眠，manager 在同步结束时恢复 KV cache。standalone 直接传输权重。

### 3.2 模型专用 converter

**格式选择。** manager 通过已有的 `direct_weight_sync_metadata` 接口识别 vLLM，从接收端的 `checkpoint_transfer_capabilities()` 读取设备类型。三条同步路径复用这两个导出参数。注册表键为 `(model_type, weight_format, device_type)`，查不到时使用默认布局。

**接口。**

```python
class WeightConverter(ABC):
    def convert_base(self, weights, *, receiver_keys, expert_shards=None): ...
    def convert_adapter(self, weights, *, receiver_keys): ...
    def convert_adapter_config(self, peft_config: dict) -> dict: ...
```

- `receiver_keys` 是接收端的 state keys。converter 用它决定 `.base_layer` 命名，并校验每个 adapter 目标在接收端存在；对不上直接报错，不静默跳过。
- `convert_adapter_config` 改写 `target_modules` 等字段，使其与改名后的 A/B 一致。

**导出来源。** `_get_weight_generator` 拆成三个来源：base、合并、adapter，转换在出口统一做一次。adapter 来源改为 strategy 的 EP-aware 收集，与 `save` 共用同一实现，保证发布内容与保存内容一致。

**DSV4 规则。** 依据见附录 A。

| 发布内容 | 规则 |
|---|---|
| base | HF 运行时名还原为 release checkpoint 名；融合专家矩阵 `gate_up_proj`、`down_proj` 按 expert 拆成 `w1/w3/w2`（移植）。checkpoint 名到接收端模块名的改写由接收端的 `load_weights` 完成。 |
| attention adapter | 去掉 PEFT 的 adapter 名段，模块名后缀按下表改写。接收端加载 LoRA 时不经过 `load_weights` 的改名逻辑，该模型也没有 `hf_to_vllm_mapper`，最终模块名必须由 converter 给出。 |
| 专家 adapter | 按全局 expert ID 还原 EP 分片，做方向修正，输出 vLLM 的融合布局。 |

**Attention 目标模块。**

| HF 运行时模块 | 接收端模块 | 接收端是否应用 LoRA |
|---|---|---|
| `self_attn.q_a_proj` | `self_attn.wq_a` | 是 |
| `self_attn.q_b_proj` | `self_attn.wq_b` | 是 |
| `self_attn.kv_proj` | `self_attn.wkv` | 是 |
| `self_attn.o_b_proj` | `self_attn.wo_b` | 是 |
| `self_attn.o_a_proj` | `self_attn.wo_a` | 否。前向把 `wo_a.weight` 直接交给 `npu_transpose_batchmatmul`，LoRA 包装层不参与计算。 |
| `self_attn.compressor` 下的 `kv_proj`、`gate_proj` | `compressor.wkv`、`compressor.wgate` | 否。权重直接传入 `compressor` 算子。 |

首版白名单是前四个模块，并且只匹配 `self_attn` 的直属子模块。`kv_proj` 和 `q_b_proj` 这两个后缀在 compressor 和 indexer 里也出现，所以 actor 的 `target_modules` 用完整路径的正则，不用后缀列表。indexer、shared experts、router gate 和 MTP 层没有核实，不进白名单。

白名单之外的 adapter 张量，converter 直接报错。接收端即使收到这些张量，前向也不会使用，属于静默失效。

**专家 adapter。** 接收端有两种可用格式：

| 格式 | 模块命名 | 每层张量 | 启用条件 |
|---|---|---|---|
| 逐专家 | `mlp.experts.{e}.gate_proj`、`down_proj`、`up_proj` | 256 × 3 对 | 默认。DSV4 的 Ascend 模型没有声明 `is_3d_moe_weight`。 |
| 融合 | `mlp.experts.base_layer`（gate_up）、`mlp.experts`（down） | 2 对 | 引擎启用 `enable_mixed_moe_lora_format`，LoRA 请求带 `is_3d_lora_weight=True`。vLLM v0.28.0 已包含。 |

选融合格式。它就是 PEFT `target_parameters` 的命名方式；按 EP rank 切片和 gate/up 拆分由 vLLM 的 `_convert_3d_to_2d_moe_lora` 完成，Twinkle 不重复实现。若集群版本不支持该开关，退回逐专家格式，converter 多一步按 expert 切块。

输出的每层张量（E=256，H=4096，I=2048，r 是每个专家的 rank，j 是 rank 内序号）：

| 张量 | 形状 | 布局 |
|---|---|---|
| `mlp.experts.base_layer.lora_A.weight` | `[r·E, H]` | 行号 `e·r + j` |
| `mlp.experts.base_layer.lora_B.weight` | `[2I, r·E]` | 列号 `j·E + e`；前 I 行对应 gate（w1），后 I 行对应 up（w3） |
| `mlp.experts.lora_A.weight` | `[r·E, I]` | 行号 `e·r + j` |
| `mlp.experts.lora_B.weight` | `[H, r·E]` | 列号 `j·E + e` |

从 actor 的 PEFT 张量到这个布局要做两步修正，两步都已在本地用小模型验证：

1. **EP 收集顺序。** A 的行按专家连续，沿 dim 0 拼接即可。B 的列是 rank 优先排列，各 EP rank 的本地 B 要先还原成 `[out, r, E_local]`，沿专家维拼接，再展平。基线沿 dim 1 直接拼接，rank 大于 1 且 EP 大于 1 时得到的不是 PEFT 布局。这个收集函数由发布和保存共用，修正后保存的 adapter 才能被 PEFT 和 vLLM 从文件正确加载，验收 3 的文件加载对照依赖这一点。加载时的切分同步修改。旧代码在 EP 下保存的专家 adapter 与新布局不兼容。
2. **方向。** HF 的专家参数是 `[E, out, in]`，PEFT 0.19.0 的 `ParamWrapper` 默认按 `[E, in, out]` 解释。结果是 actor 侧 A 的特征维是输出维，B 的特征维是输入维，与 vLLM 的约定相反。converter 做一次精确的转置交换（代码见下）。

```python
# 输入为 PEFT 全局布局：A [r·E, peft_in]，B [peft_out, r·E]
a_out = B.reshape(B.shape[0], r, E).permute(2, 1, 0).reshape(E * r, -1)   # [r·E, 真实输入维]
b_out = A.reshape(E, r, -1).permute(2, 1, 0).reshape(A.shape[-1], r * E)  # [真实输出维, r·E]
```

DSV4 的 2I 等于 H，gate_up 的方向从形状上看不出来：不修正时形状能对上，数值是错的。方向从包装层的 `_did_swap_in_out_features` 读取，不从形状推断。

### 3.3 Checkpoint 布局模块与流式物化加载

本地 transformers 5.24.1 中 DSV4 的转换表共 34 条：32 条纯重命名，2 条专家合并（`experts.*.w1/w3` 拼成 `gate_up_proj`，`experts.*.w2` 堆成 `down_proj`）。正向映射直接复用 HF 的表。

**布局模块。** 由 safetensors 头和 HF 转换表构建“运行时参数名 → checkpoint 来源”的映射。来源有两种：单个 key，或按 expert 排列的 key 列表。加载时正向使用，converter 导出时反向使用，两个方向共用一份规则。

**加载流程。**

1. 所有 rank 在 meta 上建模并挂 adapter，没有持有完整模型的源 rank。
2. 完成 EP 切分和 FSDP 分片规划。
3. 每个 rank 按自己的分片范围，用 safetensors 的切片读取只读需要的行，直接构造本地分片。
4. 专家参数只读本 rank 拥有的全局 expert 范围，逐个读取 `w1/w3/w2` 的对应行并拼成本地融合张量。
5. dtype 取自 checkpoint 头。FP32 参数和整数路由表原样保留。

**抽象。** `_broadcast_sharded_state_dict` 改为接受状态来源对象，有两个实现：现有的广播来源，新的 safetensors 分片来源。后者的启用条件：native FSDP、`memory_efficient_init`、safetensors 格式、转换表只含它支持的操作。不满足时回落到广播来源。

**LoRA 初始值。** 由一个 rank 按 PEFT 规则生成，沿用现有的 adapter 广播路径分发。

**前提。** 每个节点在相同路径下都有 checkpoint。

### 3.4 rollout 激活与确认

- 两条接收路径共用一个加载后处理：LoRA 模式刷新默认请求，base 模式作废旧请求。
- worker 的更新 RPC 返回确认信息：rank、DP 序号、加载的张量数。sampler 核对 worker 回执后刷新默认 LoRA 请求。
- 串行 driver 在两批采样之间替换固定 ID 的 adapter。cookbook 关闭 prefix caching。
- 发布专家 adapter 时，LoRA 请求带 `is_3d_lora_weight=True`。同时修正 `patched_load_adapter`，按上游行为把这个标志和模型的 `lora_skip_prefixes` 传下去。

### 3.5 训练侧

- 顺序固定为：建模 → 挂 adapter → 建 optimizer。
- LoRA 目标限定为 3.2 的白名单：四个 attention 投影和 routed experts 的 `gate_up_proj`、`down_proj`。
- 新增审计接口：可训练参数的名称、数量、实际 dtype，以及冻结基模的指纹。用于“只更新 LoRA”的验收。
- 变长样本的对齐（旧 cookbook 的 `pad_actor_rows`）移入库并补测试，保证各 rank 的集合通信顺序一致。
- 保存 adapter 时写入基模标识；manager 的版本状态随 `component_states` 保存；optimizer、scheduler、步数沿用已有的 `save_optimizer=True`。

### 3.6 cookbook

新增一个 LoRA GRPO cookbook，colocate 和 standalone 共用训练循环：

1. 建 actor，挂 LoRA，建 optimizer。
2. 建 rollout（启用 LoRA，rank 与目标模块匹配）。
3. 建 manager，显式首次同步。
4. 循环：采样 → 奖励与 advantage → 训练 → 同步。
5. 按间隔保存，支持从 checkpoint 恢复。

## 4. 内存估算

以下为按需求文档数字推算的估算值，以实测为准。

| 场景 | 估算 |
|---|---|
| 单个 rollout 副本的 HBM | 8 卡共约 490 GiB，装不下 529 GiB。全层每个副本必须跨 16 卡（约 981 GiB）。 |
| actor 加载（流式物化后） | 每个 rank 只持有本地分片，主存峰值与单个张量分片同量级。 |
| colocate，rollout 休眠 level 1 | rollout 权重约 529 GiB 在主存。 |
| colocate，actor offload | 64 个 rank 的 FSDP 下，每节点约 132 GiB 在主存。 |
| colocate，首次 base 发布 | 每节点 HBM 约 529 + 132 = 661 GiB，KV cache 在 actor offload 之后才唤醒。 |
| 专家 adapter 体积 | 每层参数量为 r × E × (2H + 3I)，约 r × 3.67M；43 层合计约 r × 158M。BF16 下 r=8 约 2.4 GiB，r=16 约 4.7 GiB。这是每次发布的数据量。attention adapter 可忽略。 |
| rollout 加载 adapter | 每个 worker 进程先在 CPU 上持有完整 adapter，切片后只留本地专家。16 个进程、r=16 时每节点瞬时约 75 GiB。 |
| actor 的专家 LoRA 前向 | PEFT 的 `ParamWrapper` 每次前向物化 `W + ΔW`，额外 HBM 与本 rank 的专家权重同量级，并保留到反向结束。阶段 2 实测。 |

验收时记录初始化、训练、权重同步、休眠唤醒、保存各阶段的主存、HBM、共享内存峰值。

## 5. 部署

| 方式 | 要点 |
|---|---|
| Colocate | 沿用 direct IPC 路径，按物理设备 UUID 配对。4 层用 TP8、PP1 验证。 |
| Standalone 2+2 | actor 到 sampler 使用 HCCL。每个 sampler 为每个 DP rank 和 PP stage 分配独立端点，TP 组内共享桶，并检查全部 worker 回执。 |
| TP8 × PP2 | 可选布局，不作为前置条件。 |
| rollout 引擎配置 | 启用 LoRA 时需要：`enable_mixed_moe_lora_format=True`；`max_loras=1`（Ascend 专用的线性层 LoRA 包装只在此时启用）；`max_lora_rank` 取 vLLM 允许的档位且不小于 r；`additional_config` 中 `enable_fused_mc2=0`、不启用动态 EPLB、`rl_config.enabled`。 |
| MoE 通信方式 | LoRA 与 EP 同时启用时，vLLM‑Ascend 强制使用 AlltoAll，不走 MC2。rollout 吞吐按这条路径重新评估。 |

## 6. 分阶段交付

| 阶段 | 内容 | 对应验收 |
|---|---|---|
| 0 | 读 vLLM‑Ascend 与 vLLM 源码，确定 adapter 的模块命名和专家格式；记录各组件版本。**已完成**，见附录 A。 | 环境记录 |
| 1 | 新分支；移植通用修复；向 actor 传递接收格式；direct 路径激活修复；布局模块与流式物化加载。 | 本地单测 |
| 2 | attention 与专家 adapter 的转换和 EP-aware 发布；cookbook；保存与恢复；4 层 colocate 闭环。 | 1、2、3、4（colocate） |
| 3 | 全层 colocate 的资源测量与记录。 | 5 |
| 4 | standalone 2+2：DP2 分发、HCCL 跨机，先 4 层后全层。 | 4（standalone）、5 |

### 6.1 本地可验证的测试（CPU 小模型）

- manager 的三条传输路径每次调用只传一轮权重。cookbook 覆盖新训练和续训时首次采样前的同步顺序。
- direct 路径：LoRA 同步后默认请求被刷新；worker 确认不一致时不激活。
- converter：base 规则；attention adapter 改名；白名单之外的目标报错。
- 专家 adapter：EP 收集、方向修正和融合布局。按 vLLM 的切分方式还原每个专家的 ΔW，与 PEFT 的 `get_delta_weight` 比对；保存后用原生 PEFT 读回比对。
- 布局模块：正向与反向映射互逆。
- 流式物化：与 `from_pretrained` 路径逐参数比对 dtype 和比特，覆盖 EP 开关。
- adapter 发布内容与保存内容一致（EP 下）。
- 一次非零更新后：基模比特不变，A/B 变化，optimizer 状态只属于 adapter 参数。
- 变长样本对齐工具。

### 本地代码与运行入口

四卡组测试使用 CPU/Gloo 和两层微型 DSV4，覆盖原生 FSDP4、EP2、GRPO 前反向、AdamW、基模冻结、专家 A/B 导出与保存恢复。另有两个模拟 vLLM DP 核心的测试，使用真实 ZMQ 和共享内存传输跨桶 adapter。该测试验证投递与回执，Ascend 内核计算的 logprob 在集群对照。

从 Ray head 运行单个 driver。四台 16 卡机器、每台一个 TP8 × DP2 rollout 实例时，同卡模式使用以下参数。改为 `--mode standalone` 后，前两台训练、后两台推理，共两个 rollout 实例。节点顺序按 Twinkle 的资源分配顺序。

```bash
RAY_ADDRESS=auto python cookbook/rl/grpo/deepseek_v4_ascend.py \
    --model-dir /shared/DeepSeek-V4-Flash-4layers-bf16 --dataset-path /shared/train.jsonl \
    --mode colocate --npus 64 --npus-per-node 16 --actor-ep 16 --tp 8 --rollout-dp 2 \
    --prompts-per-step 32 --group-size 2 --max-new-tokens 64 --steps 2 \
    --save-rollout-adapter --output-dir /shared/dsv4-grpo
```

每个 `step-N/` 保存原生 PEFT adapter 和训练状态。启用 `--save-rollout-adapter` 时，`step-N/rollout_adapter/` 还包含 vLLM 布局的同一版本。专家 LoRA 的 Adam 状态按 EP rank 保存，续训使用相同的 actor EP 大小。四机使用共同可访问的输出目录。续训示例为在上述命令中设置 `--resume /shared/dsv4-grpo/step-2 --steps 4`。可以用 `--lora-targets q_a_proj` 单独验证一个投影。

### 6.2 需在集群验证

- actor 与 rollout 关闭 LoRA 时的 logprob 对照及 BF16 容差。
- 首次 base 同步后的 attention 权重和按全局 ID 选取的专家权重对照。
- 裸基模、文件加载 adapter、在线同步 adapter 三组 logprob 对照。
- 4 层两次策略更新的闭环；全层资源峰值与耗时。

## 7. 风险与待办

- **集群版本。** DP 控制调用兼容附录 A 所列版本的接口。远端 0.28.x 分支的专家内核、DSA 投影与 KV cache 修复仍需在集群上验证。
- **`o_a_proj` 和 compressor 投影不能训练。** 接收端不支持，首版排除。若要训练，需要改 vLLM‑Ascend。
- **PEFT 的方向行为依赖版本。** 方向修正基于 PEFT 0.19.0。它对 `is_transposed` 的解释与 transformers 的定义相反，后续版本可能调整。converter 读取包装层的标志，并有单测与 `get_delta_weight` 比对，PEFT 升级时由测试拦住。
- **`AscendUnquantizedFusedMoEMethod: Failed to load weights`。** 按源码推测与 w13、w2 无关：Twinkle 对专家模块做 layerwise reload 时会连带处理它的子模块 `quant_method`；hash 路由层的 `quant_method` 持有 `tid2eid`，这个参数经 `gate.tid2eid` 的路径加载，`quant_method` 自己没有收到加载，于是报警并放回原张量。这是推测，仍需在集群上用专家权重对照确认。
- **专家 LoRA 的资源开销未实测。** 包括 actor 侧 `ParamWrapper` 的 HBM、rollout 改走 AlltoAll 后的吞吐、每次发布数 GiB 的 adapter。若超出预算，备选是降低 r 或只训练部分层的专家。
- **本地环境限制。** 本地为 macOS，没有 vLLM、vLLM‑Ascend 和 NPU。logprob 对照、专家权重核对、资源测量只能在集群完成。
- **rank、alpha 取值。** 需求文档列为待定，cookbook 以参数形式暴露，默认值在阶段 2 与使用方确认。r 受 `max_lora_rank` 档位和 adapter 体积约束。

## 附录 A. 阶段 0 源码调研记录

### A.1 版本

| 组件 | 路径 | 版本 |
|---|---|---|
| vLLM | `/Users/linjiajia/project/vllm/vllm` | `8039d3cbfd`，`v0.30.1rc0` 之后 385 个提交 |
| vLLM‑Ascend | `/Users/linjiajia/project/vllm-ascend`，分支 `main` | `314a8fb2a`，面向 vLLM 0.31.0，落后 `origin/main` 1053 个提交 |
| vLLM‑Ascend（0.28） | `/Users/linjiajia/project/vllm-ascend-dsv4-v028` | `96df62310`，面向 vLLM 0.28.0，仅用于交叉核对 |
| 本地 Python 环境 | Twinkle 的 `.venv` | transformers 5.24.1，peft 0.19.0，torch 2.11.0 |

### A.2 结论与依据

| 结论 | 依据 |
|---|---|
| 接收端 attention 模块名为 `wq_a`、`wq_b`、`wkv`、`wo_a`、`wo_b`，类型分别是 Replicated、Column（或 Replicated）、Replicated、Column、Row 线性层 | vLLM‑Ascend `models/deepseek_v4/model.py` 501–550 行 |
| `wq_a`、`wq_b`、`wkv`、`wo_b` 在 BF16 路径上以模块方式调用，LoRA 包装层生效 | `attention/dsa_v1.py` 2375、2392、2416、2228 行 |
| `wo_a` 的权重被直接使用 | `attention/dsa_v1.py` 的 `_wo_a_bmm`；`model.py` 538–541 行的注释 |
| compressor 的 `wkv`、`wgate` 权重被直接使用 | `models/deepseek_v4/compressor.py` 204–207 行 |
| LoRA 名称不经过 `load_weights` 的改名 | vLLM `lora/utils.py` 的 `parse_fine_tuned_lora_name`；该模型未定义 `hf_to_vllm_mapper` |
| DSV4 专家层默认使用 2D 包装类 | 模型未声明 `is_3d_moe_weight`；vLLM `lora/model_manager.py` 547 行；vLLM‑Ascend `lora/fused_moe.py` 的 `AscendFusedMoEWithLoRA` |
| 融合格式可用，由 vLLM 按 EP rank 切片并拆出 w1、w3 | vLLM `lora/model_manager.py` 的 `_convert_3d_to_2d_moe_lora`；`config/lora.py` 的 `enable_mixed_moe_lora_format`；`lora/request.py` 的 `is_3d_lora_weight`；`lora/worker_manager.py` 158 行 |
| LoRA 与 EP 同时启用时强制 AlltoAll | vLLM‑Ascend `ascend_forward_context.py` 411–419 行 |
| 专家 LoRA 不支持动态 EPLB 和 FusedMC2 | vLLM‑Ascend `lora/fused_moe.py` 的 `_assert_ascend_moe_lora_supported` |
| Ascend 专用线性层 LoRA 包装要求 `max_loras == 1` | vLLM‑Ascend `lora/utils.py` 的各 `can_replace_layer` |
| HF 专家参数为 `[E, 2I, H]` 和 `[E, H, I]`，`gate_up_proj` 前半是 gate | transformers `models/deepseek_v4/modeling_deepseek_v4.py` 的 `DeepseekV4Experts`；转换表中 w1、w3 的拼接顺序 |
| PEFT 对 3D 参数默认按 `[E, in, out]` 解释；多个参数嵌套时 `experts.base_layer` 是 gate_up，`experts` 是 down | peft `tuners/lora/layer.py` 的 `ParamWrapper._get_in_out_features` 和 `get_delta_weight`；本地小模型实测 |
| 基线对 EP 专家 `lora_B` 的拼接不是 PEFT 布局 | `native_fsdp.py` 的 `_gather_ep_state_tensor`、`_ep_expert_state_dict_gather_dim`；本地数值实测 |
| Ascend 初次加载后转置专家权重；layerwise reload 的报警条件是该层在本次 reload 中没有收到任何加载 | vLLM‑Ascend `ops/fused_moe/routed_experts.py` 103–111 行；vLLM `model_executor/model_loader/reload/layerwise.py` 254–266 行 |

### A.3 可参考的实现

VeOmni 的 `checkpoint_tensor_converter.py` 与 3.3 的布局模块思路一致，可借鉴两点：`for_expert_range` 让每个 rank 只读本地专家并拼成融合张量；HF 的重命名表不可逆（`.norm.` 与 `.kv_norm.` 冲突），反向导出使用显式的反向规则表。
