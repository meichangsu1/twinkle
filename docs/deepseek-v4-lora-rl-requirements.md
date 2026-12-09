# DeepSeek‑V4‑Flash BF16 LoRA GRPO 需求说明书

评审稿 · 2026-12-09  
开发基线为新分支创建时的 `origin/dev-swift-v5`。本次核对的本地基线为 `404df602`。

## 1. 目标与约束

在 Twinkle 中支持 DeepSeek‑V4‑Flash 全层模型的 LoRA GRPO。actor 使用 Transformers、原生 FSDP2 和专家并行（EP）训练，rollout 使用 vLLM‑Ascend 采样。两端使用同版本的未量化 BF16 基模，冻结基模，只更新 LoRA。保留模型定义要求的 FP32 参数、整数路由表和其他必要 buffer。

| 项目 | 要求 |
|---|---|
| 硬件 | 4 台 Ascend A3，每台 16 张 NPU；历史日志中每卡可见显存约 61.3 GiB。每台作业可用 CPU 主存上限为 800 GiB。 |
| 模型 | 支持从本地 BF16 checkpoint 启动。4 层减层模型用于功能和数值验证，全层 Flash 用于资源和端到端验收。 |
| 数据 | 支持本地训练集路径。可用带 `question`、`answer` 字段的 GSM8K 格式数据验证 GRPO。 |
| 软件环境 | 对齐远端 vLLM 0.28.x 与实际使用的 vLLM‑Ascend 分支。验收记录包含 Twinkle、vLLM、vLLM‑Ascend 的提交及 Transformers、PEFT、CANN 版本。 |

## 2. 首次 base 同步与后续 adapter 发布

**actor 是训练策略的权重来源。首次采样前由 actor 向 rollout 发布一次完整 BF16 base；此后每次策略更新只发布 adapter。** vLLM 默认启动时可以从模型目录加载权重。启动时的磁盘加载和首次 actor → rollout 发布是两个独立动作。

| 时点 | 必须发生的行为 |
|---|---|
| 创建组件 | actor 加载基模并挂载 LoRA。rollout 启用 LoRA，支持配置的 rank 与目标模块。manager 创建通信通道并记录 base 尚未发布。 |
| 首次采样前 | driver 显式发起同步。actor 导出冻结的 BF16 base，所有目标 worker 按各自分片完成加载。若初始 adapter 已有非零增量（例如从 checkpoint 恢复），还要发布并激活该 adapter，才能开始采样。 |
| 每次训练更新后 | optimizer 只更新目标 adapter。actor 发布该版本的 LoRA A/B 和解释它们所需的配置，如目标模块、rank、alpha。正常迭代不合并或重传整模。 |
| 发布完成 | 每次成功同步后 manager 的计数加一。发布 adapter 时，所有目标 worker 完成加载，sampler 的默认采样请求选中该 adapter。串行 driver 发起每批采样时记录训练步和当前同步计数。 |
| 失败、重试或副本重建 | 发布失败时版本号保持原值，driver 中断本轮流程。重试成功后才能开始下一批采样。串行作业使用固定 worker。worker 退出时从 checkpoint 重启作业，按初始化顺序重新同步 base 和已恢复的 adapter，再采样。 |

## 3. 组件要求

**训练与 checkpoint。** 复用基线已有的 DSV4 EP + FSDP2 + LoRA 训练能力，先挂 adapter，再创建 optimizer。可核对训练参数名、数量和实际 dtype；反向传播后基模保持冻结。验证 BF16/FP32 混合参数在 PEFT 包装后的 FSDP 分组，以及变长 GRPO 样本在不同 rank 上的集合通信一致性。保存 adapter、配置及对应基模标识；支持续训时一并保存恢复所需的 optimizer、scheduler 和步数状态。

**模型专用 converter。** 根据模型类型、接收后端和发布内容自动选择转换器。manager 负责选择接收格式，模型命名与布局规则集中在 converter。首次 base 发布需处理 HF 运行时名称、vLLM‑Ascend checkpoint 名称及融合专家矩阵的拆分。后续 adapter 发布需处理 A/B 的目标模块名和分片。若训练 routed experts，还需按全局 expert ID 还原 EP 分片，正确对应 gate、up、down 三个投影。colocate 和 standalone 使用同一套转换规则；若走已有 naive 路径，也应按接收端选择格式。

**采样与 GRPO。** actor 与 rollout 使用同一 tokenizer、DSV4 对话模板和生成设置。采样返回 response token IDs、对应的旧策略 logprob 及终止信息，训练侧按同一 token 位置构造 mask，计算 reward、组内 advantage 和 GRPO loss。无论使用同卡 IPC 还是跨机同步，下一轮默认采样都必须激活刚发布的 adapter。

**内存。** 全层 BF16 基模约 529 GiB。当前基线的 native FSDP EP 加载源会在切分前克隆完整 CPU state dict，原权重和快照重叠估算约 1,058 GiB，超过单机 800 GiB 预算。全层加载需要消除这一重叠，采用节点内 source rank 加载并复用 EP 快照的 CPU 存储。验收覆盖初始化、训练、权重同步、休眠唤醒和保存的实际峰值，并计入 pinned memory 与实际使用的共享内存。`/dev/shm` 和 Ray object store 的额度按部署配置与测量记录。

## 4. 部署方式

| 方式 | 目标与配置 |
|---|---|
| **Colocate，同卡分时** | actor 与 rollout 共用 NPU，按采样、训练、同步的顺序分时运行，同物理设备之间直接 IPC。4 层可用 rollout TP8、PP1 验证。冻结 base 在只发 adapter 的迭代中须保持有效；若 sleep 策略丢弃了 base，须先恢复它。 |
| **Standalone，2 台训练 + 2 台推理** | actor 使用 32 卡，EP 可选 16 或 32。推理侧每台由一个 sampler 管理 16 卡，优先评估 vLLM 内部 TP8 × DP2、EP16、PP1。两个内部 DP rank 共同参与专家并行，都要获得并激活同一 adapter 版本。actor 到 rollout 使用跨机传输。 |
| **可选的 PP 布局** | TP8 × PP2 是另一种单实例跨 16 卡的布局。采用该方案时另验收各 PP 阶段的 KV cache 初始化、权重投递和加载确认。PP 不作为 4 层 LoRA 或 EP 方案的前置条件。 |

## 5. 验收标准

1. **BF16 基线一致。** 固定 checkpoint、输入 token IDs 和上下文，关闭 LoRA，比较 actor 与 rollout 在相同位置的 logprob。记录 BF16 内核差异对应的容差。另在首次 base 同步后检查代表性 attention 权重和按全局 ID 选取的专家权重，按 TP/EP 布局还原后与 actor 对照。
2. **只更新 LoRA。** 用非零训练信号完成一次更新，核对基模未变、目标 A/B 有预期变化、optimizer 状态仅属于目标参数。若启用专家 LoRA，覆盖不同 EP rank 持有的专家。
3. **发布的 adapter 实际生效。** 对同一固定输入，比较裸基模、文件加载已知非零 adapter、在线同步同一 adapter 三组 logprob。后两组应在约定容差内一致，并在选定样例上与裸基模可区分。再发布另一份不同 adapter，验证所有副本均切换。同步日志和版本号作为辅助证据。
4. **4 层 GRPO 闭环。** 用本地数据完成至少两次策略更新，覆盖首次 base 发布、训练后 adapter 发布、下一轮采样、adapter 保存与恢复。分别记录 colocate 和目标 standalone 布局的结果。
5. **全层资源与运行。** 在每机 800 GiB CPU 主存和实际 NPU 显存限额下完成加载、采样、反向、optimizer step、adapter 发布和发布后的采样。记录主存、HBM、共享内存峰值，以及 rollout、训练和同步耗时。

## 6. 已有证据与待定项

- **可复用基础。** 基线已有 [DSV4 LoRA 训练示例](../cookbook/transformers/ep_fsdp2_lora_deepseek_v4.py)、[通用 LoRA GRPO](../cookbook/rl/grpo/grpo.py)、[checkpoint manager](../src/twinkle/checkpoint_engine/manager.py) 和 [vLLM sampler](../src/twinkle/sampler/vllm_sampler/vllm_sampler.py)。实现时重点对齐在线导出与 EP-aware 保存的语义，并补齐 direct IPC 接收后默认采样请求的 adapter 激活。
- **4 层实验记录。** 现有全参 colocate 日志确认第一次发布、第二轮采样、第二次 optimizer step 和 13/13 个模型分片写出。同期出现 `AscendUnquantizedFusedMoEMethod: Failed to load weights`，专家权重的最终数值仍需单独核对。本记录作为 BF16 运行与传输基线，LoRA 更新和激活按上述标准另行验收。
- **评审待定。** 首版 LoRA 训练目标是否包含 routed experts，具体 rank/alpha，以及全层部署优先验收 colocate 还是 2+2 standalone。建议先用单个 attention 投影验证 adapter 发布，再按选定训练范围覆盖专家；全层 BF16 + LoRA 的单机 16 卡 rollout 容量与吞吐以实测为准。
