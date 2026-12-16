# Twinkle CS 多租户 GPU 弹性伸缩方案

评审稿 · 2026-12-16 · Twinkle 源码基线 `4f28d645`

平台用一个常驻的 Java 控制器管理租户队列、额度和 GPU worker Pod。每个 Twinkle 服务拥有独立的 Ray 集群，多个租户可共享该服务。CPU 侧始终保留请求入口和调度能力。GPU 侧允许缩到零。首个作业由平台先备卡再下发，运行期间由 Twinkle 根据实际负载申请增量资源。

本文的“零”指 GPU worker Pod 为零。模型实例退出只会把 GPU 归还 Ray。GPU Pod 终止后，Kubernetes 才能将独占设备重新分配给其他 Pod。宿主机扩缩由基础设施平台负责。

## 1. 架构与职责边界

```mermaid
flowchart TB
    U[租户] -->|提交作业和查询状态| J
    subgraph Platform[平台常驻 CPU 服务]
        J[Java 控制器]
        DB[(作业队列与预留记录)]
        Q[配额服务与资源视图]
        J <--> DB
        J <--> Q
    end
    J -->|创建和监听资源| K[Kubernetes API]
    K --> H
    K --> E[CPU Job 执行 Twinkle Client]
    K --> W
    subgraph H[每个服务一个常驻 CPU Head Pod]
        G[Twinkle Gateway 与 Router]
        C[TrainingController 与 SamplerController]
        R[Ray Head]
        A[平台 Ray 状态适配服务]
        G --> C
        C -->|申请和释放 placement group| R
        A --> R
    end
    E -->|创建会话、训练和采样| G
    J -->|查询实例和增量需求| G
    J -->|查询节点并协调排空| A
    subgraph W[零至多个 GPU Worker Pod]
        N[Ray Worker]
        M[Trainer 或 Sampler 运行时]
        N --> M
    end
    N -->|注册资源| R
    R -->|调度计算| N
```

图中为目标部署。Java 负责决定创建、删除哪个 Pod。Twinkle 负责决定创建、复用、关闭哪个模型实例。Ray 根据申请和约束分配设备。三者分别以 Pod UID、实例 ID 和 placement group ID 标识资源。

| 组件 | 负责的决策和状态 | 接口边界 |
|---|---|---|
| Java 控制器 | 多租户公平排队、准入、容量缺口、任务下发、定向删除、异常恢复 | 通过 Kubernetes API 管理 Pod 和 Job。通过内部 HTTP 查询运行状态。每组 worker 只有这一个伸缩控制方 |
| 平台配额服务 | 租户授权总额、作业预留、追加额度和结算 | 按唯一申请 ID 原子预占、确认和撤销 |
| Twinkle Server | 模型规格、会话绑定、LoRA 槽位、采样并发、空闲清理 | 通过 Ray 使用设备，向平台提供实例及资源需求。无需 Kubernetes 写权限 |
| Ray 状态适配服务 | 将当前 Ray 版本的节点、任务、actor 和资源预留信息转换为平台可读数据 | 运行在 head 侧，提供查询与经验证的排空操作。调度决策留在 Java |
| CPU 作业执行器 | 运行用户的 SFT 或 RL 客户端工作流，保存结果和释放会话 | 使用 Twinkle 服务地址。通过 jobId 关联 trainingId |
| Kubernetes | 根据 Pod 资源请求、节点条件调度容器并处理终止 | Pod Running、Ray 注册、模型 READY 分别观测 |

第一版使用平台已有服务记录和直接管理的 worker Pod。无需新增 TwinkleCluster CRD。若后续引入 KubeRay，应整体移交 worker 生命周期管理，避免两个控制器同时写入。

## 2. 现有能力与开发清单

“已有”指本次源码核对可见的行为。平台现网能力尚待联调确认。表中的 P0 用于首次部署和按作业备卡，P1 用于安全自动缩容，P2 用于运行中的按需追加容量。

| 范围 | 已有能力及依据 | 待开发或验证 | 责任方 |
|---|---|---|---|
| 服务启动 | [Launcher](../twinkle_cs/server/src/twinkle_server/launcher/server_launcher.py) 连接 Ray、启动 Serve、初始化实例池并发布 Gateway | P0 验证 CPU-only 启动、就绪探针及控制面调度约束 | Twinkle、平台 |
| Trainer | [训练池](../twinkle_cs/server/src/twinkle_server/model/pool/controller.py) 按模型和训练模式复用实例，容量不足时新建，最后一个会话清理后可回收非常驻实例 | P0 暴露按规格划分的可用槽位、绑定关系和启动状态，避免共享 LoRA 重复备卡 | Twinkle |
| Sampler | [采样池](../twinkle_cs/server/src/twinkle_server/sampler/pool/controller.py) 按并发扩实例，按空闲时长回收，已有内部 diagnostics | P2 暴露新增实例需求、取消和超时，明确共享 sampler 追加额度归属 | Twinkle、平台 |
| 设备分配 | [DevicePool](../twinkle_cs/server/src/twinkle_server/resources/allocation.py) 支持设备申请、节点标签约束、限时等待和释放 | P2 无合适在线节点时仍能登记需求。当前代码可能在创建 placement group 前失败 | Twinkle |
| 常驻组件 | [Sampler Actor](../twinkle_cs/server/src/twinkle_server/sampler/pool/actor.py) 和 [Training Actor](../twinkle_cs/server/src/twinkle_server/model/pool/actor.py) 使用 CPU | P0 固定 Controller、Gateway、Router、Processor 及其常驻依赖到 CPU 节点，验证重启后仍满足约束 | Twinkle |
| 资源查询 | [Gateway](../twinkle_cs/server/src/twinkle_server/gateway/twinkle_handlers.py) 有健康检查和全局 LoRA 容量查询 | P0 实现按节点汇总的 Ray 状态查询，关联 Pod UID。P1 实现并验证排空协议 | 平台 |
| 作业及 Pod | Kubernetes 提供 Pod、Job 的创建、查询、监听和删除能力 | P0 接入持久队列、配额、执行器及对账。P1 定向回收并处理失败 | Java 平台 |

## 3. 首次部署

```mermaid
sequenceDiagram
    participant P as 平台用户
    participant J as Java 控制器
    participant K as Kubernetes
    participant H as Ray Head
    participant T as Twinkle Server
    P->>J: 创建服务，提交模型和资源池规格
    J->>J: 保存 clusterId、配置版本和池上限
    J->>K: 创建配置、服务地址和 CPU 工作负载
    K->>H: 启动零 GPU 的 Ray Head
    K->>T: 启动同 Pod 的 Server 容器
    T->>H: 等待 Ray 可连接，初始化 Ray Serve
    T->>T: 初始化 Processor、实例池、Router 和 Gateway
    J->>T: 检查服务和控制器就绪
    J->>H: 经适配服务核对控制面位置
    J-->>P: 返回服务地址，GPU worker 为零
```

部署时为每个服务提供独立的 Ray 注册地址和 Twinkle HTTP 地址。Head 通过单副本工作负载运行，配置、模型目录和检查点存储按服务挂载。Ray 管理接口仅允许平台侧访问。单 head 方案下需单独验证故障恢复，内存状态不能作为训练恢复承诺。

两个模型池均使用应用层的 `args.min_replicas: 0`，按业务配置 `max_replicas` 和 `idle_timeout_s`。保留控制面副本。现有 [异步 RL 示例](../cookbook/client/async_rl/server_config.yaml) 需要按此调整后再验证冷启动。首次任务必须通过平台入口提交。直接绕过队列请求零卡集群时，当前 Twinkle 仍可能报容量不足。

节点角色分两层配置。Kubernetes 负责把 Pod 放到合适的宿主机。Ray 标签负责在集群内选择节点。控制面 Actor 使用硬约束选择 control；模型应用通过已有的 node_selector 选择 compute。训练和采样需要隔离时，可再细分 trainer 与 rollout。共享池中同一 Pod 可以同时承载两个角色。

## 4. 任务弹性范围、首次下发与扩容

### 4.1 作业准入与运行边界

以下是平台新增契约。每份作业按角色声明运行期最少和最多实例数，资源规格由平台目录解析。最小值决定能否启动及运行期间保留多少容量，最大值是允许扩到的上限。平台只预占获批的容量。作业结束后解除该作业的保底，集群可继续缩到零。

例如租户提交一份使用独占实例的 RL 作业，调用 `POST /jobs`，其中 trainer-8g 每实例单机 8 卡，rollout-4g 每实例单机 4 卡。

```json
{
  "clusterId": "c1",
  "workflow": "rl",
  "model": "Qwen3.5-4B",
  "idempotencyKey": "rl-001",
  "elasticity": {
    "trainer": {"profile": "trainer-8g", "minInstances": 1, "maxInstances": 1},
    "sampler": {"profile": "rollout-4g", "minInstances": 1, "maxInstances": 4}
  }
}
```

该作业启动需要 12 卡，最大 24 卡。假设租户扣除其他作业后可给本作业 18 卡，在布局和池上限允许时最多运行 1 个 trainer 和 2 个 sampler，共 16 卡。余下 2 卡无法再容纳一个 sampler。若只剩 10 卡，整单排队，避免占着 trainer 等待 rollout。

| 阶段 | 控制规则 |
|---|---|
| 提交 | 校验角色、规格和整数范围 0 ≤ minInstances ≤ maxInstances。必需角色下限至少为 1。SFT 可省略 sampler。若最小规格超过硬上限或无匹配模板，拒绝并返回原因 |
| 首次准入 | 对所有必需角色一起预留最低容量。临时额度不足则保持 QUEUED。确认最低容量可调度后再下发 |
| 运行中 | 按实际需求增配，同时检查作业上限、模型池余量、租户额度、平台池上限和节点布局。已批准但仍在启动的实例计入上限。达到上限后抑制新增申请，保留现有任务并记录阻塞原因 |
| 缩容 | 计划缩容不得低于所有活跃作业承诺的容量。故障跌破下限时优先恢复并标记 DEGRADED。作业结束或取消并清理后撤销保底 |

**实现边界。** 当前 Twinkle 的 min_replicas 和 max_replicas 是实例池级约束。单个训练会话绑定一个 trainer，第一版固定其训练规格及实例数；新增 trainer 主要承接新会话。运行中在线改变同一训练的并行规模不在本方案内。独占作业的实例保底需要 Twinkle 按 jobId 绑定实例并在空闲清理时检查有效租约。此能力落地前平台只能保留 worker 容量，不能承诺模型常驻。

共享 LoRA 按会话槽位预留，共享 sampler 按池统一伸缩。共享场景不直接相加各作业的物理卡数，未实现独占绑定时应拒绝独占实例保证。平台需将每个角色的 minInstances、maxInstances、已批准数、就绪数、启动中数量及限制原因返回给作业查询方。

### 4.2 零到首批 worker

下面用单卡 trainer 和单卡 sampler 同时就绪的 RL 作业举例。每个 worker 一张卡。SFT 只申请其训练规格所需容量。

```mermaid
sequenceDiagram
    participant U as 租户
    participant J as Java 控制器
    participant Q as 队列与配额
    participant K as Kubernetes
    participant R as Ray 集群
    participant E as CPU 执行 Job
    participant T as Twinkle
    U->>J: 提交 RL 作业
    J->>Q: 持久化 jobId 和资源规格
    J-->>U: 返回 jobId，状态 QUEUED
    J->>Q: 公平选单，按 jobId 原子预留额度
    alt 额度不足
        Q-->>J: 保留排队，继续调度其他租户
    else 准入成功
        J->>K: 按缺口创建两个单卡 Pod
        K->>R: worker 加入并注册设备及标签
        J->>R: 经适配服务确认两个 worker 可调度
        J->>K: 按 jobId 创建唯一执行 Job
        K->>E: 启动客户端脚本
        E->>T: 创建训练会话并发起采样
        T->>R: 申请资源并部署 trainer 与 sampler
        T-->>E: 完成会话初始化和采样
        E-->>J: 上报会话、进度与结果
    end
```

Java 依租户轮询选单，租户内按提交顺序处理，长时间无法满足的作业单独标明原因。作业首次下发前检查模型规格、租户限额和 worker 模板。给每次执行分配唯一的 jobId 与 attempt，控制器重启后先查已有 Job 和训练会话，再决定是否启动新尝试。客户端可复用 [GRPO 示例](../cookbook/client/async_rl/client_orchestrated_grpo.py)。

### 4.3 从一个扩到多个

新增作业沿用首次准入流程。已经运行的 RL 作业可能因采样并发增加产生额外需求，Java 队列看不到这类变化。P2 由 Twinkle 在决定新建实例时先登记 demandId，平台批准后再进行该实例的资源申请。对首批已预留的容量沿用原 reservationId，防止重复扣费。租户额度为硬限制时，即使有空闲 GPU 也必须先获得授权。

容量规划按以下顺序执行。

1. 检查可复用的实例和槽位。全参训练每实例一个会话，LoRA 可共享。多个并发作业需原子登记槽位预留，并由 Twinkle 最终确认绑定。已有槽位不会产生新增 GPU 需求。
2. 对剩余实例逐个匹配设备类型、每节点卡数、CPU、标签和放置条件。先匹配已注册的可用资源，再扣除已为该需求分配的启动中容量。一个单机 8 卡申请不能由两台 4 卡 worker 满足。
3. 仅对剩余缺口创建 Pod。对每条需求保存已关联的 Pod UID，防止重复轮询重复创建。启动超时后先核对 Pod 和 Ray 注册结果，再撤销或重试。无匹配模板、平台无空闲设备和租户额度不足分别上报。
4. 取消或超时后撤销未使用的需求，重新计算共享实例和 Pod 是否仍有其他消费者。不要因一个租户取消而销毁仍在使用的实例。

## 5. 缩容与归零

```mermaid
sequenceDiagram
    participant T as Twinkle 实例池
    participant R as Ray 与状态适配服务
    participant J as Java 控制器
    participant K as Kubernetes
    participant Q as 平台资源账本
    T->>R: 关闭空闲实例并释放 placement group
    J->>R: 查询节点占用和状态完整性
    J->>J: 核对等待需求、保底容量与连续空闲时间
    J->>R: 请求指定 nodeId 停止接受新调度
    alt 无法确认排空或仍有占用
        R-->>J: 返回阻塞原因
        J->>J: 保留 Pod，后续重新评估
    else 已阻止新调度且确认排空
        R-->>J: 确认 nodeId 和排空状态
        J->>K: 校验集群归属，携带 UID 前置条件删除 Pod
        K-->>J: 确认原 UID 已删除
        J->>Q: 更新资源视图，结算对应物理占用
    end
```

Twinkle 先回收计算实例。Sampler 按实例无在途请求的持续时间判断。Trainer 等会话释放或过期且操作结束后清理。共享 LoRA 实例只释放部分槽位时，GPU 仍被保留。平台从整个 worker 空闲时开始独立计时，例如连续空闲 5 分钟进入候选，实际取值以冷启动耗时和业务需求为准。

**自动删除的上线门槛是能可靠阻止 Ray 再调度。** 进入排空前必须核对 actor、task、placement group 及需要保留的对象引用等占用。禁止新调度后再次核对，并保持限制直至删除。单次空闲快照和 Kubernetes readiness 均不足以保证安全。若 head 不可达、查询截断、节点身份变化、状态过期或排空能力未验证，停止自动删除。排空中出现新需求时，只有确认解除排空后才可重新分配，否则以其他节点承接。

N → 1 和 1 → 0 使用同一流程。最后一个 Pod 删除前还要确认保底值为零，CPU 控制面仍可服务。删除整个 Twinkle 服务时先停止准入、处理存量任务和 worker，最后删除 head 及 Service。

## 6. Java 如何获取信息

| 数据 | 查询方式 | 用途与限制 |
|---|---|---|
| 租户、作业、预留、额度 | 平台数据库和配额服务 | 记录 jobId、attempt、tenantId、clusterId、reservationId 和需求状态 |
| Pod、CPU Job | Kubernetes Java Client 的 List 与 Watch，定期全量核对 | 以 Pod UID 辨别重建。通过 Downward API 注入 UID 并登记到 Ray 节点身份中 |
| 节点、actor、task、placement group | head 侧适配服务封装 Ray State API 及资源查询 | 需要固定 Ray 版本并校验截断和部分失败。按节点获取资源，不能用集群 GPU 总数推断节点空闲 |
| 服务健康、全局 LoRA 容量 | 已有 Gateway 的 /twinkle/healthz、/twinkle/healthz/deep、/twinkle/capacity_info，前缀取决于部署 | 全局 LoRA 数量不足以定位具体 worker 或判断可删性 |

### 6.1 当前可调用的 Twinkle Gateway 接口

下表路径相对于 Gateway 的 route_prefix。使用仓库异步 RL 示例时，完整路径形如 `GET /api/v1/twinkle/capacity_info`。各环境沿用现有鉴权配置。接口依据 [Gateway 路由](../twinkle_cs/server/src/twinkle_server/gateway/twinkle_handlers.py) 和 [响应模型](../src/twinkle/protocol/types/server.py)。

| 方法与相对路径 | 调用方与时机 | 结果及使用边界 |
|---|---|---|
| GET /twinkle/healthz | Java 检测入口存活 | 200，返回 `{"status":"ok"}`，仅说明入口可响应 |
| GET /twinkle/healthz/deep | Java 首次部署与故障诊断 | 返回 healthy 和按模型聚合的 models。训练模型探测失败返回 503。不能据此判断 sampler 和 GPU 容量 |
| GET /twinkle/get_server_capabilities | 执行器下发前 | 获取 supported_models 和 protocol_version，检查模型是否可用 |
| GET /twinkle/capacity_info | Java 评估 LoRA 容量 | 返回 max_loras、used_loras、free_loras。全局快照无法预留指定实例槽位 |
| GET /twinkle/status | 平台诊断 | 返回 resources 和 cleanup，反映资源计数与清理状态，缺少逐节点占用 |
| POST /twinkle/create_session、/twinkle/session_heartbeat | 执行器通过 SDK 建立和维持会话 | 使用 SDK 管理会话标识与心跳，避免排队期间提前创建业务会话 |
| POST /twinkle/retrieve_future、/twinkle/cancel | 执行器查询或取消异步请求 | 以 request_id 关联请求。取消单次请求后仍须核实训练会话和资源是否已释放 |

### 6.2 Java 与平台已有系统的对接契约

以下为建议的逻辑接口，具体路径可映射到已有平台服务。Kubernetes 操作由 Java Client 调用。其余接口均待平台确认或实现。

| 调用方向 | 动作 | 输入、输出和重试规则 |
|---|---|---|
| 租户 → Java | POST /jobs | 提交 clusterId、模型、工作流、elasticity（见 4.1）和幂等键。租户从认证身份解析。返回 202、jobId 和 QUEUED。同租户同键同载荷返回原作业 |
| 租户 → Java | GET /jobs/{jobId}、POST /jobs/{jobId}/cancel | 返回状态、attempt 和阻塞原因。取消进入 CANCELLING，停止新下发，通知执行器清理；确认完成后进入 CANCELLED |
| Java → 配额服务 | PUT /reservations/{reservationId} | 按 tenantId、jobId 或公共池、demandId、资源数量原子预占，返回 HELD 或额度不足。重复调用不得重复扣减 |
| Java → 配额服务 | PUT /reservations/{reservationId}/state | 带版本更新为 COMMITTED 或 RELEASED。执行开始确认占用，撤单或结束时结算。已释放记录禁止因迟到的确认而复活 |
| Java → Kubernetes | 创建、List/Watch、查询和删除 Pod、Job | 使用 clusterId 和唯一申请标识定位对象。创建超时先查询。删除时校验归属及 UID。Watch 中断后重新同步 |
| 执行器 → Java | PUT /jobs/{jobId}/attempts/{attempt}/status | 上报序号、trainingId、阶段、失败原因和结果地址。忽略重复或旧 attempt 事件，Job 状态用于交叉核对 |
| Java → 平台资源视图 | PUT /clusters/{clusterId}/workers/{podUid} | 按 Pod UID 和事件版本更新启动中、已注册、释放中、已删除及 GPU 数。旧事件不得覆盖删除终态 |

### 6.3 待开发的内部协议

以下接口由 Java 调用。Ray 适配服务负责前两项，Twinkle 管理端负责实例、槽位和资源需求接口。所有路径均为拟议契约。

| 提供方与接口 | 最小字段与行为 |
|---|---|
| 平台适配服务 GET /internal/ray/workers | clusterId、nodeId、podUid、labels、每节点资源、占用明细、observedAt、complete。缺失或不完整时禁止缩容 |
| 平台适配服务 POST /internal/ray/workers/{nodeId}/drain | 接收 podUid 和 operationId，幂等返回排空进度。只有底层已禁止新增调度且核验无占用才返回 DRAINED。该接口需验证实际 Ray 版本能力 |
| Twinkle GET /internal/instances | instanceId、角色、模型与模式、状态、槽位、节点列表、placementGroupId。Java 用于判断复用和定位占用 |
| Twinkle GET /internal/resource-demands | demandId、reservationId、来源作业或共享池、规格、数量、截止时间、状态。可通过全量查询恢复漏掉的事件 |
| Twinkle PUT /internal/resource-demands/{id}/decision | 平台按版本幂等写入批准、拒绝或撤销。Twinkle 校验需求仍有效，超时后拒绝迟到的批准 |

内部接口只允许平台授权身份调用。按服务和租户隔离查询结果。共享 sampler 的额外物理容量第一版归集群公共池预算，租户用量单独统计，避免将整张卡重复记到多个租户。若需硬隔离，应设置独立池和强制放置约束或使用独立 Ray 集群。

### 6.4 联调样例与状态约束

**P0 查询可复用实例。** Java 调用 Twinkle 的 `GET /internal/instances?clusterId=c1`。以下示例中已有一个空闲 LoRA 槽位。

```json
{"clusterId":"c1","complete":true,"instances":[
  {"instanceId":"i1","role":"trainer","model":"Qwen3.5-4B","mode":"lora",
   "state":"READY","capacity":2,"bound":1,"reserved":0,"version":5,
   "nodeIds":["n1"],"placementGroupId":"pg1"}
]}
```

为避免并发抢占，拟由 Twinkle 新增 `PUT /internal/instances/{instanceId}/slots/{reservationId}`。Java 提交 jobId、expectedVersion、expiresAt，Twinkle 原子检查版本和剩余容量，返回 HELD。执行器创建训练时透传 reservationId，服务端在同一临界区内将预留转为绑定。未绑定时可通过 DELETE 同路径撤销，已绑定时走训练会话释放流程。若首版尚未接入槽位预留，快照仅用于估算，实际创建结果以训练池为准。

**P1 安全删除。** Java 调用适配服务 `GET /internal/ray/workers?clusterId=c1`。下例展示一个空闲候选。示例时间用于联调，实际以采样时间判定是否过期。

```json
{"clusterId":"c1","observedAt":"2026-12-16T10:00:00Z","complete":true,
 "workers":[{"nodeId":"n2","podUid":"p2","labels":{"role":"rollout"},
 "gpuTotal":1,"gpuAvailable":1,"activeActors":0,"activeTasks":0,
 "placementGroupIds":[],"state":"IDLE"}]}
```

达到空闲阈值后调用 `POST /internal/ray/workers/n2/drain`，请求体如下。

```json
{"clusterId":"c1","podUid":"p2","operationId":"drain-42"}
```

返回 202 和 DRAINING。Java 以相同请求重试查询该操作，直至返回 200 和下列确认。若节点不匹配或已重新注册，返回 409，重新选取候选。排空超时保留 Pod 并告警，继续对账。

```json
{"operationId":"drain-42","nodeId":"n2","podUid":"p2","state":"DRAINED","schedulingBlocked":true}
```

**P2 追加容量。** Java 调用 Twinkle 的 `GET /internal/resource-demands?clusterId=c1` 获取未结需求及近期终态。以下为公共采样池追加一个单卡实例的申请。

```json
{"clusterId":"c1","complete":true,"demands":[
  {"demandId":"d7","version":3,"state":"PENDING","owner":{"poolId":"shared-rl"},
   "role":"sampler","numNodes":1,"gpuPerNode":1,"cpuPerNode":4,
   "nodeSelector":{"role":"rollout"},"reservationId":null,"expiresAt":"2026-12-16T10:05:00Z"}
]}
```

Java 预占额度、确认容量可用后调用 `PUT /internal/resource-demands/d7/decision`。对于已在首单预占的需求，应复用原预留并跳过重复扣额。

```json
{"operationId":"approve-7","expectedVersion":3,"decision":"APPROVED","reservationId":"r7"}
```

响应示例为 `{"demandId":"d7","version":4,"state":"APPROVED"}`。Twinkle 取得实际资源后更新为 FULFILLED。拒绝、取消、超时分别记录 REJECTED、CANCELLED、EXPIRED。批准后尚未完成的申请撤销时，先确认资源申请已清理再释放预留。已完成的申请走实例释放流程。

### 6.5 统一异常处理与权限

以下约定适用于新增接口。读取携带 clusterId，服务端校验调用身份和集群归属。管理端采用平台服务认证，排空和审批仅授权控制器。时间使用 UTC。Java 对快照设置最大有效期；若 complete 为 false、超时或字段缺失，暂停依赖该数据的删除和新增授权。

| 情况 | 调用方处理 |
|---|---|
| 400、401、403 | 修正参数或权限，记录原因，停止自动重试 |
| 404 | 核对资源身份和终态。排空记录丢失时禁止据此删除 Pod |
| 409 | 版本、身份或幂等键冲突，重新读取并计算。相同操作 ID 和相同载荷优先返回原操作结果 |
| 429、503、网络超时 | 有界退避重试。对写操作使用原幂等键查询或重放。超出期限后进入对账 |
| 查询成功但数据不完整 | 维持现有资源，记录采集异常，等待完整快照 |

## 7. 故障恢复与验收

Java 持久化作业、预留关系和排空操作。启动时重新列出 Kubernetes 资源，核对 Ray 注册和 Twinkle 绑定。按原 operationId 恢复未完成步骤。作业结算释放逻辑预留，物理占用按原 Pod UID 删除确认结算，两个口径分开展示。

| 验收场景 | 通过标准 |
|---|---|
| P0 零卡部署与首次 SFT | 无 GPU 时 Gateway 可用。一个单卡作业创建一个 worker，注册后只启动一次执行 Job |
| P0 多租户并发与重启 | 两个租户竞争最后一份额度，不超额。Pod 注册延迟或 Java 重启不重复建 Pod、扣额、下发任务 |
| P1 定向缩容 | A 持续训练，B 结束 rollout。只删除 B。排空期间到来的新申请不会落到 B |
| P1 共享负载与故障 | 一个 LoRA 会话退出或 head 查询失败时保留仍在用或状态未知的 Pod |
| P1 缩零再唤醒 | 最后一个任务结束后 GPU Pod 归零，CPU 入口可用；下一份作业完成冷启动，账本一致 |
| P2 弹性范围 | 12～24 卡示例中，10 卡时排队，18 卡时最多分配 16 卡。并发申请不越界，运行中保留最低容量，结束后可缩零 |
| P2 运行中追加容量 | 采样峰值触发增量申请，按额度只建所需 Pod。取消、超时和迟到响应均不重复预留 |

联调记录排队时间、Pod 创建到 Ray 注册耗时、实例加载耗时、排空耗时和账实差异。先验证首单路径，再开放定向删除，最后接入运行中追加资源。

参考 [Ray State API](https://docs.ray.io/en/latest/core/api/state.html)、[Ray 标签调度](https://docs.ray.io/en/latest/ray-core/scheduling/labels.html) 和 [Kubernetes GPU 调度](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)。
