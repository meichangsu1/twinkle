# Twinkle 服务 GPU 弹性伸缩方案

评审稿 · 2026-12-17 · Twinkle 源码基线 `62d0f8c9`（`serverless` 分支）

## 0. 背景与目标

一个模型部署一个 Twinkle 服务，所有用户共用。用户提交的训练任务先进入 Java 程序（api-twinkle-server）的任务队列，出队后才开始训练。目标：

- 队列里有任务、GPU 不够时，GPU worker Pod 从 0 扩到 1，再按需扩到 N，最多扩到部署时指定的上限。
- 达到上限后，新任务在队列里排队。
- 任务陆续结束后逐步缩容，最终缩到 0。CPU head（请求入口和控制面）始终保留。

集群不允许安装 KubeRay，GPU worker Pod 由 Java 程序创建和删除。约束：**Twinkle 不包含平台专有逻辑**，不感知 Java、不调用 Kubernetes API。Twinkle 只做对任何 Ray 伸缩方案都有用的通用改进。

本文的"零"指 GPU worker Pod 数为零。宿主机的扩缩由基础设施平台负责，不在本文范围内。

## 1. 总体思路

**一句话：Java 程序把 GPU worker Pod 当作一个按需伸缩的 Pod 池来管理，任务只在池里有空槽位时才出队；Twinkle 只在已有的 GPU 上建实例、跑训练，用完就释放。**

Pod 池由四个参数控制（详见第 2.2 节）：每个 Pod 承载的任务数 `slots`、最少保留的 Pod 数 `corePods`（默认 0）、最多 Pod 数 `maxPods`（即原来的并发上限）、Pod 空闲多久后回收 `keepAlive`。规则如下：

1. **有空槽位才出队。** 只有已就绪的 Pod 上还有空槽位时，任务才出队。GPU 没有就绪时任务留在队列里，保持 PENDING，不会因为冷启动失败。
2. **先扩容，到上限才排队。** 有任务在等、Pod 数小于 `maxPods` 时就建 Pod；Pod 数达到 `maxPods` 后，新任务排队，与原来并发上限的含义一致。
3. **启动中的 Pod 也计入池大小。** 建 Pod 要经过调度、拉镜像、注册 Ray，需要几分钟，也可能因为没有 GPU 一直建不出来。把启动中的 Pod 算进去，避免重复创建；超过 `startTimeout` 还没就绪就删除并退避。
4. **空闲超过 `keepAlive` 才回收，先排空再删除。** "空闲"以 Ray 报告为准：任务在 Java 里结束不等于 GPU 已释放，要等 Twinkle 关闭节点上的实例、删除 placement group。删除前先调用 Ray 的排空接口，由 raylet 原子地确认节点空闲，被拒绝就不删，避免和刚出队的任务撞上。回收后 Pod 数不低于 `corePods`。

这样做的结果：任务出队时 GPU 已经就绪，Twinkle 看到的是一个普通的"有空闲节点"的集群，**Twinkle 的资源申请逻辑不用改**。

```mermaid
flowchart LR
    U[用户] -->|提交任务| Q
    subgraph J[Java 程序 api-twinkle-server]
        Q[任务队列]
        RC[GPU Pod 池]
        Q <-->|同一轮内共享快照| RC
    end
    subgraph H[CPU Head Pod（常驻）]
        RH[Ray Head]
        G[Twinkle Server]
        A[Ray 适配服务]
    end
    X[任务执行方：用户客户端或平台]
    K[Kubernetes API]
    W[GPU Worker Pod，corePods..maxPods]

    Q -->|出队，原有开始逻辑| X
    X -->|创建训练、训练、释放| G
    G -->|申请 / 释放 placement group| RH
    A --> RH
    RC -->|GET /state、POST /drain| A
    RC -->|创建、按 UID 删除 Pod| K
    K --> W
    W -->|ray start 注册，带池标签和 Pod UID| RH
```

| 组件 | 负责 | 不负责 |
|---|---|---|
| Java 任务队列 | 原有的任务管理、状态机、API Key 发放、部署登记；**唯一改动是由 Pod 池决定何时出队**（第 2.3 节） | 实例调度 |
| Java GPU Pod 池（新增） | 建 Pod、出队、按 `keepAlive` 回收 Pod、清理异常 Pod | 实例调度、模型生命周期 |
| Ray 适配服务（新增，平台代码） | head Pod 的 sidecar，提供节点列表、空闲时长和节点排空接口 | 伸缩决策 |
| Twinkle Server | 收到创建训练请求后选实例或新建实例，加载模型；训练结束后释放实例和 placement group | Pod 的创建和删除、队列 |
| Kubernetes | 调度 Pod、处理终止 | 感知 Ray 或 Twinkle |

## 2. GPU Pod 池的实现

### 2.1 每轮做什么

每个 Twinkle 服务一个池，由定时任务每 5 到 10 秒调用一次 `reconcile()`。**出队和伸缩在同一轮里、基于同一份快照决定**，避免刚出队的任务要用的节点在同一时刻被删掉。Java 程序多实例部署时，用数据库锁或选主保证同一个服务同时只有一个 `reconcile()` 在跑。

池本身不保存状态，每轮从数据库、Kubernetes、Ray 重新读取，Java 重启后可以直接继续。

```java
/** 每个 Twinkle 服务一个实例，定时调用 reconcile()。 */
class GpuPodPool {
    volatile int corePods = 0;                         // 最少保留的 Pod 数
    volatile int maxPods;                              // 最多 Pod 数，可人工调整
    volatile Duration keepAlive = Duration.ofMinutes(5);   // 空闲多久后回收
    final int slots;                                   // 每个 Pod 承载的任务数
    final Duration startTimeout = Duration.ofMinutes(15);

    void reconcile() {
        RayState ray = adapter.getState();             // GET /state
        if (!ray.complete()) return;                   // 看不清集群状态时什么都不做

        List<V1Pod> pods = k8s.listPods(service, pool);
        int running  = queue.countRunning();
        int pending  = queue.countPending();
        int ready    = ray.aliveNodes(pool).size();    // 已注册、ALIVE、未在排空
        int starting = countStarting(pods, ray, startTimeout);  // 已创建、未注册、未超时

        // 1. 出队：已就绪的 Pod 有空槽位才出队
        int free = Math.min(maxPods, ready) * slots - running;
        if (pending > 0 && free > 0) {
            int taken = queue.dequeue(Math.min(pending, free));  // 原有开始逻辑
            running += taken;
            pending -= taken;
        }

        // 2. 扩容：目标 Pod 数随等待任务增长，直到 maxPods
        int desired = Math.max(corePods,
                Math.min(maxPods, Math.ceilDiv(running + pending, slots)));
        for (int i = ready + starting; i < desired; i++) {
            k8s.createPod(template);
        }

        // 3. 回收：Pod 数超过 desired 时，删除空闲超过 keepAlive 且最久的一个
        if (ready > desired) {
            ray.idleNodes(pool, keepAlive).stream()
               .max(Comparator.comparingLong(Node::idleMs))
               .ifPresent(node -> {
                   if (adapter.drain(node)) k8s.deletePodWithUid(node.podUid());
               });
        }

        // 4. 清理启动超时、Ray 节点已 DEAD、容器已退出的 Pod（第 4 节）
        cleanup(pods, ray, startTimeout);
    }
}
```

几点说明：

- **`desired` 已经算上了 RUNNING 和 PENDING**，所以只有 Pod 多于所有任务需要的数量时才会回收，回收后容量仍不小于 `running + pending`。有 PENDING 时空出来的 Pod 不会被删，而是让下一个任务出队复用。
- **`maxPods` 调小**时，`free` 可能变成负数，不再出队；空闲的多余 Pod 被回收，忙的 Pod 等其上任务结束后再回收。
- **`Math.ceilDiv`** 需要 Java 18 及以上，低版本用 `(a + b - 1) / b`。

### 2.2 参数

| 参数 | 建议值 | 说明 |
|---|---|---|
| `corePods` | 0 | 最少保留的 Pod 数，0 表示空闲时可以缩到 0；服务部署时预先建好。对冷启动敏感时设为 1，保留一个热 Pod |
| `maxPods` | 部署时指定 | 最多 Pod 数，即原来的并发上限；人工调大后下一轮即可扩容 |
| `keepAlive` | 5 分钟 | Pod 空闲多久后回收。越长，紧接着来的任务越可能复用 Pod；越短，越省 GPU |
| `slots` | 读取 Twinkle 配置 | 每个 Pod 同时承载的任务数：LoRA 为 `max_loras`（默认 5，[training.py](../twinkle_cs/server/src/twinkle_server/config/training.py#L130)），全参为 1（[training.py](../twinkle_cs/server/src/twinkle_server/config/training.py#L242-L244)）。希望一个任务独占一个 Pod 时，把 `max_loras` 设为 1 |
| `startTimeout` | 15 分钟 | 覆盖 Pod 调度、拉镜像、`ray start` 注册 |
| `reconcile()` 间隔 | 5–10 秒 | 也是出队的最小间隔 |
| 队列容量 | 不设 | 可选；需要限制排队长度时，超过容量直接拒绝提交 |

### 2.3 对原有队列的改动

| 项目 | 原来 | 改为 |
|---|---|---|
| 出队时机 | `RUNNING < 并发上限` 就出队 | 由 Pod 池在 `reconcile()` 中出队：`RUNNING < min(maxPods, ready) × slots` |
| 并发上限 | 固定数字，可人工调整 | 含义不变，作为 `maxPods`，同样可人工调整 |
| 任务开始逻辑、Key 发放、状态流转、部署登记 | — | 不变 |

## 3. 四种场景下 Java 和 Twinkle 各做什么

| 场景 | 触发 | Java 做什么 | Twinkle 做什么 |
|---|---|---|---|
| 0→1 | 没有 GPU Pod，提交第一个任务 | `desired = 1`，建 1 个 Pod；任务保持 PENDING；Pod 注册到 Ray 后出队 | 收到创建训练请求，没有可用实例，新建实例；placement group 直接落在新节点上；加载模型 |
| 1→N | 任务增多 | `desired` 随 `running + pending` 增长，补齐 Pod；每有 Pod 注册，就出队相应数量的任务 | LoRA 先填满已有实例的 `max_loras` 个槽位，满了再新建实例，每个新实例落在一个空闲节点上；全参每个任务一个实例 |
| 达到上限 | `ready = maxPods` 且槽位已满 | 不再建 Pod；新任务留在 PENDING | 无动作 |
| N→1 | 任务陆续结束 | `ready > desired` 时，排空并删除空闲最久的节点，每轮一个 | 训练释放后，实例上最后一个训练离开即关闭实例，删除 placement group，节点变为空闲 |
| 1→0 | 最后一个任务结束，队列为空 | `desired = corePods = 0`，节点空闲达到 `keepAlive` 后排空，删除最后一个 Pod；head 保留 | 同 N→1；训练池 `min_replicas = 0`，不保留常驻实例 |

### 3.1 0→1

```mermaid
sequenceDiagram
    participant U as 用户
    participant J as Java（队列 + GPU Pod 池）
    participant K as Kubernetes
    participant R as Ray（含适配服务）
    participant X as 任务执行方
    participant T as Twinkle
    U->>J: 提交任务，状态 PENDING
    J->>J: desired = 1 > ready + starting = 0
    J->>K: 创建 GPU Pod
    K->>R: Pod 启动，ray start 带标签注册
    J->>R: GET /state，ready = 1
    J->>J: free = 1 × slots − 0 > 0，任务出队，状态 RUNNING
    J->>X: 原有开始逻辑
    X->>T: 创建会话、创建训练（add_adapter_to_model / create_model）
    T->>R: 新建实例，placement group 落到新节点
    T->>T: 加载模型
    T-->>X: 训练就绪，开始训练
```

**Java：**

1. 读到 `running = 0`、`pending = 1`，`desired = 1`，建 Pod，计入 `starting`。
2. 等 Pod 注册（期间任务一直是 PENDING，不算运行时间，不会因冷启动失败）。
3. 下一轮看到 `ready = 1`，出队这个任务，走原有开始逻辑。

**Twinkle：**

1. 收到创建训练请求，找不到有空槽位的实例（[training controller](../twinkle_cs/server/src/twinkle_server/model/pool/controller.py#L326-L334)），新建实例。
2. 申请资源：此时已有在线 GPU 节点，预检通过（[allocation.py](../twinkle_cs/server/src/twinkle_server/resources/allocation.py#L57-L59)），placement group 带池标签（[allocation.py](../twinkle_cs/server/src/twinkle_server/resources/allocation.py#L68)）落到新节点。
3. 部署实例、加载模型。创建训练返回 future，截止时间为 `2 × startup_timeout_s`。

### 3.2 1→N

**Java：** 每轮重新计算 `desired`。例如 `slots = 5`、已有 1 个 Pod 跑着 5 个任务、又来了 3 个任务：`desired = ceil(8 / 5) = 2`，建 1 个 Pod；它注册后 `free = 2 × 5 − 5 = 5`，3 个任务全部出队。

**Twinkle：** 选实例时优先选 READY、训练数最多、还有空槽位的实例（[training controller](../twinkle_cs/server/src/twinkle_server/model/pool/controller.py#L270-L280)），即先把一个实例装满再用下一个；没有可用实例时新建，落在新注册的空闲节点上。这种"装满优先"也让任务结束后更容易空出整个节点。

**达到上限：** `ready = maxPods` 且 `running = maxPods × slots` 时，`desired` 不再增长，`free = 0`，新任务留在 PENDING，直到有任务结束。

### 3.3 N→1

```mermaid
sequenceDiagram
    participant X as 任务执行方
    participant T as Twinkle
    participant R as Ray（含适配服务）
    participant J as Java（队列 + GPU Pod 池）
    participant K as Kubernetes
    X->>T: 训练结束，释放训练
    T->>T: 实例上最后一个训练离开，关闭实例
    T->>R: 删除 placement group，节点开始累计空闲时长
    X->>J: 任务完成（原有状态流转），running 减少
    J->>R: GET /state
    J->>J: ready > desired，且该节点空闲 ≥ keepAlive
    J->>R: POST /drain/{nodeId}（IDLE_TERMINATION）
    alt 节点又被占用
        R-->>J: 拒绝，保留 Pod
    else 节点确实空闲
        R-->>J: 接受，节点不再接收新调度
        J->>K: 带 UID 前置条件删除 Pod
    end
```

**Twinkle：**

1. 训练在以下情况结束：客户端主动释放；会话心跳超过 `adapter_timeout`（默认 1800 秒，[training.py](../twinkle_cs/server/src/twinkle_server/config/training.py#L39)）；训练无活动超过 `idle_timeout_s`（默认 1800 秒，[training.py](../twinkle_cs/server/src/twinkle_server/config/training.py#L50)）。
2. 实例上最后一个训练离开后，非常驻实例立即关闭（[training controller](../twinkle_cs/server/src/twinkle_server/model/pool/controller.py#L626-L642)）。
3. 关闭时先强制结束实例的 actor 并确认死亡，再删除 Serve 应用和 placement group，等待 placement group 进入 REMOVED（[runtime.py](../twinkle_cs/server/src/twinkle_server/resources/runtime.py#L82-L143)）。关闭失败的实例进入 QUARANTINED，后续重试。
4. 完成后节点上没有任何占用，raylet 开始累计空闲时长。前提是第 6 节的放置约束已经落实。

**Java：**

1. 任务完成后，`running` 减小，`desired` 随之减小。
2. `ready > desired` 时，按第 5.3 节规则挑一个空闲达到 `keepAlive` 的节点，排空后删除。
3. 队列里还有 PENDING 任务时，`desired` 把它们算在内，空出来的节点不会被删，而是让下一个任务出队后复用，省去建 Pod 和拉镜像的时间（模型仍需重新加载）。

**两边的先后顺序不影响正确性。** Java 先看到任务完成、Twinkle 还没释放：节点不空闲，不会被选中，排空也会被拒绝。Twinkle 先释放、Java 还没更新任务状态：`desired` 仍包含这个任务，节点保留到状态更新后。

**碎片。** LoRA 下一个节点上只要还有一个训练，这个节点就不空闲。例如 `slots = 5`，两个 Pod 上各剩 1 个训练，`desired = 1`，但两个节点都不空闲，要等其中一个训练结束才能缩。这是"一个实例多个训练"的固有代价。

### 3.4 1→0

与 N→1 相同。最后一个任务结束、队列为空时 `desired = corePods = 0`，最后一个节点空闲达到 `keepAlive` 后被排空和删除，GPU Pod 数归零。CPU head 继续提供入口服务；下一个任务到来时重新走 0→1。`corePods = 1` 时池停在 1 个 Pod，不会出现 1→0 和 0→1。

需要保证 Twinkle 训练池 `min_replicas = 0`（默认值，[training.py](../twinkle_cs/server/src/twinkle_server/config/training.py#L48)），否则常驻实例所在的 Pod 不会空闲。

## 4. 异常情况

| 情况 | Java | Twinkle | 任务状态 |
|---|---|---|---|
| Kubernetes 没有空闲 GPU，Pod 处于 Pending | 计入 `starting`，不重复创建；超过 `startTimeout` 后删除，对该池退避 | 无感知 | 保持 PENDING，资源到位后出队 |
| Pod 注册超时 | Ray 状态完整、找不到对应 UID 的节点、Pod 创建已超过 `startTimeout`：删除并退避 | 无感知 | 保持 PENDING |
| 容器退出或 Ray 节点 DEAD | 删除该 Pod；下一轮按 `desired` 补建 | 实例故障，训练失败 | 已出队的任务按原有失败逻辑处理 |
| 出队后创建训练失败（模型加载失败等） | 无特殊处理 | 返回失败 | 按原有失败逻辑处理 |
| 排空被接受后，新任务正好出队 | 下一轮发现 `ready` 不足，补建 Pod | 新实例等到新节点注册 | RUNNING，多一次冷启动（Ray 没有撤销排空的接口） |
| 实例关闭失败（QUARANTINED） | 节点不空闲，不会被删 | 后续重试关闭 | 不受影响；需告警 |
| head 不可达或 Ray 状态不完整 | 本轮不出队、不删除 | — | 保持原状态 |
| Java 重启 | Pod 池无状态，重启后继续；不会重复建 Pod，也不会误删 | — | 不受影响 |
| head 重启 | worker Pod 随 head 被回收（ownerReference）后按需重建 | 旧训练全部标记为失败（[training controller](../twinkle_cs/server/src/twinkle_server/model/pool/controller.py#L127-L152)） | 已出队的任务失败，是否重新排队由平台决定 |

**禁止删除的情况：** Ray 状态不完整、过期或 head 不可达；Pod UID 找不到对应节点或 IP 不一致（注册超时一类除外）；排空被拒绝或结果未知；删除后 Pod 数会低于 `corePods` 或 `desired`。

## 5. 部署与接口（平台侧）

### 5.1 基本约定

1. **一个 Pod 只承载一个实例。** Pod 的 GPU 数等于实例的卡数。LoRA 实例最多承载 `max_loras` 个训练，所以一个 Pod 最多承载 `slots` 个任务。
2. **每个池一个标签。** Pod 以 Ray 节点标签 `twinkle.io/pool=<池名>` 注册，Twinkle 配置中训练模型的 `node_selector` 写同样的值。
3. **worker Pod 使用 `restartPolicy: Never`。** Pod UID 与 Ray 节点一一对应，故障时删除重建。

### 5.2 head Pod 与 worker Pod

head 用 `replicas: 1` 的 Deployment 或 StatefulSet 部署，不参与伸缩。Pod 内三个容器：

```yaml
containers:
  - name: ray-head
    image: registry.example.com/twinkle-runtime:v1
    command: ["sh", "-c"]
    args:
      - >
        ray start --head --port=6379 --num-gpus=0 --num-cpus=8
        --labels="twinkle.io/role=control" --block
    resources: {requests: {cpu: "8", memory: 32Gi}}

  - name: twinkle-server
    image: registry.example.com/twinkle-runtime:v1
    env:
      - {name: RAY_ADDRESS, value: "127.0.0.1:6379"}
    command: ["sh", "-c"]
    args:
      - >
        until ray status >/dev/null 2>&1; do sleep 2; done;
        exec twinkle-server launch --config /etc/twinkle/server_config.yaml
    readinessProbe:
      httpGet: {path: /api/v1/twinkle/healthz, port: 8000}

  - name: ray-adapter
    image: registry.example.com/twinkle-runtime:v1
    env:
      - {name: RAY_ADDRESS, value: "127.0.0.1:6379"}
```

- head 设置 `--num-gpus=0`，GPU 申请不会落到 head 上；`twinkle.io/role=control` 供控制面选择节点。
- `twinkle-server launch` 阻塞运行，通过 `RAY_ADDRESS` 连接同 Pod 的 Ray head（[server_launcher.py](../twinkle_cs/server/src/twinkle_server/launcher/server_launcher.py#L42-L93)），收到 SIGTERM 后依次清理控制器和应用（[同文件](../twinkle_cs/server/src/twinkle_server/launcher/server_launcher.py#L612-L636)）。

worker Pod 模板：

```yaml
metadata:
  name: twinkle-<svc>-<pool>-<随机后缀>
  labels: {twinkle.io/service: <svc>, twinkle.io/pool: trainer-1x}
  ownerReferences: [<head Pod>]
spec:
  restartPolicy: Never
  terminationGracePeriodSeconds: 60
  containers:
    - name: ray-worker
      image: registry.example.com/twinkle-runtime:v1   # 与 head 相同镜像和 Ray 版本
      env:
        - name: POD_UID
          valueFrom: {fieldRef: {fieldPath: metadata.uid}}
      command: ["sh", "-c"]
      args:
        - >
          ray start --address=$HEAD_SVC:6379 --block
          --num-gpus=1 --num-cpus=8
          --labels="twinkle.io/pool=trainer-1x,twinkle.io/pod-uid=$POD_UID"
      resources:
        requests: {cpu: "8", memory: 48Gi, nvidia.com/gpu: "1"}
        limits: {nvidia.com/gpu: "1"}
```

- `--num-cpus` 至少比实例 bundle 的 CPU 数多 1 核：实例的 Serve replica 和 registry actor 固定在同一节点，但位于 placement group 之外（第 6 节第 3 项）。
- ownerReference 指向 head Pod：head 重启后 Ray 集群已不存在，worker 由 Kubernetes 自动回收。
- 模型和检查点存储在 head 与 worker 上挂载相同路径。
- Ray 节点之间用 Pod IP 直连多个端口，网络策略需放通 head 与 worker 之间的 Pod 网络。

### 5.3 删除哪个 Pod

**对应关系。** Ray 节点标签 `twinkle.io/pod-uid` 给出 Pod UID，Java 按 `metadata.uid` 找到 Pod，并核对 Ray 节点 IP 与 Pod 的 `status.podIP` 一致。

**选择规则。** 候选节点需同时满足：状态 ALIVE；池标签等于本池；空闲时长不小于 `keepAlive`；UID 能找到对应 Pod 且 IP 一致。按空闲时长从长到短，每轮最多处理一个。先 `POST /drain`，被接受才删除。

**删除调用**（Kubernetes 官方 Java 客户端，较新版本写法）：

```java
V1DeleteOptions opts = new V1DeleteOptions()
    .preconditions(new V1Preconditions().uid(podUid))   // UID 不一致时返回 409
    .gracePeriodSeconds(60L);
try {
    coreV1.deleteNamespacedPod(podName, namespace).body(opts).execute();
} catch (ApiException e) {
    if (e.getCode() == 404) { /* 已删除，视为成功 */ }
    else if (e.getCode() == 409) { /* 已不是原 Pod，放弃并重新列出 */ }
    else { throw e; }
}
```

必须先排空再删除：Pod 收到 SIGTERM 后，`ray start --block` 会以 PREEMPTION 原因排空本节点（Ray 2.57 起），立即取消节点上的所有工作。

Java 服务账号需要服务所在命名空间内 Pod 的 get、list、watch、create、delete 权限。

### 5.4 Ray 适配服务

head Pod 的 sidecar，基于 Ray autoscaler v2 SDK（`ray.autoscaler.v2.sdk` 的 `get_cluster_status`、`get_cluster_resource_state`）和 GCS 的 `DrainNode` 实现，仅允许平台访问。依赖 Ray 内部接口，Ray 版本必须固定，与 head 使用同一镜像。

**`GET /state`**

```json
{"observedAt":"2026-12-17T10:00:00Z","complete":true,
 "nodes":[
  {"nodeId":"a1f3...","state":"ALIVE","draining":false,"ip":"10.0.3.17",
   "labels":{"twinkle.io/pool":"trainer-1x","twinkle.io/pod-uid":"7c9e..."},
   "idleDurationMs":185000}
 ],
 "pendingDemands":[]}
```

- `idleDurationMs` 由 raylet 计算，已考虑 actor、task 和对象引用。
- 查询失败、超时或数据被截断时返回 `complete: false`。
- `pendingDemands`（待调度的 placement group）在本方案下正常应为空，仅用于告警：训练池持续出现待调度需求，说明 Twinkle 需要的节点数与 `desired` 不一致（例如 `slots` 配错）。

**`POST /drain/{nodeId}`**

请求体携带 `podUid`，服务端先核对节点标签中的 UID，再以 `DRAIN_NODE_REASON_IDLE_TERMINATION` 调用 `DrainNode`。该原因下 raylet 会原子检查节点是否空闲，不空闲直接拒绝。返回 `{"accepted": true}` 或 `{"accepted": false, "reason": "..."}`；节点已在排空时返回 accepted，保证重试幂等。

## 6. Twinkle 需要做的改动

本方案下，任务出队时 GPU 节点已经在线，所以 Twinkle 的资源申请逻辑不用改。需要改的只有一件事：**保证实例释放后 GPU 节点上没有任何残留**，否则节点永远不空闲，缩不下去。

| # | 改动 | 现状 | 做法 |
|---|---|---|---|
| 1 | 控制面固定到常驻 CPU 节点 | 训练控制器（[server_launcher.py](../twinkle_cs/server/src/twinkle_server/launcher/server_launcher.py#L499)）、sampler 控制器（[sampler actor](../twinkle_cs/server/src/twinkle_server/sampler/pool/actor.py#L61)）、`_StateActor`（[memory_backend.py](../twinkle_cs/server/src/twinkle_server/state/backend/memory_backend.py#L168)）、Processor 的 CPU placement group（[resource_manager.py](../src/twinkle/infra/_ray/resource_manager.py#L249-L250)）均无放置约束，可能落到 GPU 节点上 | `ServerConfig` 增加 `control_label_selector`（如 `{twinkle.io/role: control}`），统一应用到以上位置 |
| 2 | Gateway、Router 等 Serve 应用固定到常驻节点 | 只设置了 `num_cpus: 0.1` | 把 `control_label_selector` 自动注入启动器部署的应用；示例配置使用 `proxy_location: HeadOnly` |
| 3 | 实例的附属 actor 与实例同节点 | Serve replica 只在 megatron LoRA 时固定到实例节点（[model driver](../twinkle_cs/server/src/twinkle_server/model/pool/driver.py#L83-L89)）；每实例的 `WorkerRegistry` actor 无约束（[ray_helper.py](../src/twinkle/infra/_ray/ray_helper.py#L361-L366)） | 推广到所有训练后端，用 `ray.io/node-id` 固定到实例 placement group 所在节点 |
| 4 | 验收测试 | 无 | 集成测试：创建并释放实例后，GPU 节点上没有 actor、placement group 或 task，`ray status -v` 显示 Idle |
| 5 | 零 GPU 启动测试 | 从代码看已可行 | 补测试：只有 CPU head 时服务启动成功，`/twinkle/healthz/deep` 返回 200 |

只需改配置、不改代码的部分：

```yaml
proxy_location: HeadOnly
persistence: {mode: redis, ...}       # memory 可运行，但 head 重启后状态全部丢失
resources:
  allocation_timeout_s: 120           # 默认 3 秒太短，见下文
  startup_timeout_s: 1800             # 覆盖模型加载
applications:
  - name: models-Qwen3.5-4B
    args:
      min_replicas: 0                 # 1→0 的前提
      max_replicas: <不设，或不小于 maxPods 可能的最大值>
      max_loras: <即 slots；希望一个任务独占一个 Pod 时设为 1>
      node_selector: {twinkle.io/pool: trainer-1x}
```

- **`allocation_timeout_s`。** 默认 3 秒（[resource_options.py](../twinkle_cs/server/src/twinkle_server/config/resource_options.py#L8)）。节点已在线时 placement group 通常很快就绪，但有一种情况要等：上一个实例刚关闭、它的 placement group 还没删完，新任务就出队了。旧实例关闭最长要 `shutdown_timeout_s`（默认 60 秒，[同文件](../twinkle_cs/server/src/twinkle_server/config/resource_options.py#L10)），所以取 `shutdown_timeout_s` 加余量，例如 120 秒。超时会以容量不足失败（[allocation.py](../twinkle_cs/server/src/twinkle_server/resources/allocation.py#L95-L97)）。
- **`max_replicas`。** 默认不限制（[training.py](../twinkle_cs/server/src/twinkle_server/config/training.py#L49)）。若设置，必须不小于 `maxPods`，否则 Twinkle 会拒绝新建实例（[training controller](../twinkle_cs/server/src/twinkle_server/model/pool/controller.py#L331-L333)）。

**不放进 Twinkle 的部分：** 队列、出队条件、Pod 的创建与删除、Kubernetes 客户端、Ray 适配服务、节点排空。适配服务只依赖 Ray，以后可以作为独立小工具放进仓库的 `tools/`，但不进入 Twinkle 核心。

## 7. 不经过队列的 sampler 池（可选）

如果服务还部署了 sampler（例如强化学习的采样），sampler 请求由训练过程直接发给 Twinkle，不经过队列，上面的公式管不到它。第一版建议 sampler 池固定 Pod 数（`corePods = maxPods`），不做弹性。

若 sampler 也要从 0 按流量伸缩，需要改用 Ray 中待调度的 placement group 作为扩容信号，Twinkle 要额外支持：没有在线节点时也能提交 placement group（现在直接报容量不足，[allocation.py](../twinkle_cs/server/src/twinkle_server/resources/allocation.py#L57-L59)）；bundle 的 CPU 数不依赖在线节点（[allocation.py](../twinkle_cs/server/src/twinkle_server/resources/allocation.py#L62)）；`allocation_timeout_s` 覆盖建 Pod 的时间；sampler 请求的超时（`queue_timeout` 默认 300 秒，[task_queue.py](../twinkle_cs/server/src/twinkle_server/config/task_queue.py#L36)）大于冷启动时间。这部分另行设计。

## 8. 控制面固定对性能的影响

固定控制面不增加请求链路的网络跳数，HTTP 入口本来就在 head：

```text
客户端 → head 上的 Serve proxy → Gateway / Router（head） → 实例 replica（GPU 节点） → 模型 worker（同一 GPU 节点）
```

需要注意 head 的 CPU：GCS、Serve controller 和 proxy、Gateway、Router、控制器、状态 actor 和 Processor 都集中在 head 上，按"Ray 与 Serve 基础开销 + Processor 进程数 × 每进程 CPU"规划。Processor 负载重时，可单独部署一个常驻 CPU worker 池并打上 `control` 标签。压测关注 head CPU、GCS 延迟、Gateway p50/p99 和 head 网卡流量。以上为基于代码结构的分析，尚未实测。

## 9. 风险与限制

| 风险 | 说明与应对 |
|---|---|
| 依赖 Ray 内部接口 | 适配服务使用 autoscaler v2 SDK 和 `DrainNode`。固定 Ray 版本，升级前回归排空和状态查询 |
| head 单点 | head 重启会丢失整个 Ray 集群，第一版约定 head 故障等于服务重启，持久化使用 Redis |
| 排空不可撤销 | 排空被接受后只能删除，紧随其后的任务多一次冷启动。`desired` 已包含 PENDING，只有容量确实多余时才排空 |
| LoRA 碎片 | 多个节点各剩少量训练时都不空闲，缩容要等训练结束。Twinkle 的"装满优先"选实例策略可以减少这种情况 |
| RUNNING 但不用 GPU 的任务 | 任务出队后占着槽位，执行方却一直不创建训练：对应的 Pod 一直保留。需要原有逻辑让这类任务超时结束 |
| 冷启动耗时 | 0→1 时任务需等待：Pod 调度、拉镜像、注册 Ray、加载模型。对时延敏感时把 `corePods` 设为 1 |

## 10. 交付顺序与验收

1. **Twinkle**：第 6 节第 1 至 3 项放置约束，配合第 4、5 项测试验收。
2. **平台**：head Pod 三容器部署、Ray 适配服务、worker Pod 模板与 RBAC。
3. **Java**：GPU Pod 池的出队和扩容部分（第 2 节），验证 0→1、1→N、达到上限。
4. **Java**：开放缩容（排空与删除），验证 N→1、1→0。

| 验收场景 | 通过标准 |
|---|---|
| 零 GPU 启动 | 只有 CPU head；`ray status` 无 GPU 节点；Twinkle 健康检查通过 |
| 0→1 | 提交 1 个任务：建 1 个 Pod；Pod 注册前任务保持 PENDING；注册后出队，训练成功开始 |
| 1→N | 提交多个任务：Pod 数为 `max(corePods, ceil(任务数 / slots))`，不多建；各任务在对应 Pod 注册后出队 |
| 达到上限 | 任务数超过 `maxPods × slots`：Pod 数停在 `maxPods`，多出的任务保持 PENDING；有任务结束后下一个出队并复用空出的槽位 |
| 人工调整上限 | 调大后下一轮扩容并出队；调小后不再出队，多余 Pod 在其上任务结束后被删除 |
| N→1 | 部分任务结束且队列为空：只删除空闲的 Pod，其他 Pod 上的训练不受影响 |
| 1→0 | 全部任务结束：GPU Pod 归零，head 可用；再提交任务时重新完成 0→1 |
| 有排队时不缩 | 达到上限且有 PENDING：任务结束后空出的 Pod 不被删除，下一个任务复用它 |
| 无可用 GPU | Kubernetes 没有空闲 GPU：不重复建 Pod，超时后删除并退避；任务保持 PENDING，不被置为 FAILED |
| 排空竞争 | 排空被拒绝时 Pod 保留；排空被接受后到来的任务触发补建 Pod |
| Java 重启 | 伸缩进行中重启 Java：不重复建 Pod，不误删 Pod，不重复出队 |
| head 不可达 | Ray 状态不完整时不出队、不删除 Pod |

联调时记录：Pod 创建到 Ray 注册耗时、模型加载耗时、排空耗时，据此确定 `startTimeout`、`keepAlive` 和 `allocation_timeout_s`。

参考：[Ray autoscaler v2 原理](https://docs.ray.io/en/latest/ray-core/internals/autoscaler-v2.html) · [Ray 标签调度](https://docs.ray.io/en/latest/ray-core/scheduling/labels.html) · [Kubernetes GPU 调度](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [Kubernetes 删除前置条件](https://kubernetes.io/docs/reference/kubernetes-api/common-definitions/delete-options/)
