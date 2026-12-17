# 在 Kubernetes 上启动单卡弹性训练

这个示例部署一个 Qwen3.5-4B LoRA 训练服务。第一次部署只启动一个 CPU Pod。Java 控制器按任务量创建 GPU Pod，每个 Pod 一张卡，一个训练实例，一个 LoRA 槽位。示例不包含采样池。

| 文件 | 用途 |
|---|---|
| [deployment.yaml](deployment.yaml) | 常驻一个 Head Pod，容器用仓库的 `twinkle-runtime head` 同时管理 Ray Head 和 Twinkle Server |
| [server_config.yaml](server_config.yaml) | Kustomize 将它生成 ConfigMap 并挂载到 `/etc/twinkle` |
| [services.yaml](services.yaml) | Worker 用 `twinkle-head:6379` 加入 Ray，平台用 `http://twinkle-api:8000` 访问 Twinkle |
| [worker-template.yaml](worker-template.yaml) | 保存 Kubernetes 原生 PodTemplate，创建模板本身不占 GPU |
| [network-policy.yaml](network-policy.yaml) | 允许同一服务的 Ray 节点互通，只向同命名空间的可信调用方开放 8000 |

## 部署前

1. 使用已存在的专用命名空间。把 [kustomization.yaml](kustomization.yaml) 中的 `newName` 和 `newTag` 改成从当前代码的根目录 Dockerfile 构建并推送的镜像。Head 和 Worker 共用镜像。
2. 把 Deployment 中的 `nodeSelector` 换成集群 CPU 节点池的实际标签。GPU 节点需要支持 `nvidia.com/gpu`，若有污点，在 Worker 模板的 `template.spec` 补上相应的 `tolerations`。
3. 在同一命名空间准备可跨节点读写的 PVC `twinkle-shared`。将完整模型放在卷内的 `models/Qwen3.5-4B`，创建可写的 `checkpoints` 目录。两个角色都将卷挂载在 `/mnt/twinkle`。
4. 示例用一个网关密钥联调。密钥文件仅包含密钥本身，不带行尾换行。平台需要多租户鉴权时，保留独立的租户身份，避免所有任务共用同一训练身份。示例使用 memory，Head 重启会丢失内存状态，生产环境可按方案接入 Redis。
5. 只给同命名空间中的可信平台调用 Pod 加 `twinkle.io/client: qwen35-4b`。确认网络插件实施 [NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/)，且现有策略允许 Ray 节点互通。Ray 端口和内部训练路由只应对可信网络开放，网关密钥仅保护网关路由。参见 [Ray 安全说明](https://docs.ray.io/en/latest/ray-security/index.html)。

## 首次启动

在仓库根目录运行。将 `NS` 和密钥文件路径换成实际值，已有同名 Secret 时跳过创建步骤。

```bash
NS=twinkle
DIR=cookbook/client/server/kubernetes
kubectl -n "$NS" create secret generic twinkle-gateway --from-file=api-key=/path/to/api-key
kubectl kustomize "$DIR"
kubectl -n "$NS" apply -k "$DIR"
kubectl -n "$NS" rollout status deployment/twinkle-head --timeout=15m
kubectl -n "$NS" get pods,services,podtemplates
kubectl -n "$NS" port-forward service/twinkle-api 8000:8000
```

另开一个终端验证，预期深度检查返回 200，模型状态为 `unloaded`，实例列表为空。

```bash
curl -fsS http://127.0.0.1:8000/api/v1/twinkle/healthz/deep
curl -fsS http://127.0.0.1:8000/api/v1/model/Qwen/Qwen3.5-4B/healthz
```

保持 Deployment 的 `replicas: 1`。`TWINKLE_EXPECTED_RAY_NODES=1` 和 `TWINKLE_EXPECTED_GPUS_PER_NODE=0` 只控制启动等待条件。Head 就绪以后再加 Worker。配置或镜像变化会触发 Head 重建，应先停止出队并处理在途训练。

## 创建第一个 Worker

Java 控制器读取同命名空间的 [PodTemplate](https://kubernetes.io/docs/reference/kubernetes-api/core/pod-template-v1/) `twinkle-trainer-1x`，复制其 `.template` 到一个新的 `v1/Pod`，填入 `generateName` 和当前 Ready Head **Pod** 的 `ownerReferences`，再调用 `createNamespacedPod`。联调时可以用以下等价命令，每运行一次会申请一张 GPU。

```bash
NS=twinkle
(
  set -eo pipefail
  owner=$(kubectl -n "$NS" get pods -l twinkle.io/service=qwen35-4b,twinkle.io/role=head -o json |
    jq -ce '[.items[] | select(.metadata.deletionTimestamp == null)
              | select(any(.status.conditions[]?; .type == "Ready" and .status == "True"))]
            | if length == 1 then .[0].metadata | {apiVersion:"v1",kind:"Pod",name,uid}
              else error("expected exactly one ready head") end')
  kubectl -n "$NS" get podtemplate twinkle-trainer-1x -o json |
    jq --argjson owner "$owner" '.template | .apiVersion="v1" | .kind="Pod"
          | .metadata.generateName="twinkle-trainer-1x-" | .metadata.ownerReferences=[$owner]' |
    kubectl -n "$NS" create -f -
)
kubectl -n "$NS" exec deployment/twinkle-head -- ray status -v
```

只有 Ray 报告对应的 Worker 为 ALIVE、池标签和 Pod UID 匹配且有空槽位时才下发任务。Kubernetes 的 Pod Running 不能代替 Ray 注册检查。缩容时等待实例释放、Ray 持续空闲、排空成功，再按 UID 删除对应 Pod。这里没有部署 Java 控制器或 Ray 适配服务，自动出队、排空和回收由平台实现。Head Pod 被删除时关联 Worker 可随之回收，单纯容器重启不会改变 Pod UID，平台需要核对旧 Worker 是否已重新注册。
