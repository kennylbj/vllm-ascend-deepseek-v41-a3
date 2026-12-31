# Atlas A3 运维指南

## 部署前

- Linux ARM64，Docker、Bash、Make、Python 3.7+、curl、flock、timeout、ss 或 netstat。确认驱动、HCCS、LingQu 和 device_sdma 可用。
- 确认固定镜像已导入，权重和状态目录使用宿主机绝对路径。默认 DRAM 池 256 GiB，主存预留 64 GiB，建池前约需 526 GiB 可用内存。
- 默认容器使用特权模式和宿主网络。只向可信网关开放 8021，限制 8020、8022–8025、5557–5560、5100、6100 和 8100。密钥及权限见[安全说明](../SECURITY.md)。
- 首次部署见 [README](../README.md)。配置优先级从高到低为已导出的环境变量、`dsv41.local.env`、`dsv41.env`、脚本默认值。仓库不会覆盖已有配置。

## 变更与验收

普通参数修改后执行 `make restart`。变更实例名、端口、目录、镜像或挂载前，先在旧配置下执行 `make stop`。仅在需要更换容器可写层或挂载时执行 `make container-recreate`，容器内未挂载的文件会丢失。

生产默认 DP4、TP4、EP16、DSpark K5、上下文 425984、每步 4096 tokens、每 rank 32 条序列。同步批次 1–192 tokens 使用 Fused MC2，更大批次使用 ALLTOALL。修改显存预算无需关闭 MC2。

1. 在上游摘流。保留上一版本的目录、配置、容器和权重校验记录。停止旧组并确认端口和设备释放。
2. 在新目录运行 `make start`。服务会检查缓存池、4 个 rank、16 个 worker 和鉴权生成。新缓存的首次编译可能较慢。
3. 运行 `make smoke`。首次上线或升级时，在无业务流量的节点运行 `make acceptance` 验证长文本及跨 rank 缓存复用。
4. 共用 NPU 14、15 时，保留 embedding 服务，用 `npu-smi info` 观察冷启动、热启动和并发峰值。确认两类服务的延迟、吞吐和显存余量达标后逐步放流。

## 故障与回退

| 现象 | 处理 |
| --- | --- |
| 启动失败或无进展 | 先看 `make status` 和 `make logs`。保留当前运行的日志及设备快照。启动超时默认 3600 秒。 |
| 在 capture 阶段 NPU OOM | 确认实际利用率为 0.88，检查各设备峰值和共用进程。必要时下调预算后重启。不要全机清理进程。 |
| 模型校验记录缺失或过期 | 核对权重来源和目录后执行 `make checkpoint`。 |
| 进程或容器归属冲突 | 回到原目录使用原配置停机。不要删除锁、排空标记或其他服务的容器。 |
| 路由仍在排空 | `/router/ready` 只表示后端可用。等待公开的 `/health` 返回 200。 |

回退时保持摘流，在新目录执行 `make stop`，确认新组已退出后在旧目录按原方式启动。旧版 master 手动启动命令为 `bash scripts/watchdog.sh start`，需另行确认健康状态。手动启动失败不会自动切换版本。

## 其他托管方式

- 如果由 systemd 托管，请只用 `dsv41-container.service` 管理 watchdog。停止该单元后再执行 `make stop` 停整组。手动和 systemd 只能选一种。旧命令 `watchdog.sh stop` 仅停止守护进程。
- 从标准 master 升级到独立的新目录，可用 `bash scripts/deploy.sh prepare --previous /旧目录`。自动生成的新配置将 master 默认上下文从 360448 调至 425984。核对配置后在上游摘流，再执行 `bash scripts/deploy.sh upgrade --ingress-closed`。用 `bash scripts/deploy.sh status` 查看结果。需要回退时保持摘流并运行 `bash scripts/deploy.sh rollback --ingress-closed`。不要同时手动启停或更改已准备的文件。
