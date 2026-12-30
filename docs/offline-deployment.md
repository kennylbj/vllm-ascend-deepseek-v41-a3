# 离线部署指南：Kylin V10 + docker 运行时

> **已安装生产镜像和权重的节点请直接使用 [watchdog 简明手册](production-perf.md)。** 本文供首次准备环境、隔离验收和排障使用。手动 watchdog 自动完成启动和准入，请勿同时执行下文的分步启动、resume 或长文本验收。

本文面向**没有外网、宿主较老**的 A3 服务器（目标机：Kylin V10 aarch64，glibc 2.28，
Python 3.7.9，Docker 29.3.1，镜像 `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3` 已 `docker load`），
给出从零到可服务、再到日常运维的完整步骤。每一步都有**判定点（Gate）**，失败时先看
[第 12 节](#12-故障排查)。

> 同机若已有别的模型在占用这些 NPU，**启动本服务前请先自行停掉**（见第 6 节）。
> 本项目的所有清理动作只处理本部署自己的进程，不会去动其它任务。

---

## 1. 结论与原理

### 1.1 要不要在服务器上装 Python 3.12.13？

**不要。** Python 3.12.13 以及 torch / torch_npu / vLLM / vllm-ascend / CANN 都在镜像里
（`/usr/local/python3.12.13`），服务直接用容器里的这套。宿主的 Python 3.7.9 只是偶尔
跑一下标准库脚本（如 `tests/smoke_test.py`），不需要装任何包。

### 1.2 为什么不能像默认流程那样“解包 rootfs 直接跑”

默认（`DSV41_RUNTIME=native`）会把镜像里的 `python3.12` 等二进制直接放到宿主上执行，
用的是**宿主的** glibc。实际检查结果：

| 项 | 宿主 | 镜像 |
|---|---|---|
| OS | Kylin V10 | Ubuntu 22.04.5 |
| glibc | **2.28** | **2.35** |
| Python | 3.7.9 | 3.12.13 |

镜像二进制需要 `GLIBC_2.3x` 符号，在 2.28 上会直接报 `version 'GLIBC_2.3x' not found`。
所以改用 **docker 运行时**：服务跑在由本机镜像创建的容器里，用容器自己的 glibc；
宿主 NPU 驱动用户态库以 bind mount 方式挂进去（Ascend 官方 docker 用法，驱动库向后兼容）。

### 1.3 结构

```
宿主（Kylin）                               容器 dsv41-v035rc1-perf（Ubuntu 22.04 镜像）
────────────────────────────                ───────────────────────────────────
watchdog.sh / kill_vllm.sh / doctor.sh      sleep infinity（--init）
        │  读 /proc、curl /health                 ▲
        │  （共享 PID 命名空间）                  │ docker exec
serve.sh ──(DSV41_RUNTIME=docker)──────────────▶ serve.sh（容器内重新执行）
apply_patches.sh ──────────────────────────────▶   ├─ vLLM supervisor + 4×TP4 workers
container.sh up/exec/shell/down                    └─ prefix_router.py
```

关键设计：

- 容器使用 `--net=host --ipc=host --pid=host --privileged`。端口就是宿主端口
  （router 8021、supervisor 8020、rank 8022–8025、KV 事件 5557–5560）。
- 因为共享 PID 命名空间，宿主上的 watchdog / kill_vllm / doctor 直接能看到容器里的
  进程（同样的 PID），所以这些控制脚本**不需要**进容器。只有需要镜像 Python / 源码的
  部分（`serve.sh` 启动路径、`apply_patches.sh`）会自动 `docker exec` 进容器。
- 仓库、模型、日志、pid 目录都按**同一绝对路径**挂进容器，宿主和容器里路径一致
  （vLLM 编译缓存与模型路径相关，不要事后改路径）。
- 补丁直接打在容器内的 `/vllm-workspace/vllm-ascend`（容器可写层）；`container.sh up`
  每次都会幂等地重新应用，所以重建容器也不会丢。

---

## 2. 历史宿主信息及目标配置（切换前重新核对）

| 项 | 值 |
|---|---|
| 内核 / OS | 4.19.90，Kylin V10 aarch64，SELinux Disabled，firewalld inactive |
| NPU | 16 个 die（`/dev/davinci0..15` + `davinci_manager`，`devmm_svm`、`hisi_hdc` 存在） |
| 驱动 | 25.5.1（`/usr/local/Ascend/driver/version.info`；历史值，未确认与 P253 的兼容性） |
| 内存 | 1020 GiB |
| Docker | 29.3.1，overlay2，cgroup v1，Docker Root `/var/lib/docker`（`/` 剩余约 94 GB） |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3`，约 23 GB；容器内 vllm-ascend 提交 `4ec488863`（与补丁基线一致） |
| 权重 | `/data/DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（本地 XFS，`/data` 剩余约 912 GB），83 个索引分片 |
| 宿主工具 | git / patch / curl / ss 均存在 |
| 镜像内工具 | python3(=3.12.13) / bash / ps / netstat / curl / patch / git / awk / find / sort 存在；**没有 `ss`**（脚本会退回 `netstat`） |

---

## 3. 安装仓库

仓库放在 `/opt/vllm-ascend-deepseek-v41-a3`（systemd 单元默认假设此路径）。离线机用
U 盘 / scp 拷贝即可，不需要 git、不需要 pip：

```bash
# 在有网络的机器上打包
git archive --format=tar.gz --prefix=vllm-ascend-deepseek-v41-a3/ -o vllm-ascend-deepseek-v41-a3.tgz HEAD
sha256sum vllm-ascend-deepseek-v41-a3.tgz

# 在目标机上
mkdir -p /opt && tar xzf vllm-ascend-deepseek-v41-a3.tgz -C /opt
cd /opt/vllm-ascend-deepseek-v41-a3
```

## 4. 配置

```bash
# 先检查现有文件，遇到软链接或属主异常时停止操作。新文件使用 0600，不覆盖现网配置。
ls -ld config/dsv41*.env /etc/dsv41.env 2>/dev/null
(umask 077 && cp -n config/dsv41.docker.env.example config/dsv41.local.env)
chmod 600 config/dsv41.local.env
if [ -f config/dsv41.env ]; then chmod 600 config/dsv41.env; fi
if [ -f /etc/dsv41.env ]; then chmod 600 /etc/dsv41.env; fi
vi config/dsv41.local.env
```

示例以服务用户 root 执行。写入密钥前先核对属主和权限。只使用归服务用户所有的普通文件，权限为 `0600` 或只读 `0400`。拒绝软链接和组内或其他用户可读的配置。升级保留原有密钥。首次部署通过安全渠道生成和保存强随机密钥。不要把真实配置放入发布包。

目标机上需要确认/修改的项：

| 变量 | 预设值 | 说明 |
|---|---|---|
| `DSV41_RUNTIME` | `docker` | 切换到容器运行时 |
| `DSV41_IMAGE` | `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3` | 必须与 `docker images` 中一致 |
| `DSV41_MODEL` | `/data/DeepSeek-V4.1-Flash-1214-w4a8-Ascend` | 以相同路径挂入容器（只读） |
| `DSV41_SWA_BOUNDED_REPLAY` | `0` | 生产维持关闭。仅在独立验收时设为 `1`，切换前停止整组并清空旧池 |
| `DSV41_EXTRA_SERVE_ARGS` | 空 | 只接受 `--disable-uvicorn-access-log` 与 `--enable-request-id-headers`，其余参数迁移到专用设置 |
| `DSV41_API_KEY` | 需要你填 | Docker 对外服务必须启用 Bearer 鉴权，拒绝空值和示例密钥 |
| `DSV41_STATE_DIR` | `/data/dsv41-v035rc1-perf` | 容器 `/root/.cache`（编译缓存）与 `/root/ascend`（CANN 日志）落在这里 |
| `DSV41_RESULTS` / `DSV41_LOG_DIR` | `/data/dsv41-v035rc1-perf/logs` | 服务 / router / watchdog 日志 |
| `DSV41_PID_DIR` | `/run/dsv41-perf` | **必须是专用目录，不能是 `/tmp`** |
| `DSV41_MAX_MODEL_LEN` | `425984` | 默认上下文长度，见第 10 节 |
| `DSV41_GPU_MEM_UTIL` | `0.92` | 每个 die 需要的空闲 HBM 占比 |
| `DSV41_LB_MODE` | `external` | 仅允许 `external` 或 `internal`，拼写错误或显式空值会终止启动 |
| `DSV41_ALLOW_REDUCED_PROFILE` | `0` | Docker 使用内部路由或禁用池时必须另设 `1`。此时验收会跳过跨 rank 测试，不能据此确认生产配置 |
| `DSV41_KV_OFFLOAD` | `1` | Docker 预设启用 Memcache DRAM KV offload |
| `DSV41_DP` / `DSV41_TP` | `4` / `4` | DP4/TP4，共 16 die |
| `DSV41_HCCL_BUFFSIZE` | `1024` | HCCL 缓冲（MB） |
| `DSV41_BOUNDED_MC2` | `1` | 固定 A3 生产参数下启用 1–192 tokens 融合通信。更改拓扑、批次或降级配置前先设为 0 |
| `DSV41_INSTANCE_ID` | `dsv41-perf` | 新组的进程与池归属标识 |
| `DSV41_CONTAINER` | `dsv41-v035rc1-perf` | 保留旧容器以便回滚 |
| `DSV41_KV_POOL_GIB` | `256` | 现网 16 GiB × DP4 × TP4，独立 provider 全机仅分配一次 |
| `DSV41_HOST_RESERVE_GIB` | `64` | KV 池和共享 Engram 之外，为模型加载、运行时和系统保留的主存余量 |
| `DSV41_KV_PROTOCOL` | `device_sdma` | 仅限已确认 HCCS 和 LingQu ≥ 1.5 的节点 |
| `DSV41_DOCKER_PRIVILEGED` | `1` | `--privileged`；设 0 退回显式 `--device` + 放宽 seccomp（备用，未充分实测） |
| `DSV41_CLEAN_ALL_VLLM` | `0` | 保持 0：只清理本部署进程 |

配置优先级：**导出的环境变量 > `config/dsv41.local.env` > `config/dsv41.env` > 脚本默认值**。

---

## 5. 创建容器（分步验收）

升级时使用[维护窗口流程](upgrade-v0.35.0rc1-plan.md#7-single-cutover-with-rollback)。先核对实际驱动、固件和第 10 节的内存要求。清除全部环境层中的旧变量 `DSV41_KV_DRAM_GIB_PER_WORKER`。保留原 API 密钥和模型绝对路径。新缓存目录名需包含 `v035rc1`。

```bash
# 停流之前，完整读取约 490 GiB，安排低峰执行
make checkpoint
# 停流后用旧版停止旧 watchdog、服务和容器组，确认 16 个逻辑设备已释放
make container-up
make verify
make doctor
make probe
make hccl
```

`up` 按镜像 ID 创建容器，核对两个 Git 基线，应用并校验十个补丁。随后启动 MetaService 和独立容量提供者。生产配置禁止跳过补丁。启动、探针与 doctor 会核对预先生成的 `$DSV41_RESULTS/x0ken0-1214.pin`。变更存储或文件后需重新执行完整校验。未通过校验必须查明原因，禁止自动替换权重。

挂载清单（宿主路径存在才挂，缺失的可选项会打印 `⚠ 跳过不存在的挂载源`）：

| 宿主 | 容器 | 说明 |
|---|---|---|
| 仓库目录 | 同路径 | 脚本、配置、日志 |
| `DSV41_MODEL` | 同路径（ro） | 权重 |
| `DSV41_PID_DIR` / `DSV41_RESULTS` / `DSV41_LOG_DIR` | 同路径 | pid 与日志 |
| `$DSV41_STATE_DIR/cache`、`/ascend` | `/root/.cache`、`/root/ascend` | 编译缓存、CANN 日志 |
| `/usr/local/Ascend/driver/lib64` | 同路径 | **必需**，驱动用户态库 |
| `/usr/local/bin/npu-smi` | 同路径 | **必需** |
| `…/driver/version.info`、`…/driver/tools/hccn_tool`、`/usr/local/dcmi`、`/etc/ascend_install.info`、`/etc/hccn.conf`、`/etc/localtime` | 同路径 | 官方 docker 用法所需 |

### Gate 1：环境探针

```bash
make probe        # 等价于 DSV41_PROBE=1 bash scripts/serve.sh
# 或：bash scripts/doctor.sh --probe
```

用**和正式服务完全相同的环境**在容器里 import 整套栈。期望输出：

```
torch 2.13.0+cpu torch_npu 2.13.0.post1+dev20261216
npu_count 16
vllm 0.35.0 vllm_ascend <版本或 ?>
```

`npu_count` 必须是 16。若 `ImportError` / 找不到 `libXXX.so`，说明驱动库挂载或环境有问题，
见第 12 节。升级按第 5 节顺序执行。`make container-up` 会启动独立池并占用设备资源，须在旧组停止后执行。`make probe` 和 `make hccl` 均在新模型加载前完成。

### 预检

```bash
bash scripts/doctor.sh
```

docker 运行时会检查：docker daemon、镜像、容器、容器内 Python/CANN/源码/`vllm_ascend_C*.so`、
驱动库与 `npu-smi` 是否可见、模型是否可见、宿主与容器 glibc（仅供记录）、补丁记录、
权重索引引用的分片、API key、端口、磁盘。不应有 ❌。

---

## 6. 腾出 NPU，再启动

按第 5 节流程，在创建新容器前先确认旧模型已停止、端口和 16 个 die 已释放。旧模型曾占用每个 die 约 63 GB / 65 GB，以现场读数为准。新模型加载前再次检查可用容量，计入 provider 在设备 0 的开销。

```bash
npu-smi info | grep -E 'HBM|/ 65536'     # 每个 die 的 HBM-Usage 应降到几 GB
ss -ltn | grep -E ':(802[0-5]|555[7-9]|5560)\b' || echo "ports free"
```

同机还保留其它小模型时：

- 本服务需要 16 个 die 全部参与（DP4 × TP4）；每个 die 需要至少
  `DSV41_GPU_MEM_UTIL × 总 HBM` 的**空闲**显存，否则报
  `Free memory on device … less than desired GPU memory utilization`。
  小模型占得少时，可适当调低 `DSV41_GPU_MEM_UTIL`（如 0.85）为它们留出空间；这会改变 KV cache
  容量，需要重新观察启动日志。
- 端口 8020–8025、5557–5560 不能被占用；与旧模型冲突时改 `DSV41_PORT` 系列变量。
- 本项目的清理动作**只**处理自己的进程（见第 9 节），不会终止小模型。

---

## 7. 首次启动（分步验收）

切换时先关闭外部流量，停用 watchdog。按[升级方案](upgrade-v0.35.0rc1-plan.md#7-single-cutover-with-rollback)完成预检后执行 `make serve`。每次加载模型前都会检查主机与可见 cgroup 是否能容纳共享 Engram 和额外预留内存，已分配的池不重复计入。启动参数、补丁、权重清单、HCCL 和镜像共同决定编译缓存目录。首次编译需预留时间和磁盘。

需要前台排障时，先停止后台实例，再执行以下命令。

```bash
bash scripts/serve.sh run
```

下表为历史启动耗时参考。新版本冷启动时间须在 A3 现场确认。

| 阶段 | 典型耗时 | 日志标志 |
|---|---|---|
| Python / CANN 初始化 | 数秒 | `Available plugins for group vllm.platform_plugins` |
| 权重加载（83 个索引分片） | ≈4–5 min | `Loading safetensors checkpoint shards` |
| 引擎初始化 / KV cache / warmup | ≈70 s | `init engine (profile, create kv cache, warmup model) took …` |
| ACL graph 捕获 | 数十秒 | `ACL graph replay is active for the V2 target model` |
| 就绪 | — | `Application startup complete.` |

日志同时写入 `/data/dsv41-v035rc1-perf/logs/serve_*.log`。启动参数回显里应能看到
`max_len=425984 prompt_tokens_details=1`、`offline=1`、`runtime=docker`。

两条已知无害警告（`causal_conv1d_update` / `vllm._deepselect_C`）见
[`troubleshooting.md`](troubleshooting.md) 第 5 节。

### Gate 2：就绪

保持外部流量关闭。四个 rank 就绪后先执行 `make runtime-check`，它会向每个 rank 发出一次带鉴权的短请求。检查当前运行日志中 16 个 worker 的真实 DSpark FULL 执行记录、异步调度、混合 KV、K 值与 SWA 模式。超时、缺少记录、配置不匹配均停止切换。

若此前自动恢复失败并留下排空标记，先停止托管单元并关闭外部入口，确认已整组停机、重新建池和加载新实例。存在排空标记时使用以下命令恢复本机 router，再进行后续验收。

```bash
make resume
```

```bash
curl --noproxy '*' -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8021/health     # 200
```

`make resume` 持有与 watchdog 相同的互斥锁。解除排空前后核对 DP supervisor（8020）、四个 rank、`/router/ready`、池和本次启动记录。`/router/drained` 必须确认无在途请求。恢复后若 `/health` 异常，立即重新排空。禁止手工删除排空标记。

### Gate 3：功能验证

```bash
make smoke
```

确认 `[PASS]` 后按第 11 节执行完整验收。检查重复前缀的 `usage.prompt_tokens_details.cached_tokens`、真实跨 rank 读取及冷请求对照。命令直接读取受保护的配置文件，无需在终端手动导出密钥。

---

## 8. 托管与开机自启

### 8.1 watchdog（手动）

```bash
# 按简明手册配置并核验权重，旧组已停，保持外部摘流
bash scripts/watchdog.sh start          # 自动拉起服务并持续监控
bash scripts/watchdog.sh status
```

手动模式停机时，先在上游摘流，再执行 `bash scripts/watchdog.sh stop --all`。该命令会排空请求并停掉服务和容器组。只有 `stop` 时保留正在运行的服务。

watchdog 在宿主运行：轮询 `/health`；服务异常时先清理**本部署**的残留进程，再确认容器在运行
（`container.sh up`），然后重启服务。冷启动宽限期、失败冷却等参数见 `config/dsv41.docker.env.example`。

### 8.2 systemd（推荐，开机自启）

```bash
cp systemd/dsv41-container.service /etc/systemd/system/
# 可选的 /etc/dsv41.env 归 root 所有，权限 0600。验收命令须使用相同的覆盖配置。
systemctl daemon-reload
systemctl enable --now dsv41-container
systemctl status dsv41-container
```

`container.sh up` 完成后，systemd 以前台方式监督 `watchdog.sh run`。`systemctl stop dsv41-container` 只停止 watchdog，模型和 Docker 容器继续运行。查看 `journalctl -u dsv41-container`，对 failed 状态报警。手动后台模式和 systemd 只能选一种。

确认独立池异常后，先在 `/run/dsv41-perf` 标记排空，再取消池就绪状态。任一步写入失败都会停止 router 并让 watchdog 失败退出。保持入口关闭，检查挂载和权限后按回滚流程处理。watchdog 等待 `/router/drained`，默认最长 120 秒，超时可能中断长流。随后按 router、worker、provider、MetaService 顺序停机。恢复时先检查各 rank、池身份与 `runtime-check`，通过后解除排空。连续健康满 600 秒才重置两次重建额度。耗尽后进程非零退出，保持入口关闭并按切换方案回滚。不要通过无限重启单元绕过限制。

---

## 9. 日常运维

### 更新服务参数

使用生产模板的手动部署，在旧配置下摘流并执行 `bash scripts/watchdog.sh stop --all`，再按[简明手册](production-perf.md)更新和启动。下面的分步流程适用于独立验收或 systemd 托管。

1. 关闭外部入口。systemd 模式执行 `systemctl stop dsv41-container`，手动托管执行 `make watchdog-stop`。不要同时使用两套托管。Docker 模式拒绝 `watchdog.sh restart`，避免旧参数继续生效。
2. 保留旧配置，先执行 `make drain-stop`。它获取托管锁，等待请求结束再停止 router 与 worker。涉及池、拓扑、SWA、镜像或挂载时，再执行 `make container-down`。若 Docker 无法确认容器状态、worker 未退出或池身份异常，停止操作并查明原因。停止 provider 和 MetaService 前会核实两者的容器 ID 和归属。禁止单独删除 provider。
3. 更新配置，保持实例标识和 PID 目录一致。挂载或镜像变化时执行 `make container-recreate`，其他情况执行 `make container-up`。按第 5 节复核探针，执行 `make serve`。
4. 等待 supervisor、四个 rank 与 router 就绪，在外部入口关闭时执行 `make resume`。它检查当前配置指纹与真实草稿图执行记录。若改为内置均衡或新实例没有排空标记，跳过 `make resume`，按第 7 节首次启动流程执行 `make runtime-check`。
5. 完成第 11 节验收，再执行 `systemctl start dsv41-container` 或恢复原有手动托管。确认托管状态和健康检查后逐步开放流量。失败则保持外部入口关闭并回滚。

| 目的 | 命令 |
|---|---|
| 总体状态 | `bash scripts/doctor.sh` / `STATUS=1 bash scripts/serve.sh` / `bash scripts/watchdog.sh status` / `bash scripts/container.sh status` |
| 看日志 | `tail -f /data/dsv41-v035rc1-perf/logs/serve_*.log`，`router.log`，`watchdog.log` |
| 重启服务 | 按本节更新服务参数流程执行 |
| 只重启 router | `ROUTER_RESTART=1 bash scripts/serve.sh` |
| 停服务 | 手动模式摘流后执行 `bash scripts/watchdog.sh stop --all`。systemd 模式先执行 `systemctl stop dsv41-container`，再执行 `make drain-stop` 和 `make container-down` |
| 清理残留进程 | 先停止托管，再运行 `bash scripts/kill_vllm.sh --dry-run` 确认清理范围 |
| 进入容器 | `bash scripts/container.sh shell` |
| 在容器里跑压测 | `bash scripts/container.sh exec python3 scripts/bench_2k.py` |
| 改服务参数（上下文、批大小等） | 先排空停机，再修改并按本节流程重启验收 |
| 改挂载 / 路径 / 镜像 | 按本节流程整组停机后更新并重建 |
| 停容器 | 停托管、排空并停 worker 后执行 `make container-down` |

### 清理范围（只动自己）

`serve.sh` 在启动 vLLM 和 router 前导出 `DSV41_PROC_TAG=dsv41-<端口>`，服务的所有进程
（含 spawn 出来的 worker、变成孤儿的 worker）都继承它。以下动作**只**处理：serve 主进程树、
router，以及带这个标记的进程：

- watchdog 重启前的 `dsv41_cleanup_residual`
- `STOP=1 bash scripts/serve.sh`
- `bash scripts/kill_vllm.sh`（默认；`PORT=` 可进一步限定到某个端口）

同机其它 vLLM / NPU 任务（包括名字同样是 `VLLM::` 的 worker）不会被终止。需要旧的“整机清扫”
行为时才显式使用：`bash scripts/kill_vllm.sh --all` 或 `DSV41_CLEAN_ALL_VLLM=1`。
`doctor.sh` 会区分“本部署进程”和“本机其它 `VLLM::` 进程”。

---

## 10. 关键参数：本次的默认值

| 参数 | 默认 | 说明 |
|---|---|---|
| `--max-model-len` | **425984** | `DSV41_MAX_MODEL_LEN`（= 3328 × 128，与 `--block-size 128` 对齐）。比 1M 更宽松的 KV 预算；改动会进入编译缓存 key，**首次启动需要冷启动**。切换窗口保持当前长度。 |
| `--enable-prompt-tokens-details` | **on** | `DSV41_ENABLE_PROMPT_TOKENS_DETAILS=1`；响应 `usage.prompt_tokens_details.cached_tokens`。流式请求需 `stream_options.include_usage`。 |
| 离线环境变量 | on | `DSV41_OFFLINE=1`：`HF_HUB_OFFLINE`、`TRANSFORMERS_OFFLINE`、`HF_DATASETS_OFFLINE`、`VLLM_NO_USAGE_STATS`、`DO_NOT_TRACK`，避免启动时探测外网超时 |
| 其余 | 同 [`deployment.md`](deployment.md) 第 6 节 | DP4/TP4、V2 runner、DSpark K=5、FULL_DECODE_ONLY 37 桶、prefix caching、Engram CPU offload、`--block-size 128` 等 |

历史吞吐和显存数据使用 1M 上下文。425984 下的实际 KV 容量以启动日志为准。自行调整长度时建议取 128 的整数倍（与 block size 对齐）。

默认 `DSV41_SWA_BOUNDED_REPLAY=0`。如另行验收 `1`，须先关闭入口、排空、停止托管和服务，在旧配置下 `make container-down`，再切换设置、`make container-up` 并按升级方案执行全部检查。回退同理。禁止仅重启 router。启用时 router 按 128 token 扣减可复用前缀估计。

---

### Memcache DRAM KV offload

- 现网旧版每 worker 16 GiB，16 个 worker 对应新版全机 `DSV41_KV_POOL_GIB=256`。删除旧变量 `DSV41_KV_DRAM_GIB_PER_WORKER`。检查配置文件、systemd 和导出变量，早期示例中的显式 `128` 会覆盖新默认值。已有池须按第 9 节先排空并整组停机，再改容量重建。独立 LocalService 分配总量，worker 提供 0GB，所有配置使用相同上限。
- 现网约 1 TB 主存。分配前检查宿主和 cgroup 可用内存，默认要求约 526 GiB（256 GiB 池 + 约 206 GiB 共享 Engram + 64 GiB 预留）。池已分配后，模型加载前再次检查约 270 GiB。按历史峰值核实 `DSV41_HOST_RESERVE_GIB`。独立核对 NUMA 大页、共享内存、memlock 和设备 0 余量。
- 先核实 HDK、固件、HCCS、LingQu ≥ 1.5。缺少必要条件时停止切换。禁用池须先停止旧组，再显式配置 `DSV41_KV_OFFLOAD=0` 和 `DSV41_ALLOW_REDUCED_PROFILE=1`。
- 容器名后缀为 `-mmc-meta` 与 `-mmc-provider`。5100、6100、8100 只监听本机。用 `bash scripts/container.sh pool-health` 核对身份、启动时间、配置和 DRAM 容量。探针执行临时键写入与回读。
- 运行中丢失提供者时，watchdog 停止服务后重建整组，最多尝试两次。流量入口需另设健康检查。不得仅重启提供者后让旧 worker 重连。

## 11. 升级与回滚

按[切换方案](upgrade-v0.35.0rc1-plan.md#7-single-cutover-with-rollback)逐项验收。入口保持关闭，依次执行 `make runtime-check`、`make smoke`、`make serving-test`、`make acceptance`。最后一项在外置路由且开启池时会多次发送约 70K token 的请求，验证随机记录、局部修改、跨 rank 回读与随机盐冷请求，须在无业务流量时执行。本地和跨 rank 的重复请求至少复用 90% 和 80%。编辑分支按实际相同 token 前缀检查，允许一个保留间隔、一个块及可选重放窗口的损失，且至少复用相同部分的 80%。多轮复用至少达到相同前缀的 90%，加盐请求须明确报告零命中。仅命中一个块会失败。检查长上下文、真实跨 rank 后端读取、图捕获、内存及服务指标后再恢复流量。如失败，停止新 watchdog、服务、容器组，恢复旧目录、配置、镜像与状态，重启旧服务并验证。

## 12. 故障排查

先跑：

```bash
bash scripts/doctor.sh
tail -n 200 /data/dsv41-v035rc1-perf/logs/serve_*.log
bash scripts/container.sh status
```

| 症状 | 原因 | 修复 |
|---|---|---|
| `container.sh up`：`本机没有镜像` | tag 不同或未 load | `docker images`；`docker load -i <tar>`；设置 `DSV41_IMAGE` |
| `缺少必需的挂载源 …` | 驱动 / npu-smi 不在默认位置 | 确认 `/usr/local/Ascend/driver/lib64`、`/usr/local/bin/npu-smi` |
| `DSV41_PID_DIR 不能是 /tmp` | docker 运行时 pid 目录要整体挂载 | `DSV41_PID_DIR=/run/dsv41-perf` |
| 探针 `ImportError` / `libXXX.so: cannot open` | 驱动库未挂载或环境缺失 | `container.sh shell` 后 `ldd` 对应库；确认挂载，检查 `scripts/image_env.sh` |
| 探针 `npu_count` < 16 | 设备未进容器 | `ls /dev/davinci*`（应 16 个 + manager）；确认 `DSV41_DOCKER_PRIVILEGED=1` 且已 `recreate` |
| `Free memory on device … less than desired …` | 这些 die 的 HBM 被其它进程占用 | 停掉占用者，或调低 `DSV41_GPU_MEM_UTIL` |
| `Address already in use` | 8020–8025 / 5557–5560 被占用 | 释放端口或改端口配置 |
| 启动阶段长时间无输出、疑似访问外网 | 离线变量没生效 | 日志里确认 `offline=1`；`DSV41_OFFLINE=1` |
| 启动报 `max_model_len` / block 相关错误 | 长度超出 KV 预算或未与 block 对齐 | 确认长度是 128 的整数倍（默认 425984 = 3328 × 128），容量不足时回滚 |
| `serve.sh` 报 `容器 dsv41-v035rc1-perf 未运行` | 容器停了 | `bash scripts/container.sh up` |
| 改了挂载没生效 | 容器参数创建时固化 | `bash scripts/container.sh recreate` |
| watchdog 反复重启 | 服务确定性启动失败 | `watchdog.sh stop` 后 `serve.sh run` 看完整错误 |
| 请求 401 / 404 | 缺 Bearer / `model` 名不一致 | 带 `Authorization`；`model` 必须是 `dsv41` |
| Ctrl-C 没停掉 `serve.sh run` | 非交互 TTY 下 docker exec 不转发信号 | 交互终端里运行（自动 `-it`），或另开终端 `STOP=1 bash scripts/serve.sh` |

更多通用问题见 [`troubleshooting.md`](troubleshooting.md)（含 docker 运行时专节 4b）。

---

## 13. 上线检查清单

- [ ] `docker images` 能看到 `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3`
- [ ] `config/dsv41.local.env`：`DSV41_RUNTIME=docker`、模型路径、**强随机** `DSV41_API_KEY`、`DSV41_PID_DIR=/run/dsv41-perf`
- [ ] 两份项目配置和 systemd 覆盖文件如存在，均为服务用户所有的普通文件，权限 `0600` 或 `0400`
- [ ] 生产使用 `DSV41_LB_MODE=external`、`DSV41_KV_OFFLOAD=1`、`DSV41_ALLOW_REDUCED_PROFILE=0`、`DSV41_SWA_BOUNDED_REPLAY=0`
- [ ] 停流前 `make checkpoint` 通过，完成回滚准备
- [ ] 旧组已停、HBM 已释放、端口空闲，随后 `make container-up` 和 `make verify` 通过
- [ ] **Gate 1**：`make probe` → `npu_count 16`
- [ ] `apply_patches.sh verify` 通过；`doctor.sh` 无 ❌
- [ ] **Gate 2**：`/health` = 200，`/v1/models` 列出 `dsv41`
- [ ] `make hccl`、`make runtime-check`、`make serving-test` 和完整 `make acceptance` 均已通过
- [ ] **Gate 3**：`make smoke` 通过，重复前缀本地及跨 rank 复用分别达到 90% 和 80%，确认跨 rank 后端读取增长
- [ ] 仅启用一个 watchdog，确认接管检查通过、无反复重启，已配置故障告警
- [ ] 服务只监听内网；防火墙（当前 firewalld 未运行）按需放行 8021

---
