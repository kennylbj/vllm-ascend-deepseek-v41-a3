# vllm-ascend-deepseek-v41-a3

单机 Atlas A3，Linux ARM64，16 个逻辑设备。生产使用本地 Docker 镜像 `v0.35.0rc1-a3` 和已重组的 x0ken0 1214 W4A8 权重。
**部署请看 [watchdog 启停与回退简明手册](docs/production-perf.md)。** 若上版启动报 `_model_dim`，请先看手册开头的故障容器重建步骤。 本版已做离线验证，尚未在 A3 上验收。

Docker 生产模板默认启用小批次 Fused MC2，使用独立容器和缓存目录。现有部署不会自动切换到新模板。

## 特性

- **原生 rootfs**：把 `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3`
  (linux/arm64) 按 OCI 层直接拉取解包(该路径尚未在本版本上验收)，容器镜像里的预编译算子、CANN 9.3.0、
  Python 3.12.13 原样复用，host NPU driver 直连；与机器上其它 vLLM 环境完全隔离。
- **一键可复现**：manifest 解析、whiteout 处理、SHA-256 校验、执行位修复全部脚本化。
- **离线 / 旧 glibc：docker 运行时**（`DSV41_RUNTIME=docker`）：直接使用本机已
  `docker load` 的镜像，vLLM 跑在长驻容器里（宿主 glibc 2.28 也没问题）；无需访问
  registry、无需在宿主安装 Python 3.12。见
  [`docs/offline-deployment.md`](docs/offline-deployment.md)。
- **只清理自己的进程**：服务进程带有 `DSV41_PROC_TAG`，watchdog 重启、`STOP=1`、
  `kill_vllm.sh` 都只处理本部署，不会误杀同机其它 vLLM / NPU 任务。
- **生产级启动参数**：DP4/TP4、HCCL 1024 MB、DSpark K=5、FULL_DECODE_ONLY
  37 个 ACL graph 桶、目标 425984 上下文（上机验收时核对 KV 容量）、prefix caching、
  `prompt_tokens_details`、Engram CPU offload。
- **少量正确性补丁**：Memcache 查询异常处理、V4.1 prompt 编码安全等，应用记录可校验。
- **前缀/ KV 感知路由**：external LB 模式下 DP0–DP3 各自监听独立端口，router 消费
  vLLM KV 事件，按最长 token 前缀把相同 system prompt / 长文档粘到同一 rank；
  默认的 `cost` 策略以 token 为单位给各 rank 打分（未命中 prompt + prefill 排队量 +
  KV 饱和罚分），不再只看请求数，`DSV41_ROUTER_POLICY=legacy` 可回退。详见
  [`docs/router.md`](docs/router.md)。
- **日志分析**：`scripts/analyze_serve_log.py` 从 serve 日志量化输出 tok/s 的停顿占比、
  各 rank 的吞吐、KV 饱和，用于前后对比（`docs/performance.md` 第 7 节）。
- **无人值守**：`watchdog.sh` 轮询 `/health`，宽限期 + 自动重启 + 日志轮转。
- **可观测 / 可验证**：冒烟测试、2K 吞吐压测、8K 推测解码接受率压测。

## 实测吞吐

单机 8×910C（DP2/TP8），`completions` 接口，约 2K prompt / 256 output，
temperature=0，DSpark 推测解码；**16384 批次 + external LB/router**（默认批次现为
4096，下表为历史实测），2026-11-02 实测（机器无其它在线流量）：

| 并发 | 单前缀总吞吐 (tok/s) | 双前缀总吞吐 (tok/s) |
|---:|---:|---:|
| 1 | 87.9 | — |
| 2 | 163.7 | 192.1 |
| 4 | 317.5 | 360.4 |
| 8 | 473.6 | 672.9 |
| 16 | 1038.8 | 1084.7 |
| 32 | 1831.6 | **2253.4** |

单前缀是同一热 prompt；历史双前缀用 `scripts/bench_dual.py --prefixes 2 --dp 2` 让两个长前缀分别落到
两个 DP rank，更接近 DP2 实际并发能力。8K→1024 双前缀 @c16 实测约 1.34k tok/s；
完整表和方法见 [`docs/performance.md`](docs/performance.md)。

冷启动（权重加载 + KV cache + 图捕获）约 **6 分钟**；权重每 die 约
38.7 GiB。16384 批次下激活峰值约 8.2 GiB，KV cache 约 6.7 GiB
（**1,268,538 tokens / DP rank**，1M 上下文并发 1.21×）；8192 批次约为
9.7 GiB / 2.09M tokens。32768 在 1M 上下文下放不进 55 GiB 预算。以上显存数据均为
`--max-model-len 1048576` 下实测（默认值现为 425984，未重新采集）。测量方法与
取舍见 [`docs/performance.md`](docs/performance.md)。

## 软硬件基线

| 项 | 版本 / 配置 |
|---|---|
| 硬件 | 单机 8×Ascend 910C（A3，每卡 2 die → 16 device，64 GB HBM/die） |
| 架构 / OS | aarch64 / Linux（切换前核对 HDK 和固件） |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3` |
| CANN | 9.3.0（镜像内 `/usr/local/Ascend/cann-9.3.0.P253`） |
| Python | 3.12.13（镜像内） |
| vLLM | 0.35.0（`4cc0dd4`） |
| vLLM Ascend | 0.35.0rc1（`4ec488863`） |
| torch / torch_npu | 2.13.0+cpu / 2.13.0.post1+dev20261216 |
| transformers | 5.19.0 |
| 权重 | `x0ken0/DeepSeek-V4.1-Flash-1214-w4a8-Ascend`，W4A8，约 490 GiB / 83 个索引分片 |
| 上下文 | 默认 425,984 tokens（`DSV41_MAX_MODEL_LEN`，可调至 1,048,576） |
| 服务名 | `dsv41`（必须与客户端 `model` 一致） |

## 目录结构

```
.
├── config/
│   ├── dsv41.env.example        # 所有可调参数的示例配置
│   └── dsv41.docker.env.example # docker 运行时 / 离线节点预设
├── docs/
│   ├── offline-deployment.md    # 离线 + 旧 glibc 宿主（docker 运行时）完整部署指南
│   ├── deployment.md            # 从零部署（rootfs、权重、补丁、启动、验证）
│   ├── architecture.md          # 进程/端口/rootfs 隔离与请求链路
│   ├── router.md                # external LB / KV 前缀感知路由
│   ├── performance.md           # 实测数据、参数取舍、压测方法
│   ├── patches.md               # 补丁说明与验收
│   ├── troubleshooting.md       # 故障速查表
│   └── api.md                   # OpenAI 兼容 API / SDK / Claude Code 接入
├── examples/
│   ├── curl_chat.sh
│   └── openai_chat.py
├── scripts/
│   ├── common.sh                # 共享配置与进程工具
│   ├── container.sh             # docker 运行时：创建/管理长驻容器（up/exec/shell/down…）
│   ├── setup_rootfs.sh          # 拉取 OCI 镜像 → rootfs（处理 whiteout）
│   ├── oci_extract.py           # 上述脚本的提取实现（仅标准库）
│   ├── apply_patches.sh         # 应用并校验补丁
│   ├── doctor.sh                # 只读预检（硬件/rootfs/权重/补丁/端口）
│   ├── serve.sh                 # 启停 / 状态
│   ├── watchdog.sh              # 健康检查 + 自动重启
│   ├── kill_vllm.sh             # 彻底清理 vLLM / NPU worker
│   ├── patch_utils.py           # 补丁状态判定（含 gate 默认值归一化）
│   ├── prefix_router.py         # external LB 前缀 / KV 感知路由器
│   ├── analyze_serve_log.py     # serve 日志分析（停顿 / lockstep / KV），只读
│   ├── bench_2k.py              # 2K prompt 吞吐（单前缀）
│   ├── bench_8k.py              # 8K prompt + 接受率（单前缀）
│   ├── bench_dual.py            # 多前缀并发吞吐，默认 DP4
│   └── patches/                 # 补丁权威副本
├── systemd/                     # 可选 systemd 单元（含 dsv41-container.service）
├── tests/
│   ├── smoke_test.py            # 在线冒烟测试
│   ├── test_container.py        # 容器命令组装 / 进程清理范围单元测试
│   ├── test_analyze_serve_log.py # 日志分析脚本单元测试
│   ├── test_router_logic.py     # router 前缀/路由/打分/引用计数单元测试
│   ├── test_router_proxy.py     # router 代理路径测试（假 vLLM rank，无需 NPU）
│   └── test_tools.py            # 离线工具单元测试
└── requirements.txt             # 客户端/压测可选依赖
```

## 快速开始

在新目录复制 [Docker 模板](config/dsv41.docker.env.example) 到 `config/dsv41.local.env`（权限 0600）。核对模型路径、填入密钥，首次运行 `make checkpoint`。按[简明手册](docs/production-perf.md)在上游摘流并停掉旧组后执行以下命令。

```bash
bash scripts/watchdog.sh start
bash scripts/watchdog.sh status
```

等待 watchdog、vLLM、router 和池健康后放流。下次停机先摘流，再执行 `bash scripts/watchdog.sh stop --all`。单独的 `stop` 只停 watchdog。更多信息见[环境与排障](docs/offline-deployment.md)和[可选自动切换](docs/automated-cutover.md)。

## 调用示例

```bash
curl --noproxy '*' http://127.0.0.1:8021/v1/chat/completions \
  -H @- <<< "Authorization: Bearer $DSV41_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dsv41",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 128
  }'
```

模型是 reasoning 模型，原始响应中含 `reasoning`（思考）与 `content`（最终答案）。OpenAI SDK 可直接读取 `message.reasoning`；部分 Anthropic 兼容层会把它映射为 `reasoning_content`。
更多客户端示例见 [`docs/api.md`](docs/api.md)。

## 重要提示

- **凭据文件** 在写入密钥前检查 `config/dsv41.local.env`、`config/dsv41.env` 及 systemd 的 `/etc/dsv41.env`。已存在的文件须归服务用户所有，权限为 `0600` 或 `0400`，禁止软链接。
- **KV 容量** 现网原有 16 个 worker，每个 16 GiB。升级时删除 `DSV41_KV_DRAM_GIB_PER_WORKER`，使用全机 `DSV41_KV_POOL_GIB=256`。默认预留 64 GiB 主存（`DSV41_HOST_RESERVE_GIB`），分配前需约 526 GiB 可用主存。
- **Docker 运维** 修改参数前关闭入口、停止托管，使用旧配置执行 `make drain-stop`。按[恢复流程](docs/offline-deployment.md#更新服务参数)重新启动并执行 `make resume`。改为内置均衡或禁用池还需 `DSV41_ALLOW_REDUCED_PROFILE=1`。

- **鉴权** 通过 `DSV41_API_KEY` 配置强随机密钥。Docker 对外服务拒绝空值与示例密钥。服务进程通过环境读取，限制宿主、Docker 和配置文件访问。
- **切换** 保持 `DSV41_SWA_BOUNDED_REPLAY=0`。如需单独验收重放，必须先整组停机并重建池。对外开放前执行 `make runtime-check` 和完整验收。
- **权重路径**：不要随意改动模型目录。vLLM 编译缓存与模型路径相关，改路径等价于
  一次完整的冷启动。
- **NFS 上的权重**：大模型在 NFS 上并发 mmap 可能触发 page-lock 卡死（worker 进入
  D 状态）。长期运行建议先把权重复制到本地 NVMe。
- **清理范围**：watchdog 重启、`STOP=1 serve.sh`、`kill_vllm.sh` 默认只处理**本部署**
  的进程（serve.sh 启动的进程都带 `DSV41_PROC_TAG`，孤儿 worker 也能识别），同机其它
  vLLM / NPU 任务不受影响。只有显式 `DSV41_CLEAN_ALL_VLLM=1`（watchdog/STOP）或
  `kill_vllm.sh --all` 才会清理本机所有 `VLLM::` worker。
- **NPU 显存**：本服务按 `DSV41_GPU_MEM_UTIL`（默认 0.92）要求每个 die 有足够空闲 HBM。
  同机若还有别的模型占着这些 die，需要先停掉，或调低 `DSV41_GPU_MEM_UTIL`。

## 文档

| 文档 | 内容 |
|---|---|
| [offline-deployment.md](docs/offline-deployment.md) | 离线服务器 + 旧 glibc 宿主：docker 运行时完整部署指南 |
| [deployment.md](docs/deployment.md) | 从零到可服务的完整步骤与校验点（rootfs 直跑） |
| [architecture.md](docs/architecture.md) | rootfs 隔离、DP/TP 进程拓扑、端口与 PID |
| [performance.md](docs/performance.md) | 实测吞吐、显存模型、每个参数的收益与代价 |
| [patches.md](docs/patches.md) | vLLM 与 Ascend 补丁和验收 |
| [troubleshooting.md](docs/troubleshooting.md) | 症状 → 原因 → 修复 |
| [api.md](docs/api.md) | OpenAI 兼容接口、SDK、Claude Code |

## 许可证与致谢

本仓库以 **Apache-2.0** 发布。补丁修改的文件来自
[vLLM](https://github.com/vllm-project/vllm) 与
[vLLM Ascend](https://github.com/vllm-project/vllm-ascend)（Apache-2.0）。
生产使用 [x0ken0 1214 W4A8](https://modelscope.cn/models/x0ken0/DeepSeek-V4.1-Flash-1214-w4a8-Ascend)，本仓库不分发权重。
完整声明见 [`NOTICE`](NOTICE)。
