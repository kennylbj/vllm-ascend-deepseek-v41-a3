# vllm-ascend-deepseek-v41-a3

**首选 DeepSeek-V4.1-Flash-1214-w4a8-Ascend，兼容 DeepSeek-V4.1-Flash-1017-w8a8。**
1214 W4A8 已在单机 8×Ascend 910C（A3，16 die）上成功部署运行。建议使用 Docker，另保留原生 rootfs 路径。
本次新增优化的性能和数值正确性尚待生产服务器验证。

> DeepSeek-V4.1-Flash-1214-w4a8-Ascend is the preferred model on one 8-card
> Ascend A3 node. Existing 1017 W8A8 deployments remain supported. The new
> performance profile defaults to `optimized`. Its performance is pending A3 validation.

**升级现有部署**请保留原 `DSV41_MODEL` 和本地配置。新旧部署均默认开启 `optimized`。
补丁序列和静态编译挂载已变更，首次升级请按[升级、验收与回退](docs/performance-1214.md)
重建容器。后续可设置 `DSV41_PERF_PROFILE=baseline` 并重启服务关闭全部新增优化。

---

## 特性

- **原生 rootfs**：把 `quay.nju.edu.cn/ascend/vllm-ascend:v0.34.0rc1-a3`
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
  37 个 ACL graph 桶、默认 360448 上下文（可调至 1M）、prefix caching、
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
- **A3 性能优化**覆盖静态编译、每 API 进程 4 个 renderer 线程、DSA 元数据、Triton 槽位映射及标量计算、RoPE、条件 QNorm 量化融合与 Engram WKV 分片。见[开关与适用条件](docs/performance-1214.md)。

## 历史实测吞吐（1017 W8A8，DP2/TP8）

以下数据含冷启动和显存，均来自旧部署。当前 1214 W4A8 默认 DP4/TP4 的数据需重新采集。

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

单前缀是同一热 prompt；双前缀用 `scripts/bench_dual.py` 让两个长前缀分别落到
两个 DP rank，更接近 DP2 实际并发能力。8K→1024 双前缀 @c16 实测约 1.34k tok/s；
完整表和方法见 [`docs/performance.md`](docs/performance.md)。

冷启动（权重加载 + KV cache + 图捕获）约 **6 分钟**；权重每 die 约
38.7 GiB。16384 批次下激活峰值约 8.2 GiB，KV cache 约 6.7 GiB
（**1,268,538 tokens / DP rank**，1M 上下文并发 1.21×）；8192 批次约为
9.7 GiB / 2.09M tokens。32768 在 1M 上下文下放不进 55 GiB 预算。以上显存数据均为
`--max-model-len 1048576` 下实测（默认值现为 360448，未重新采集）。测量方法与
取舍见 [`docs/performance.md`](docs/performance.md)。

## 软硬件基线

| 项 | 版本 / 配置 |
|---|---|
| 硬件 | 单机 8×Ascend 910C（A3，每卡 2 die → 16 device，64 GB HBM/die） |
| 架构 / OS | aarch64 / Linux（Ascend 驱动 25.2.1） |
| 镜像 | `quay.nju.edu.cn/ascend/vllm-ascend:v0.34.0rc1-a3` |
| CANN | 9.3.0（镜像内 `/usr/local/Ascend/cann-9.3.0.P257`） |
| Python | 3.12.13（镜像内） |
| vLLM | 0.34.0（`62d4bc3`） |
| vLLM Ascend | 0.34.0rc1（`f76408ca5`） |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| transformers | 5.14.1 |
| 首选权重 | [x0ken0/DeepSeek-V4.1-Flash-1214-w4a8-Ascend](https://www.modelscope.cn/models/x0ken0/DeepSeek-V4.1-Flash-1214-w4a8-Ascend)，路由专家 W4A8，注意力投影 W8A8 |
| 兼容权重 | `Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8`，W8A8_DYNAMIC，728 GB / 142 shard |
| 上下文 | 默认 360,448 tokens（`DSV41_MAX_MODEL_LEN`，可调至 1,048,576） |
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
│   ├── performance.sh           # 性能配置与静态编译目录
│   ├── bench_performance.py     # 冷热前缀、四路并发、分 rank 指标
│   ├── bench_2k.py              # 2K prompt 吞吐（单前缀）
│   ├── bench_8k.py              # 8K prompt + 接受率（单前缀）
│   ├── bench_dual.py            # 双前缀 DP2 并发吞吐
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

以下为新建 Docker 部署，要求已加载 `quay.io/ascend/vllm-ascend:v0.34.0rc1-a3` 并有设备和 Docker 权限。使用项目根目录，详见[离线部署](docs/offline-deployment.md)。选择原生 rootfs 时使用[原生部署指南](docs/deployment.md)，该路径尚未在本版本验收。

### 准备权重

建议在本地 NVMe 单独预留 700 GiB 以上供 1214 下载及重组，镜像、缓存和旧模型另计。离线节点先从联网机复制整个目录。已有完整权重可跳过下载与重组。

```bash
modelscope download --model x0ken0/DeepSeek-V4.1-Flash-1214-w4a8-Ascend \
  --local_dir /data/DeepSeek-V4.1-Flash-1214-w4a8-Ascend
(
  set -e
  cd /data/DeepSeek-V4.1-Flash-1214-w4a8-Ascend
  sha256sum -c SHA256SUMS
  bash engram_int8/reassemble_engram_weights.sh
  test -s engram_int8/layers_1_engram_embed.weight.safetensors
  test -s engram_int8/layers_14_engram_embed.weight.safetensors
  test -s engram_extra.safetensors
  test -s optional/quarot.safetensors
)
```

只有 `.part-*` 分片时无法加载。请保留 scale、视觉、MTP、索引、量化描述和 optional 等配套文件。使用 `--quantization ascend`，无需修改模型 JSON。继续使用 1017 W8A8 时，将 `DSV41_MODEL` 指向原目录，跳过上述 1214 专用步骤。

### 启动与检查

```bash
# 仅首次配置，修改模型路径、状态目录和 API 密钥
cp -n config/dsv41.docker.env.example config/dsv41.local.env
$EDITOR config/dsv41.local.env
bash scripts/container.sh up
bash scripts/apply_patches.sh --deployment verify
bash scripts/doctor.sh --probe
bash scripts/serve.sh
STATUS=1 bash scripts/serve.sh
```

首次静态编译可能延长启动时间。等 `/health` 返回 HTTP 200 后，在有测试依赖的主机上执行以下命令。默认 external 模式使用 router 8021、supervisor 8020、rank 8022–8025。

```bash
. scripts/common.sh
export DSV41_BASE_URL="http://127.0.0.1:$DSV41_PORT"
python3 tests/smoke_test.py
bash scripts/doctor.sh
curl --noproxy '*' "$DSV41_BASE_URL/router/stats" -H "Authorization: Bearer $DSV41_API_KEY"
```

生产环境建议由 watchdog 托管：

```bash
bash scripts/watchdog.sh start      # 自动拉起服务并持续监控
bash scripts/watchdog.sh status
bash scripts/watchdog.sh stop       # 只停 watchdog，不影响正在运行的服务
```

停止并清理全部进程：

```bash
bash scripts/kill_vllm.sh
```

## 调用示例

```bash
curl --noproxy '*' http://127.0.0.1:8021/v1/chat/completions \
  -H "Authorization: Bearer $DSV41_API_KEY" \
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

- **鉴权**：`DSV41_API_KEY` 为空时服务不带鉴权，脚本会显式警告；请设置强随机
  key，并仅在可信网络内使用。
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
| [performance-1214.md](docs/performance-1214.md) | 1214 优化开关、一次升级、压测、验收与回退 |
| [performance.md](docs/performance.md) | 1017 历史吞吐、显存模型、每个参数的收益与代价 |
| [patches.md](docs/patches.md) | vLLM 与 Ascend 补丁和验收 |
| [troubleshooting.md](docs/troubleshooting.md) | 症状 → 原因 → 修复 |
| [api.md](docs/api.md) | OpenAI 兼容接口、SDK、Claude Code |

## 许可证与致谢

本仓库以 **Apache-2.0** 发布。补丁修改的文件来自
[vLLM](https://github.com/vllm-project/vllm) 与
[vLLM Ascend](https://github.com/vllm-project/vllm-ascend)（Apache-2.0）。
模型权重由 Eco-Tech 发布（模型卡片标注 MIT License），本仓库不分发权重。
完整声明见 [`NOTICE`](NOTICE)。
