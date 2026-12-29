# Prefix / KV-aware router（external LB）

DP4 下四个 EngineCore 的 **本地 KV cache 互相独立**。默认的 `--data-parallel-size 4`
由一个 ApiServer 按 inflight / waiting / KV 使用率做负载均衡，同一段前缀可能落到
不同 rank，prefix cache 只能各自命中，跨 rank 无法复用。

本仓库提供 `scripts/prefix_router.py`：把 DP server 拆成四个独立的 API 端口，
由路由器根据每个 rank 的 **KV cache block 事件**把相同前缀的请求粘到同一 rank。
这是可选的生产路由模式，也是生产配置使用的模式。

> Docker 生产使用 `DSV41_LB_MODE=external`。退回 `internal` 前须按[运维流程](offline-deployment.md#更新服务参数)排空停机，并显式设置 `DSV41_ALLOW_REDUCED_PROFILE=1`。

## 1. 拓扑与端口

客户端统一访问 router，router 根据 KV 前缀和负载选择 DP0–DP3 的独立 API。每个 rank 使用 TP4。

| 端口 | 进程 | 用途 |
|---:|---|---|
| `8021` | `prefix_router.py` | 客户端入口；SDK / 客户端都指向这里 |
| `8020` | `DP supervisor` | 子 rank 存活聚合，供运维探活 |
| `8022` | `APIServer DP0` | rank0 OpenAI 兼容 API |
| `8023` | `APIServer DP1` | rank1 OpenAI 兼容 API |
| `8024` | `APIServer DP2` | rank2 OpenAI 兼容 API |
| `8025` | `APIServer DP3` | rank3 OpenAI 兼容 API |
| `5557`–`5560` | EngineCore ZMQ PUB | 每个 rank 的 KV cache 事件 |

端口均可覆盖：

```bash
DSV41_PORT=8021                  # router
DSV41_DP_SUPERVISOR_PORT=8020
DSV41_DP_BASE_PORT=8022          # rank0；rankN = base + N
DSV41_KV_EVENTS_BASE_PORT=5557
```

> 单机 4 个 DP rank 时 `--data-parallel-size-local=4`；多机部署需要按节点拆分
> local size 与 start rank，本仓库当前只验证单机 A3。

## 2. 启用

```bash
# config/dsv41.local.env
DSV41_LB_MODE=external
DSV41_DP=4
DSV41_TP=4
DSV41_KV_EVENTS=1
DSV41_DP_SUPERVISOR_PORT=8020
DSV41_DP_BASE_PORT=8022
DSV41_KV_EVENTS_BASE_PORT=5557
DSV41_ROUTER_POLICY=cost          # cost（默认）| legacy，见 3.2
DSV41_ROUTER_KV_HIGH=0.90         # KV 使用率 ≥ 此值视为饱和
DSV41_ROUTER_SAT_PENALTY=32768    # 饱和/排队 rank 的罚分（token）
DSV41_ROUTER_PREFILL_WEIGHT=0.5   # 已排队 prefill token 的权重
DSV41_ROUTER_LOAD_INTERVAL=2      # 抓取 /metrics 的间隔（秒），0 关闭
DSV41_ROUTER_MAX_SKEW=8           # cost 与 legacy 均使用

bash scripts/serve.sh
STATUS=1 bash scripts/serve.sh
```

`serve.sh` 会：

1. 用 `--data-parallel-multi-port-external-lb` 启动 DP supervisor；
2. 子进程自动得到 `--data-parallel-rank 0`–`3`、端口 `8022`–`8025`；
3. 给 vLLM 传 `--kv-events-config`；publisher 会按 rank 自动把端口偏移到
   `5557`–`5560`；
4. 启动 router，监听 `DSV41_PORT`，把请求转发到各 rank；
5. 健康检查仍以 `http://127.0.0.1:8021/health` 为准。router 在**所有 rank 都
   健康**、未排空且启用的池仍匹配时返回 200。

排空标记存在、池就绪文件消失或被替换时，`/health` 和新推理请求返回 503。`/router/ready` 检查 rank 和池代际，排空时也可以返回 200，仅供本机恢复使用，禁止用作入口健康检查。`/router/drained` 仅在排空中且已接收的请求全部结束后返回 200，计数覆盖读取请求体、分词和流式输出。`/router/stats` 提供 `draining` 和 `replay_tokens`。排空只约束经 router 进入的流量，必须限制直连端口。

`DSV41_SWA_BOUNDED_REPLAY` 默认为 `0`。另行验收 `1` 时，重放层可能不发窗口缓存事件。router 在匹配所有已观察组后再扣减 128 token（按块向上取整）。该值用于选路，真实命中以引擎指标为准。切换须重建池和 worker。

只重启路由器（不动 vLLM，约 1 秒中断）：

```bash
ROUTER_RESTART=1 bash scripts/serve.sh
```

## 3. 路由算法

### 3.1 KV 事件 → 前缀指纹链

vLLM 的 `BlockStored` 事件包含：

- `block_hashes`：本次新写入的 block hash；
- `parent_block_hash`：前缀链上的父 block；
- `token_ids`：这些 block 的 token；
- `block_size`：默认 128；
- `group_idx` / `kv_cache_spec_sliding_window`：所属 KV cache group，以及滑窗大小
  （非滑窗组不带该字段）。

router 不依赖 vLLM 内部的 hash 算法，而是自己维护一条 **token 指纹链**：

```
digest_0 = BLAKE2b(tokens[0:128])
digest_i = BLAKE2b(digest_{i-1} || tokens[i*128:(i+1)*128])
```

每个 rank 保存按插入顺序排列的 digest 集合。收到请求时：

1. 调一次 `/tokenize` 得到 prompt token（在健康 rank 间轮询，避免所有 tokenize
   压在 rank0 的 API server 上；按 messages/prompt 缓存，避免重复 tokenize）。
   v0.35 的 `/tokenize` 接受顶层 `reasoning_effort`、`documents`、`response_format`。
   保留用户的 `chat_template_kwargs` 和 schema 键顺序。带盐、额外键和图像的请求跳过
   前缀亲和性，仍按原请求转发。忽略远端、部分块及带额外键的存储事件，rank 失联时清空本地索引。
2. 计算 prompt 的前缀 digest 链；
3. 对每个 rank 按下面的混合缓存规则求最长可复用长度；
4. 按 3.2 的策略在各 rank 之间打分选择。

**混合缓存命中规则。** DeepSeek-V4.1 有多个 KV cache group，vLLM 取所有组里最短的命中：

- 无滑窗的组（完整历史）：前缀里的**每个** block 都要在；
- 滑窗组：只需要命中点之前的 `ceil((window-1)/128)` 个 block（前缀比这短时则需要全部）。

某个组把窗口状态淘汰掉后，即使完整历史还在，可复用长度也会缩短到该组仍有连续
窗口状态的位置。开启投机解码时 vLLM 会再多要求一个 block，router 不模拟这一点，
预测最多偏长 128 token。

同一 block 由多个组发布。router 按 `(group_idx, block_hash)` 记引用，`BlockRemoved`
只递减对应组的引用。滑窗组跳过部分 block 时，事件里的 `block_hashes` 只列保留的块，
`token_ids` 仍覆盖整段，位置无法从该事件本身读出；router 用同一 hash 在完整历史组
（vLLM 先发布）里的记录定位，查不到的忽略。索引只接受本地 GPU/NPU 事件和省略
`medium` 的旧事件，CPU、DRAM 和远端事件不参与本地亲和估算。父块在任何组里都未知时
跳过该段，避免把前缀中间的块当作起点。block 大小与 `--block-size` 不同的事件忽略。

纯文本的空 `mm_processor_kwargs` 和 `media_io_kwargs` 与省略等价。盐、LoRA、多媒体和额外键绕过分词，仅按已知负载选路。SSE 的角色、空增量和心跳保留待处理量，正文、推理或工具增量才释放。旁路观察最多保留 64 KiB，编码或格式未知时回退到原有释放方式。上游字节直接转发。

### 3.2 打分策略（`DSV41_ROUTER_POLICY=cost`，默认）

对每个健康 rank 计算一个分数，**单位全部是 token**，取最低者（并列取 active 更少者）：

```
score(rank) = 该 rank 上未命中的 prompt token
            + PREFILL_WEIGHT × 该 rank 上已派发、尚未产出有效生成内容的 prefill token
            + SAT_PENALTY    （若该 rank 饱和：KV 使用率 ≥ KV_HIGH，或 num_requests_waiting > 0）
```

- 前缀命中越长，未命中 token 越少，所以亲和性自然保留；
- 已排队的 prefill 越多分数越高，一批冷请求会自动摊到各 rank（router 自己记账，
  不依赖抓取延迟）；
- 饱和判断来自每 `LOAD_INTERVAL` 秒抓取的 rank `/metrics`
  （`vllm:kv_cache_usage_perc`、`vllm:num_requests_waiting`）；数据超过 10 s 视为过期并忽略；
- 当评分最低的 rank 的新鲜 KV 占用达到 `KV_HIGH` 时，优先选有明确余量的健康 rank。
  该 rank 的新鲜占用必须低于 80% 和 `KV_HIGH`，等待数为零，且按
  `vllm:cache_config_info` 的 `kv_cache_size_tokens` 估算，空余 KV 能容纳完整输入。
  无法确认余量时使用原评分，长前缀的亲和收益仍可抵消软罚分。

三个参数都是经验值（默认 `KV_HIGH=0.90`、`SAT_PENALTY=32768`、`PREFILL_WEIGHT=0.5`），
需要用自己的负载调；改完 `ROUTER_RESTART=1 bash scripts/serve.sh` 即可生效。

**为什么不能只按请求数均衡。** 2026-11-04 的生产日志（见 `docs/performance.md` 的
“DP lockstep 与 prefill 停顿”）里，平均 prompt 约 66–84K token，每个 rank 的 KV 只有
848,184 token，实际并发被 KV 而不是 `--max-num-seqs` 限制。09:40–10:40 rank0 的 KV
长期 86–87%（p90 约 97%）并有约 3 个请求排队，rank1 只有 46–58%；两边 active 请求数
只差 1–2 个，所以按请求数的旧策略看不到这个失衡，rank0 因 KV 抖动命中率从 84% 掉到 58%。

`/router/stats` 的 `spills` 是“没有选中命中最长的 rank”的次数，`sat_avoid` 是“因为饱和罚分
或高水位避让改变了选择”的次数，`fallback` 统计无本地前缀估算收益的选择，含绕过和分词失败。

**legacy 策略**（`DSV41_ROUTER_POLICY=legacy`，回退用）：命中最长者优先；并列取 active 少者；
没有命中时先查 `sticky` 表（`prompt body hash → rank`，最多 50k 条，LRU），再取 active 最少者；
目标 rank 的 active 比另一个多出 `DSV41_ROUTER_MAX_SKEW`（默认 8）时强制切换。

> 这是一个**前缀亲和（prefix-affinity）**路由器，不是全局最优调度器。它能做的是：减少
> 重复 prefill、避免某个 rank KV 打满。它**不能**消除 DP+EP 的 lockstep 停顿（一个 rank 的
> 长 prefill 会拖慢其他 rank 的 decode），那部分见 `docs/performance.md`。

### 3.3 KV 事件的边界情况

- **短于 128 token 的 prompt 不会产生 `BlockStored`**，因此没有亲和信息；
  这类请求只按 prefill 排队量 / 饱和 / active 打分。
- 事件流从 router 启动时开始消费。router 重启后，旧 KV cache 不会重放，
  需要新请求重新填充 digest；如需干净状态可重启 vLLM 或调用 vLLM 的
  reset prefix cache 接口。
- `AllBlocksCleared` 或事件序号不连续会清空该 rank 的 digest 表和已知的 group 列表
  （计入 `digest_resets`），之后从新事件重新学习。
- 事件积压时 publisher 有 HWM。router 对**当前存活**的 digest 设 200k 上限，超出时
  淘汰最旧的 10%（计入 `digest_evicted`，并打 WARNING）。正常情况下存活 digest 只有
  KV 池大小量级（本部署约 8K），不会触发。
  - 旧版本按“累计插入次数”计数，约每 20 万个新 block 就会把整个 rank 的 digest 全部
    清空（vLLM 不重放事件，之后该 rank 的已缓存前缀对 router 不可见）。现已修复；
    按 2026-11-04 日志里 vLLM 的未命中 token 计数推算，那次运行里每个 rank 大约各发生过
    一次（旧版不记录，无法直接确认）。新版用 `digest_evicted` / `digest_resets` 可见。

## 4. 观测

```bash
# 健康（所有 rank 都健康才 200）
curl --noproxy '*' http://127.0.0.1:8021/health

# 路由统计；配置了 API key 后必须带 Bearer
curl --noproxy '*' http://127.0.0.1:8021/router/stats \
  -H @- <<< "Authorization: Bearer ${DSV41_ROUTER_STATS_TOKEN:-$DSV41_API_KEY}"
```

返回示例（以两个 rank 为例，数值仅为示意）：

```json
{
  "policy": "cost",
  "ranks": [
    {"url": "http://127.0.0.1:8022", "active": 9, "healthy": true, "cached_prefix_digests": 8139,
     "full_groups": 2, "window_groups": 10,
     "inflight_tokens": 612000, "pending_prefill": 41000, "kv_usage": 0.77, "waiting": 0},
    {"url": "http://127.0.0.1:8023", "active": 9, "healthy": true, "cached_prefix_digests": 5224,
     "full_groups": 2, "window_groups": 10,
     "inflight_tokens": 540000, "pending_prefill": 0, "kv_usage": 0.52, "waiting": 0}
  ],
  "digest_evicted": 0,
  "digest_resets": 0,
  "requests": 2132,
  "affinity_hits": 2020,
  "fallback": 105,
  "spills": 4,
  "sat_avoid": 11,
  "events": 5715276
}
```

- `cached_prefix_digests`：该 rank 上至少被一个组持有的前缀块数（不等于可命中长度）；
- `full_groups` / `window_groups`：从事件里学到的无滑窗组数与滑窗组数（示例数值仅为
  示意）。收到流量后 `window_groups` 应大于 0；若为 0，说明事件没带
  `kv_cache_spec_sliding_window`，router 会要求所有组都持有完整前缀，从而明显低估
  命中长度，此时应回滚路由文件；
- `inflight_tokens`：正在该 rank 上的请求的 prompt token 之和（KV 占用的近似）；
- `pending_prefill`：已派发但尚未返回有效生成内容的未命中 prompt token（prefill 排队量）；
- `kv_usage` / `waiting` / `kv_cache_size_tokens`：最近一次抓到的占用率、等待请求数和
  KV token 容量（`null` 表示尚未收到该值）；
- `affinity_hits`：选中了命中最长的 rank 的请求数；
- `spills`：有命中、但因负载打分选了别的 rank 的请求数；
- `sat_avoid`：因饱和罚分或高水位避让而改变了选择的请求数；
- `fallback`：未观察到可用本地命中或无法估算的选择次数（legacy 下还包括 skew 切换）；
- `digest_evicted` / `digest_resets`：digest 表被安全上限淘汰的条数 / vLLM 清空前缀缓存的次数；
- `events`：消费的 KV 事件条数。

每个 rank 的 `routes` 按派发尝试计数。`bypass`、`invalid`、`tokenize_error`、`short` 分别表示隔离或不可估算、非法 JSON、分词失败、短于一个块。其余按估算未命中 token 量分为 `lt4k`、`4k_to_50k`、`ge50k`，边界为 4096 和 50000。另有 `running`、`load_fresh`、被避让次数 `sat_avoid`、事件重置 `resets`。读取 `prompt_tokens_by_source` 时只比较新鲜、未重置的同一进程计数差值，区分 `local_compute`、`local_cache_hit`、`external_kv_transfer`。缺少序列表示未知。

`GET /metrics` 合并各 rank 的 Prometheus 文本并去重 HELP/TYPE。已有 `engine`
标签的样本保持原样。HTTP、进程、Python 和 tool parser 等无 `engine` 标签的样本
带来源标签 `dsv41_rank="0"` 至 `dsv41_rank="3"`。查询时按 `dsv41_rank` 区分来源，
跨 rank 汇总时按指标语义聚合，例如先对计数器求速率再求和。部分抓取失败时仍返回
成功的 rank，全部失败时返回 503。也可直接抓取各 rank 的 `/metrics`。

发布路由代码前先摘流并排空请求，然后运行 `make router-restart`。回滚时恢复上一版
路由文件并通过同一入口重启。路由重启后由新 KV 事件重新建立本地亲和索引。

## 5. 故障与回滚

| 症状 | 原因 | 处理 |
|---|---|---|
| `/health` 503，但所有 rank `/health` 200 | 排空、池代际变化或健康轮询尚未完成 | 检查 `/router/stats`、`container.sh pool-health` 与 `logs/router.log` |
| `/health` 503，某个 rank 不健康 | 子 rank 启动失败 / 崩溃 | 看 `logs/serve_*.log`；watchdog 会整栈重启 |
| `/router/stats` 401 | 已启用 stats token | 带 `Authorization: Bearer $DSV41_API_KEY` |
| 路由全部 fallback、`cached_prefix_digests=0` | 没有 KV 事件 / prompt < 128 token / router 刚重启 | 发一个 >128 token 的请求；检查 5557–5560 |
| 端口 5557–5560 看不到 | 本机 `ss` 在某些 netns 下漏报 ZMQ | `grep -E ':15B[5-8]' /proc/net/tcp`（5557–5560 十六进制） |
| 一个 rank KV 长期 >90% 且有排队，另一个很空 | 请求数均衡看不到 token / KV 负载 | 用 `cost`（默认）；看 `/router/stats` 的 `kv_usage` / `waiting` / `spills` / `sat_avoid`；调 `DSV41_ROUTER_SAT_PENALTY`、`DSV41_ROUTER_KV_HIGH` |
| `kv_usage` / `waiting` 一直是 `null` | `/metrics` 没抓到或指标名不符 | `curl :8022/metrics` 看是否含 `vllm:kv_cache_usage_perc` 与 `vllm:num_requests_waiting`；`router.log` 有 warning |
| `router.log` 出现 `stale connection ... retrying same rank` | 复用了被 uvicorn（5 s）关掉的 keep-alive 连接 | 已用 4 s keep-alive + 同 rank 重试，偶发无需处理 |
| 新策略表现不如预期 | 打分参数不适合当前负载 | `DSV41_ROUTER_POLICY=legacy ROUTER_RESTART=1 bash scripts/serve.sh`（只重启 router，约 1 s） |
| 想完全回退到 vLLM 内置 DP 均衡 | 不需要前缀亲和 | 按[运维流程](offline-deployment.md#更新服务参数)排空后再切换 `internal`，Docker 须确认降级 |

router 只做转发，不修改返回体；上游 401/404/429 等状态码和 SSE 流会原样透传。
API key 仍由各 rank 的 `VLLM_API_KEY` 校验，router 会把客户端的 `Authorization`
头转发给 `/tokenize` 与推理接口。

## 6. 安全说明

- `/router/stats` 默认要求 `DSV41_API_KEY`（也可用 `DSV41_ROUTER_STATS_TOKEN`
  单独指定）；未设置 key 时才匿名开放。
- `/metrics` 与传统 vLLM 一样默认无鉴权；如需限制，请在本地网络层控制
  `/metrics`、`/router/stats` 的访问。
- router 进程命令行**不再包含 API key**；key 通过环境变量继承。
