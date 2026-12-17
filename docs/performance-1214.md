# 1214 W4A8 性能优化、部署与验收

1214 W4A8 已在单机 8×910C 上运行。本次优化沿用 v0.34.0rc1-a3、DP4×TP4、EP、DSpark K=5、FULL_DECODE_ONLY、原图桶、路由和 KV 策略。保留 1017 W8A8、原鉴权、提示编码及查询容错。新增路径的性能和数值正确性尚待 A3 验收。[1017 DP2/TP8 历史数据](performance.md)不能用于计算本次加速比。

## 一次升级

**生产环境请优先采用[静态算子快照升级与回滚流程](startup-a3.md)**，保留旧容器和原路径。下方原地重建命令适用于可以丢弃容器可写层的环境。

保留 `config/dsv41.local.env`，尤其是 `DSV41_MODEL`、端口和密钥。未配置 `DSV41_PERF_PROFILE` 的旧部署也会启用 `optimized`。只有没有配置模型路径时才自动选择项目 `models/` 内的 1214，若仅有旧的 1017 W8A8 目录则沿用。1214 的完整下载、校验和 Engram 重组见 [README](../README.md#准备权重)。

先在维护窗口停止接入流量。以下命令适用于手工管理的 Docker 部署。若由 systemd 托管，先停止相应单元，验收结束后再交回托管。**`recreate` 会删除原推理容器的可写层并重建本部署的 MetaService。** 先核对容器名、镜像、磁盘及挂载，备份容器内自行安装的内容。权重、配置、日志和需要持久化的缓存应在宿主目录。

```bash
bash scripts/container.sh status
bash scripts/container.sh print-cmd
bash scripts/watchdog.sh stop
STOP=1 bash scripts/serve.sh
bash scripts/container.sh recreate
bash scripts/apply_patches.sh --deployment verify
bash scripts/doctor.sh --probe
```

默认应有 10 个 Ascend 补丁和 3 个 vLLM 补丁，16 个逻辑设备。检查模型、镜像 ID、静态缓存路径、索引和 Engram 文件。自检失败先查看原因。新建容器使用 `up` 即可。旧容器的 `up` 无法替换挂载或旧安装记录。原生部署请使用[干净的 rc1 rootfs](deployment.md) 并执行 `apply`、`verify`，本版本的原生路径尚未实机验收。

```bash
bash scripts/serve.sh
STATUS=1 bash scripts/serve.sh
# 等待 /health 返回 200，检查各 rank 就绪
bash scripts/doctor.sh
```

首次静态编译可能较慢。watchdog 取 `DSV41_STARTUP_TIMEOUT` 与 `DSV41_STATIC_STARTUP_TIMEOUT`（默认 7200 秒）较大值，仅在静态编译开启时生效。进程消失时仍会快速报错。记录从启动到就绪的时间、每个设备的 HBM、各 rank 可用 KV tokens、图捕获与编译日志。原配置不变重启一次，记录缓存复用和热启动时间。

## 配置和实际运行

`DSV41_PERF_PROFILE=optimized` 是所有部署的默认值。下表配置可独立覆盖，布尔值仅接受 0、1。`baseline` 强制关闭性能开关、快照和 KV 对齐，并恢复每个 API 进程 1 个 renderer 线程。两种配置都显式关闭 SuperKernel、NPUGraph Ex。请移除 `DSV41_EXTRA_SERVE_ARGS` 中重复的 renderer、additional-config 或 compilation-config 参数。

| 变量 | 默认值 | 覆盖范围与限制 |
|---|---:|---|
| `DSV41_STATIC_KERNEL` | 1 | 静态算子编译，首次生成缓存需要额外时间和磁盘 |
| `DSV41_STATIC_KERNEL_FAST_RELOAD` | 1 | 兼容的 A3 快照可跳过逐桶静态编译和安装 |
| `DSV41_KV_BLOCK_ALIGNMENT` | 64 | 动态探测后向下对齐，0 保持原规划 |
| `DSV41_DECODE_BUCKETS` | 32 | 保留现有图配置，15 使用稀疏请求桶 |
| `DSV41_RENDERER_NUM_WORKERS` | 4 | 每个 API 进程的渲染线程，设 1 恢复原值，留意 CPU 争用 |
| `DSV41_DSA_METADATA_OPT` | 1 | 按 builder 缓存固定配置和设备常量，动态位置、掩码和长度逐步重算 |
| `DSV41_TRITON_SLOT_MAPPING` | 1 | 合并平面地址和二维坐标生成。缺少 positions、设备或布局不兼容时沿用原路径 |
| `DSV41_SLOT_MAPPING_SCALAR` | 1 | 依赖上一项。仅在槽位范围安全时使用 INT32，二次幂页可用移位和掩码 |
| `DSV41_ROPE_INDEX_SELECT` | 1 | 仅一维缓存查询走 index_select，主模型和各草稿步写入独立缓冲区 |
| `DSV41_QNORM_QUANT_FUSION` | 1 | 要求 A3 算子可用、多流 DSA、二维 BF16 输入及匹配的归一化权重、动态 INT8 投影，无额外通信或已加载的归一化偏置。需浮点 Q 的索引层沿用原路径 |
| `DSV41_ENGRAM_WKV_TP` | 1 | 仅同一 TP 组输入行一致、未启用序列或上下文并行、BF16 权重形状匹配且输出维可整分时分片。每层初始化时在 TP 组内核对，任一 rank 不满足条件则全组回退。投影后 all-gather，实测净显存和通信开销 |

1214 文件中的 `q_norm.weight` 为 FP32，是否融合取决于加载后的权重类型。融合会省略原路径的中间 BF16 舍入，可能影响临界 token 的排序。遇到正文、长文检索或工具调用异常时，用同一输入单独设置 `DSV41_QNORM_QUANT_FUSION=0` 复测。Engram 的两组 BF16 投影形状均为 `[25600, 6144]`，与注意力层的量化 WKV 分开检查。

容器将 `$DSV41_STATE_DIR/static-kernel` 同路径挂载。静态编译进程在其中按实例、镜像、模型路径和配置、两套已校验安装记录、并行度、图桶等计算的子目录运行。原有 `/root/.cache` 挂载保留。部署路径请使用绝对路径。切换路径或图桶可能引起冷编译。保留有用的缓存，确认无进程使用后再清理旧目录。

`doctor.sh` 分开显示本次请求配置和最近一次 `serve_*.log` 的运行证据。查看 `[v41-perf]` 中的 `active`、`enabled` 和 `fallback`。同一模型可在不同层同时出现融合与回退。`requested` 只表示请求值。图捕获、回放、静态缓存命中和更新均以运行日志为准，未出现日志时不能推断命中。若设置了 `VLLM_DISABLE_COMPILE_CACHE=1`，请在验证缓存复用前取消该覆盖。

## 验收与对照

在隔离流量的服务器上，用同一套代码、权重、采样、上下文、前缀策略和测试参数比较两种配置。每次启动后先检查最终正文、推理内容和流式终止，再测试工具选择、参数和工具结果续写。用长文首、中、尾的唯一标记核对检索。跨 128 token 页和 4096 token 检查点复用长前缀，比较冷请求、热请求、HBM 淘汰后外部 KV 恢复的输出与命中，检查 C2 奇偶位置、变长批次及 6N 图桶补齐的输出。保留异常请求样例和日志，勿附密钥。

在装有 aiohttp 的测试环境执行以下命令，推荐 Python 3.10+。若离线宿主缺依赖，可通过 `bash scripts/container.sh exec -- python3 ...` 运行。密钥从环境读取。

```bash
. scripts/common.sh
export DSV41_BASE_URL="http://127.0.0.1:$DSV41_PORT"
python3 tests/smoke_test.py
python3 scripts/bench_performance.py --out logs/optimized --seed pair01
```

切换配置前确保 watchdog 或 systemd 不会自动拉起旧配置。手工对照可在服务停止后给启动命令传入环境变量，长期使用请改本地配置。不要改动原模型路径。

```bash
STOP=1 bash scripts/serve.sh
DSV41_PERF_PROFILE=baseline bash scripts/serve.sh
# 待就绪，在同一测试环境执行
DSV41_PERF_PROFILE=baseline bash scripts/doctor.sh
python3 tests/smoke_test.py
python3 scripts/bench_performance.py --out logs/baseline --seed pair01
```

- 默认 2K、8K、32K、128K 输入，以 `/v1/models` 上限扣除 `--output 256` 和 `--reserve 512` 后裁减并去重。`/tokenize` 校准真实长度。使用流式 `/v1/completions`、temperature 0、ignore_eos。输出刚好达到预算时 `finish_reason=length` 是预期结果。输入或输出长度不符单记为异常，缺少 usage 或结束标记按失败处理。
- 并发 1、4、8、16、32，每组 3 轮。`cold` 每请求首块不同，`hot` 预热一个共享前缀，`four` 并发预热四个独立前缀后轮用，均由原路由决定 rank。核对实际命中及 rank 分布，四个前缀不保证均匀分配。每对测试使用相同的新 seed，重复测试前确保两端均无旧前缀。只想验证链路可加 `--sizes 2048 --concurrency 1 4 --trials 1`。
- 每轮更新同名 JSON 和 Markdown。TTFT 为首个非空输出时间，TPOT 为首末输出间隔除以输出 token 数减一，只有一块输出时记为缺失。两个指标均列中位数及 P95。ITL 用服务端直方图 sum/count 增量，避免把 SSE 块当作单个 token。吞吐为成功输出总 token 数除以整轮墙钟时间。对照同输入、同模式、同并发下的各轮延迟、吞吐均值及标准差。
- DSpark 接受率用接受 token / 草稿 token 的增量，分母为零时留空。分 rank 显示 KV 占用起止值、前缀命中及查询 token 增量。计数器缺失、回退、输出增量不匹配或请求失败需排查并复测，脚本返回非零。检查冷请求 `cached_mean` 是否为零及热请求的实际命中。保留两套日志和报告，勿将历史吞吐作为验收阈值。

## 回退

输出错误、持续设备异常或明显退化时，将 `config/dsv41.local.env` 中的 `DSV41_PERF_PROFILE` 设为 `baseline`，停止并重启服务和托管进程，复验同一输入。单项定位时切回 `optimized`，将对应开关置 0 后重启。

若新增补丁在导入或初始化阶段即失败，在本地配置同时设置 `DSV41_PERF_PROFILE=baseline` 和 `DSV41_ORIGINAL_PATCHES=1`。按上文停服并重建容器，执行 `verify`。此时只安装原来的两个 Ascend 补丁与两个 vLLM 补丁。恢复完整序列时删除 `DSV41_ORIGINAL_PATCHES` 并重新从干净镜像构建。普通性能配置切换无需重建容器。
