# A3 静态算子快照升级与回滚

适用于单机 A3、16 个逻辑设备、Docker、外部路由 DP4 × TP4、DeepSeek V4.1 Flash 1214 W4A8 和 DSpark。旧版按本分支 `0f91362` 的启动方式准备。新版基于 vLLM `62d4bc3` 和 vllm-ascend `f76408ca5`，默认安装 3 个 vLLM 补丁和 10 个 Ascend 补丁。

首次维护安排两次启动。第一轮验证安装快照能生成，第二轮验证同一配置下能加载并正常推理。首次启动已经可以推理，日常重启一次即可。两次启动都要加载权重、探测 KV 容量、预热及捕获图。没有 A3 实测前不承诺提速幅度。

## 停服前准备

1. 在 Linux 宿主机用可管理 Docker、读取目标进程 `/proc/*/environ` 的账号操作，使用 Python 3.7 或更新版本。保留旧容器、镜像、原路径代码、配置、补丁记录、缓存和日志。**不要在旧目录切换分支或运行 recreate。** 在另一个独立目录放置新版本。确认目录和缓存仅受可信账号控制，快照包含可执行算子。
2. 核实旧服务实际启动方式、镜像 ID、模型版本、挂载、端口、磁盘和内存。两套目录都须有 `config/dsv41.local.env`。部署入口会清除调用环境里的 `DSV41_*`、`VLLM_*`、`HCCL_*` 覆盖，分别加载各目录的配置。把原托管环境（含 systemd 的 EnvironmentFile）与文件逐项对照，无法复现原环境时先停止升级。不要把密钥、请求或原始配置放入工单。
3. 新版沿用原模型绝对路径、镜像、对外端口、DP 端口、服务名和鉴权。保持最大序列数 32、DSpark K=5、默认图尺寸、前缀缓存及 prompt token 明细。不要同时用额外参数覆盖图配置或固定块数。独立设置容器名、实例标识和所有可写目录，检查自定义 PID、路由日志及额外挂载没有指向旧版。以下是新版配置的差异示例，完整配置见 [Docker 模板](../config/dsv41.docker.env.example)。

```bash
DSV41_CONTAINER=dsv41-v2
DSV41_INSTANCE_ID=dsv41-v2-8021
DSV41_STATE_DIR=/data/dsv41-v2
DSV41_RESULTS=/data/dsv41-v2/logs
DSV41_LOG_DIR=/data/dsv41-v2/logs
DSV41_PID_DIR=/run/dsv41-v2
DSV41_PERF_PROFILE=optimized
DSV41_STATIC_KERNEL=1
DSV41_STATIC_KERNEL_FAST_RELOAD=1
DSV41_KV_BLOCK_ALIGNMENT=64
DSV41_DECODE_BUCKETS=32
```

4. 暂停自动重试，保留旧引擎和路由运行。例如由脚本后台托管时，在旧目录执行 `bash scripts/watchdog.sh stop`。检查其他 supervisor、systemd 单元和定时任务。自动流程需要由 `serve.sh` 后台启动的旧实例及其 PID 文件。若由前台服务单元直接托管或无法单独暂停重启，先安排受控交接，避免同时运行两套控制器。
5. 在新版目录预检。它会准备一个仅运行空闲进程的新容器、安装校验补丁、探测设备和私有接口。此步不会启动新 MetaService 或新模型，会对旧服务发送真实的合成验收请求，需预留负载。两个版本共享端口，不能并行启动模型。核对磁盘余量能容纳新旧缓存和临时副本，检查旧版基线与[性能测试方法](performance-1214.md)。

```bash
cd /opt/dsv41-v2
OLD=/opt/dsv41-v1
umask 077
set -o pipefail
python3 scripts/deploy_startup.py preflight --previous "$OLD"
```

预检失败时旧服务继续运行。核对容器与代码路径、挂载和 PID 的归属，修正后可重复预检。当前 rc1 的原生静态图捕获也要求隔离安装接口，缺失时会在停旧前中止。若仅缺少快照元数据或安装证据，运行时保留原生预热。

## 维护窗口

先从上游摘除节点并等待存量请求结束。确认托管已暂停后执行。参数 `--drained` 表示操作者已完成这两步，脚本不会修改负载均衡器或 systemd。

```bash
python3 -u scripts/deploy_startup.py deploy --previous "$OLD" --drained 2>&1 \
  | tee "upgrade-$(date +%Y%m%d-%H%M%S).log"
```

- 部署会重复预检，停旧引擎、路由和旧容器，移除归属匹配的旧 MetaService。旧推理容器及其可写层保留。内存中的前缀缓存会丢失。新容器启动自己的 MetaService 后启动模型。
- 每轮输出日志路径、`ready_s`、首个完整响应耗时、路由首个正文耗时、前缀命中 token 数和启动报告。检查覆盖四个 DP 端点和路由健康、四路真实正文、流式正文和结束标记、指定工具及参数、长上下文检索和同一 DP 上的重复前缀。脚本不执行工具。第一轮通过后停引擎和路由，确认实例进程退出，在相同容器内再次启动。
- 总窗口不设硬截止。每轮就绪上限取 `DSV41_STARTUP_TIMEOUT` 和 `DSV41_STATIC_STARTUP_TIMEOUT` 较大值，后者默认 7200 秒。健康探测超时 5 秒，验收请求读超时 600 秒，快照同步屏障超时 180 秒。用单独终端查看本轮日志、进程、显存、磁盘和图捕获进度，勿并发再启服务。一次共享内存等待提示不足以判断卡死。

## 结果判读和恢复

| 输出或现场状态 | 处置 |
|---|---|
| `KEEP … acceleration=verified` | 第二轮 16 个 rank 命中同一快照，主模型和 DSpark 各覆盖 32 桶，每个 rank 编译调用均为零，无新包，有图回放记录。保存两轮报告，对照性能后放流。 |
| `KEEP … acceleration=unverified` | 业务检查通过，保留新版。记录缺失证据或未命中原因，不为快照再次重启。 |
| `reload-failed` | 第二轮明确加载失败时退出整组，写入持久禁用标记，仅再尝试一次原生启动。进程崩溃且无明确证据时按未知故障处理。 |
| `ROLLBACK` 后出现 `RESTORED` | 新版出现启动、推理或未知故障，已恢复旧版并通过业务检查。部署命令仍返回非零。按旧版路径恢复托管。 |
| 无结束标记、回滚失败或发生断电 | 保持摘流并告警。用两套目录的 `STATUS=1 bash scripts/serve.sh`、`bash scripts/container.sh status`、Docker 和 NPU 状态确认实际运行版本。先排除残留实例和端口冲突，禁止盲目重跑 deploy。 |

在新版目录可单独复验当前端口的业务，或在新版仍运行、旧容器已停止的情况下显式回滚。回滚前再次确认摘流、暂停托管。若两套容器都已停止，确认没有残留 worker、MetaService 或端口冲突后，在旧目录运行 `bash scripts/container.sh up` 和 `bash scripts/serve.sh`，等待就绪，再从新版目录执行 check。

```bash
python3 scripts/deploy_startup.py check --previous "$OLD"
# 仅在决定回滚时执行
python3 scripts/deploy_startup.py rollback --previous "$OLD" --drained
```

**恢复流量前**，用相同负载比较错误率、TTFT、每输出 token 耗时、吞吐、DSpark 接受率、显存峰值和 KV 容量。脚本的固定请求不能代替性能回归和业务样例。出现异常时保持摘流并恢复旧版。将托管路径、环境和 PID 指向实际通过验收的版本，确认没有重复启动后逐步恢复流量。保留升级记录、两轮服务日志、版本、镜像 ID、有效开关和性能结果。

## 诊断和缓存维护

```bash
bash scripts/doctor.sh --probe
python3 scripts/analyze_serve_log.py --startup /path/to/cold.log /path/to/restart.log
```

- 原生产日志中主模型和 DSpark 各编译 32 次，共生成 64 个包，两轮捕获合计 2054 秒。每个 rank 的调用、实际编译任务、原生包复用和快照命中分别计数。冷启动看 `saved`，热启动看 `hit_ranks`、`compiler_calls_by_rank` 和 `snapshot_verified`。缺少证据时不会报告加速通过。
- 默认沿用本项目 token 桶配置，K=5 时对应请求数 1 至 32。可选 `DSV41_DECODE_BUCKETS=15` 使用稀疏请求桶，要求最大序列数 32 和默认 token 配置，分析时加 `--buckets 15`。它会切换缓存目录并可能增加填充，首次发布保持 32。
- 每次动态探测容量，按 TP 组最小值向下对齐到 64 的倍数。保留空块及最长上下文检查，容量不足时沿用原值。用 `[v41-kv]` 对照实际块数。设 `DSV41_KV_BLOCK_ALIGNMENT=0` 可恢复原规划。快照键使用按全局 rank 排列的 16 个最终块数，跨对齐边界仍会未命中。
- `$DSV41_STATE_DIR/static-kernel/<配置摘要>/` 下分别持久化 `static_kernel_compile_outputs`、`static_kernel_install_cache`、`triton` 和 `numba`。安装目录由唯一所有者原子发布。任一 rank 在加载前校验失败，全组走原生路径。驱动、软件、模型、图配置和布局变化均可能导致重新生成。权重按文件名、大小和修改时间识别，若原位替换且保留这些属性，应换新状态目录。
- `DSV41_STATIC_KERNEL_FAST_RELOAD=0` 仅禁用快照。自动恢复会创建 `$DSV41_STATE_DIR/static-kernel/disable-fast-reload`，优先于开关。残留的 `.loading` 标记隔离对应快照，`.bad-*` 保存被替换的损坏目录。停机并查明故障后再将问题快照及标记移至隔离目录，移走禁用文件后重新验收。不要在运行中修改快照。

参考 [A2 快照补丁](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2/commit/8f4e1acffb5cde16b9a6447b0cc40e95f074536e)。本项目额外校验全组布局、加载一致性和安装证据。离线测试使用模拟通信和模拟 NPU 接口，实际私有接口、数值和启动收益须在 A3 验收。
