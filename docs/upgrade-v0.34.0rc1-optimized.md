# A3 升级方案(优化版)· vLLM Ascend v0.34.0rc1

2026-12-05(同日更新:决定已定,§4 已实现,部署改为原地替换)。目标:生产单机 16 die、W4A8,一个维护窗口内完成切换;窗口内只允许用"改配置 + 重启"做回退,不临场改代码。

## 1. 结论

- 用 `quay.io/ascend/vllm-ascend:v0.34.0rc1-a3`:旧项目目录改名保留,新代码放回原路径 `/opt/vllm-ascend-deepseek-v41-a3`,以原容器名 `dsv41` 重建容器。
- 补丁从 8 个收敛为 4 个:AscendStore 查询异常处理、DeepSeek V4.1 prompt 编码安全(必需),查询指标、`reasoning_effort` 数值(可单独去掉)。
- 本轮只改升级必需项。W8A8 验收、官方性能组合、文档重组、无关代码清理全部移出。
- 最大的不可离线验证风险:上游验证栈是 Ascend HDK 26.2.RC1,生产驱动是 25.5.1,未找到 CANN 9.3.0 支持 25.5.1 的公开说明。只能在窗口内用 Gate B/C 判定,失败即回退,不在同一窗口升级驱动。

### 已定事项

| 事项 | 决定 | 未选项及代价 |
|---|---|---|
| 滑窗检查点保留间隔 | `4096` | `None`(=现网行为):一个 82K 会话在本机 HBM 中只能扛住约 6 个同量级请求(§3) |
| `reasoning_effort` 数值 | 切换时沿用现网值(low=25、high=50) | rc1/模型厂商参考值(low=50、high=75):不带该参数的请求思考预算从 50 变 75,输出变长,幅度未测 |
| 驱动风险 | 接受"窗口内试启动,失败回退" | 先单独安排驱动/固件升级窗口 |
| 部署方式 | 原地替换目录、重建容器 | 新目录 + 新容器并存:可在窗口前预建容器,但两套目录实例号和端口相同,误操作会打到现网 |

## 2. 对原方案的评审

### 已复核成立

在本机以 QEMU 运行 arm64 镜像、读两棵源码树核对:

- 提交 `f76408ca5`(Ascend)、`62d4bc3`(vLLM);Python 3.12.13;CANN 实体目录 `cann-9.3.0.P257`;Memcache/MemFabric 1.3.1。
- 8 个旧补丁中仅 0005 可正向应用、仅 0102 可反向应用,其余 6 个两向都失败。
- 省略参数时 rc1 实际为 `swa_bounded_replay=True`、`retention=0`,两项都与现网不同。
- tokenizer 三个问题在 rc1 上复现:只带 tools 的 developer 消息触发 `AssertionError`;编码会改写调用方的 context;正文、工具结果、工具参数里的控制标记原样进入 prompt。
- 0101、0102 上游已覆盖。0001/0002/0004/0005 移出首版。

### 需要修正或补充

| # | 问题 | 处理 |
|---|---|---|
| 1 | `reasoning_effort` 映射变了(原方案未提)。现网编码 low/high/xhigh/max = 25/50/75/100,rc1 = 50/75/75/100,默认都是 `high`。rc1 与厂商参考一致([vLLM #58316](https://github.com/vllm-project/vllm/commit/ddd6fbca148a867aad1fcab7ec72f582b9977db4)、[厂商编码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main/encoding))。把映射对齐后,抽样 70 组渲染与现网逐字节一致。 | 沿用现网值,单独成补丁;从 `series.conf` 删掉该行即切到厂商值。 |
| 2 | 原方案传 `--prefix-cache-retention-interval None`。现网 rc2 的 Ascend 协调器和 AscendStore 读的是现版 vLLM 并未定义的环境变量 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL`,所以一直是稠密保留;rc1 改为读该启动参数。照搬 `None` 等于放弃本次升级能解决的长 prompt 缓存失效。 | 改为 `4096`,可用配置切回 `None`(§3)。 |
| 3 | 查询异常不只是"可靠性缺口"。rc1 服务端处理异常时回 `RESP_ERR`,客户端按成功元组解码,实测抛 `msgspec.ValidationError`;调度器调用处没有 `try`,预期一次 Memcache 查询异常即可打掉引擎(现网冷启动约 6 分钟)。超时和无对端两种情况实测约 1 秒后按零命中恢复。 | 补丁必须让客户端把 `RESP_ERR`/解码失败按零命中处理。查询指标单独成补丁,可丢。 |
| 4 | rc1 镜像没有系统 jemalloc,`serve.sh` 的预加载会静默失效。上游是有意删除:有长压测报告称预加载后 CANN `libnnopbase.so` 内存被破坏而崩溃([#18377](https://github.com/vllm-project/vllm-ascend/issues/18377)、[#18392](https://github.com/vllm-project/vllm-ascend/pull/18392))。 | 删掉预加载代码,不要从旧镜像拷库。项目性能文档记它值每步 3.2%–5.1%,性能放行时计入。 |
| 5 | 本仓库 HEAD 的 router 修复(PR #1)截至 12-04 尚未部署现网,会随本次一起上线(原方案未提)。 | 用 rc1 缓存管理器产生的真实事件喂给它,各取值下预测与实际命中一致(个别原样重发多报 1 块)。窗口内看 `/router/stats` 的 `window_groups > 0`。 |
| 6 | "A3 功能"阶段要求复跑 W8A8,"影子验证需另一台 A3";"精简文档和代码"一步范围很大。 | 生产只跑 W4A8,只验 W4A8;没有第二台机器,直接按维护窗口设计;文档重组和 `patch_utils.py` 清理另开 PR。 |
| 7 | 缺少离线机的镜像搬运、上线前预置和不破坏旧环境的回退路径。 | 见 §5–§7。 |

## 3. 滑窗保留间隔的依据

用 rc1 的 Ascend 混合缓存协调器在 CPU 上模拟:块长 128、1 个全量组 + 11 个窗口 128 的滑窗组、每 rank 51,977 块(现网启动日志值)。

| 取值 | 每 128 token 占块 | 每 rank 约可保留的 82K 会话 | 改写末尾 3,000(原长 61,440) | 在 40,000 处分叉 | 首个共享前 20,000 的分支 |
|---|---:|---:|---:|---:|---:|
| `None` | 12.00 | 6(实测) | 命中 58,368 | 39,936 | 19,968 |
| **`4096`** | 1.36 | 约 59 | 57,344 | 36,864 | 16,384 |
| `8192` | 1.18 | 约 68 | 57,344 | 32,768 | 16,384 |
| `32768` | 1.05 | 约 76 | 32,768 | 32,768 | 0 |
| `0`(rc1 默认) | 1.02 | 约 79 | **0** | **0** | **0** |

会话数一列除 `None` 外按占块推算。`4096` 的代价:分叉处最多多算 4,096 token(约一个 prefill 分块);下一轮对话大约续到上一轮 prompt 末尾,上一轮回复多半需重算;短于间隔的公共头部(如 1,408)第一次不命中,第二次起命中。`0` 不适合本业务:历史一旦在中途变化,首次整条重算。

AscendStore 使用同一参数。池侧行为和 NPU 上的输出正确性未验证,稀疏保留对本部署是新路径,因此 Gate E 做冷热结果对比,不过就改回 `None`。

## 4. 代码改动(分支 `upgrade/vllm-ascend-v0.34.0rc1`,已实现)

| 位置 | 改动 |
|---|---|
| `scripts/patches/vllm-ascend-v0.34.0rc1/` | `0001-kvpool-lookup-error.patch`:查询客户端对 `RESP_ERR` 和解码异常返回零命中,补发送超时,服务端关闭时 `join` 限 5 秒。`0002-kvpool-lookup-metrics.patch`:保留 `vllm:ascend_store_lookup_{count,seconds}_total` |
| `scripts/patches/vllm-62d4bc3/` | `0001`:控制标记转义、developer 无正文可渲染 tools、context 深拷贝。`0002`:`reasoning_effort` low=25、high=50 |
| `patch_install.py` | 指向新目录,删除 gate 固化逻辑;保留幂等、预检、漂移检测 |
| `serve.sh` | 删 6 个 gate、jemalloc、`VLLM_USE_V2_MODEL_RUNNER`(`DSV41_USE_V2=0` 报错);加 `--no-swa-bounded-replay` 与 `--prefix-cache-retention-interval`(默认 4096);启用 KV offload 时启动前执行 `apply_patches.sh verify` |
| `container.sh`、`common.sh`、env 模板、`setup_rootfs.sh`、`oci_extract.py` | 提交与镜像版本改为 rc1;native 路径标注本轮未验收 |
| `doctor.sh` | 按权重索引引用的分片检查(W4A8 为 85) |
| 测试与文档 | 更新安装器、KV 启动与镜像内验收用例;改 CHANGELOG、README、`patches.md`、部署文档 |

保持不变:W4A8、`--quantization ascend`、DP4×TP4+EP、DSpark K=5、`FULL_DECODE_ONLY` 与现图桶参数、360448/4096/32/0.92/128、现有 `additional-config`、Engram CPU offload + DP 共享、Memcache `host_shm` 16 GiB/worker、`kv_load_failure_policy=fail`、cost 路由参数。官方 A3 示例(150000/8192/0.90、NPUGraph Ex、fused MC2、shared expert DP、关 FlashComm1)留待稳定后单项对照。

图桶:现有 37 个值在 rc1 上仍被接受(字段已标记弃用),但会解析成 51 个 token 尺寸,图捕获的显存和耗时可能高于现网的 0.68 GiB / 73 s。本轮不迁移到新字段。

## 5. 窗口前准备(不停服务)

1. **打包**(开发机,在升级分支上):`git archive --format=tar.gz -o dsv41-rc1.tar.gz HEAD`。不含 `tmp/` 和任何本地配置。
2. **镜像搬运**:`docker save` → 拷贝 → `docker load`。生产上 `docker image inspect -f '{{.Id}}' quay.io/ascend/vllm-ascend:v0.34.0rc1-a3` 必须等于 `sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30`。镜像约 23 GB,先确认 Docker 根分区余量。**旧镜像保留,窗口前后都不要 `docker rmi` 或 `docker system prune`。**
3. **宿主记录**:`/usr/local/Ascend/driver/version.info`(历史日志中 Innerversion 为 `V100R001C23SPC006B220`)、`npu-smi` 固件版本、`df`、`free -h`、`ls -lh /dev/shm`。向华为支持或 CANN 9.3.0 版本配套表确认 25.5.1 是否支持;若明确不支持,取消窗口,先做驱动升级。
4. **查现网目录和容器里的手工改动**:
   - `docker diff dsv41 | grep -v __pycache__ | grep -E ' /(vllm-workspace|usr/local)'`:补丁目标之外的改动(手工装包、热修)会随旧容器删除而丢失,先记下来。
   - 现网目录里除 `config/*.env` 外是否有本地改过的脚本。
   - `grep -nE 'DSV41_(IMAGE|STATE_DIR|CONTAINER|PREFIX)' /etc/dsv41.env`:systemd 环境文件会覆盖 `config/` 里的值。
5. **备好新目录**(暂放别处,不执行其中任何脚本):

   ```bash
   mkdir -p /opt/dsv41-rc1-staging
   tar -xzf dsv41-rc1.tar.gz -C /opt/dsv41-rc1-staging
   cp -p /opt/vllm-ascend-deepseek-v41-a3/config/*.env /opt/dsv41-rc1-staging/config/
   ```

   在 `/opt/dsv41-rc1-staging/config/dsv41.local.env` 里改三处,其余(含密钥)不动:

   ```bash
   DSV41_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
   DSV41_STATE_DIR=/data/dsv41-rc1        # 新版编译缓存单独存放,旧缓存留给回退;日志目录不变
   DSV41_PREFIX_CACHE_RETENTION_INTERVAL=4096
   ```

6. **留基线**(现网 rc2):四个 rank 的 `/metrics`;`analyze_serve_log.py` 跑最近几天日志;低峰期 `bench_8k.py` 固定参数;约 20 条 temperature=0 的固定请求及输出(含工具调用、中文长文、近 340K 长 prompt),**全部显式传整数 `reasoning_effort`**,保证新旧版本 prompt 相同。

## 6. 维护窗口(按 90 分钟预留)

| Gate | 操作 | 放行条件 | 不通过 |
|---|---|---|---|
| 排流 | 上游停用渠道,等 running=0 | — | — |
| 停旧 | 停 watchdog(用 systemd 则 `systemctl stop dsv41-watchdog dsv41-container`,以实际启用的单元为准)→ `STOP=1 bash scripts/serve.sh` → `bash scripts/container.sh down` | 无残留 VLLM 进程;8020–8025、5100/6100/8100 空闲;检查 `/dev/shm` 残留段,仅清理确认属于旧实例的 | — |
| 主机内存 | 按[上游 FAQ 26](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/docs/source/faqs.md) 看 2 MB 空闲页;偏低时由 root 做 drop_caches 和 compact_memory | 页数回到正常量级 | 排查主机内存占用 |
| 换目录 | `cd /opt && mv vllm-ascend-deepseek-v41-a3 vllm-ascend-deepseek-v41-a3.rc2 && mv dsv41-rc1-staging vllm-ascend-deepseek-v41-a3`,再 `cd /opt/vllm-ascend-deepseek-v41-a3` | 新目录在原路径;`.rc2` 备份完整 | — |
| A | `bash scripts/container.sh recreate`(**不要用 `up`**:它会启动旧容器,然后因镜像不一致失败)→ `bash scripts/apply_patches.sh verify` → `bash scripts/doctor.sh` | 提交 `f76408ca5` 一致,补丁 verify 通过,MetaService 就绪,doctor 无 ❌ | 回退 |
| B | `DSV41_PROBE=1 bash scripts/serve.sh`;容器内对 16 个 die 各做一次小矩阵乘 | `npu_count 16`,16 个结果正确,无驱动/版本报错 | 回退(驱动问题) |
| C | `bash scripts/serve.sh`(先不开 watchdog) | `Driver version V4 found`;16 worker 加载完成;`Available KV cache memory` ≥ 24 GiB(建议阈值);图捕获完成;8020、8021 `/health` 200。现网参照:权重 25.01 GiB/die、KV 26.19 GiB、图捕获 73 s、就绪 375 s。新编译缓存首启更慢,30 分钟无进展视为失败 | 回退 |
| D 功能 | `make smoke`;固定请求集对照;工具调用、流式、思考开关;一条近上限长 prompt;`/tokenize` 与 chat 的 prompt token 数一致;DSpark 接受率对照基线;`/router/stats` 中 `window_groups > 0` | 无引擎错误,答案质量无异常 | 回退 |
| E 缓存 | 直连单 rank:先发会话,再发"下一轮 / 改写末尾 / 中途分叉"三类请求,另用随机 `cache_salt` 发同样请求作冷对照(temperature=0,先用两次冷请求量出噪声);换 rank 再发一次验证池命中(`external_prefix_cache_hits_total` 增长) | 热请求有命中,输出与冷对照的差异不超过冷-冷噪声 | 改 `…RETENTION_INTERVAL=None` 重启重测;仍不过则回退 |
| F 负载 | 并发 8/16/32 混合长短请求 15–30 分钟,含驱逐 | 无 EngineCore 退出、无 NPU 错误;主机内存平稳;同并发下每步时延较基线劣化 ≤ 15%(建议阈值) | 判断是否可接受,否则回退 |
| 放流 | 恢复渠道;开 watchdog(用 systemd 则启动原单元,路径未变) | 首小时看错误率、TTFT、命中率 | 回退 |

Gate B 的矩阵乘:

```bash
DSV41_CONTAINER_SOURCE_ENV=1 bash scripts/container.sh exec -- python3 -c '
import torch, torch_npu
count = torch.npu.device_count()
assert count == 16, count
for i in range(count):
    torch.npu.set_device(i)
    a = torch.ones(64, 64, device="npu:%d" % i)
    assert (a @ a == 64).all().item(), i
    print("die", i, "ok")
'
```

性能判读:本版去掉了 0002/0004/0005 和 jemalloc,又带入上游 A3 优化,净结果事先不可知,以 Gate F 实测为准。0004 去掉后 Engram WKV 不再分片,每 die 约少 0.55 GiB 可用于 KV。

## 7. 回退与应急开关

**回退**(约一次冷启动):

```bash
cd /opt/vllm-ascend-deepseek-v41-a3
bash scripts/watchdog.sh stop            # 用 systemd 则 systemctl stop
STOP=1 bash scripts/serve.sh
bash scripts/container.sh down
cd /opt
mv vllm-ascend-deepseek-v41-a3 vllm-ascend-deepseek-v41-a3.rc1-failed
mv vllm-ascend-deepseek-v41-a3.rc2 vllm-ascend-deepseek-v41-a3
cd vllm-ascend-deepseek-v41-a3
bash scripts/container.sh recreate       # 旧镜像 + 旧配置,重新打旧补丁
bash scripts/watchdog.sh start
```

之后核对四个 rank 和一次真实请求。DRAM 池两个方向都从空开始。`.rc2` 目录、旧镜像和 `/data/dsv41/cache` 至少保留一周。

**应急开关**(写入 `config/dsv41.local.env` 后重启):

| 现象 | 开关 |
|---|---|
| Gate E 冷热结果不一致、检查点相关报错 | `DSV41_PREFIX_CACHE_RETENTION_INTERVAL=None` |
| Memcache/AscendStore 初始化或传输失败 | `DSV41_KV_OFFLOAD=0`(无 DRAM 池降级运行) |
| MoE 相关算子错误 | `VLLM_MOE_SKIP_PADDING=0`(rc1 新默认开启跳过 padding;未实测该开关能否解决具体错误) |

## 8. 核验边界

在本机以模拟方式运行 arm64 镜像(无 NPU、无网络):

| 已验证 | 结果 |
|---|---|
| 两套补丁在镜像源码树上 check、apply 两次、verify、漂移拒绝、revert 后重装 | 通过 |
| 新 `serve.sh` 预检(含真实补丁校验与 Memcache 导入;启动进程用桩记录参数) | 通过;无残留 gate、jemalloc、V2 变量 |
| 查询异常/解码失败/无服务端、指标合并与导出、编码器与 `reasoning_effort` 数值 | 镜像内用例通过 |
| 打补丁后的编码器与现网编码器(`ced6857af` + 旧补丁)对比 | 抽样 126 组渲染逐字节一致 |
| 仓库单测在镜像内(含仅 Linux 的进程清理与 router 用例) | 106 项通过 105;1 项 MetaService 超时用例因模拟过慢超出 60 秒,同一用例在开发机通过 |
| MetaService 1.3.1 + 现有 `mmc-*.conf`;memfabric 驱动版本预检(伪造现网 Innerversion);`Ascend910_9391` 测试 Triton kernel 编译(SoC 查询打桩) | 通过 |
| 滑窗保留、router 事件 | 见 §2、§3(CPU 模拟) |
| 新 `serve.sh` 的最终参数经 rc1 CLI 解析并构建引擎配置(真实 W4A8 `config.json`,SoC 查询打桩;`4096` 与 `None`) | 均成功;图桶解析为 51 个尺寸;未加载权重 |

**未验证,只能在 A3 上确认:** CANN 9.3.0 与驱动 25.5.1、算子执行、HBM 余量、图捕获、长文与缓存恢复的输出正确性、性能。上游另有未关闭的 A3 Engram 主机内存注册失败报告([#24303](https://github.com/vllm-project/vllm-ascend/issues/24303),0.32.0rc1、驱动 25.5.3、DP16/TP1);本部署 TP4 单 rank 注册量更小是推断,Gate C 覆盖。

## 9. 本轮不做

W8A8;官方性能组合与 MegaMoE;SWA bounded replay;跨实例 shared Engram;adaptive DSpark;layerwise offload;文档重组与无关代码清理;驱动升级;native rootfs 验收。
