# A3 Docker 部署简明手册

适用于已安装固定 `v0.35.0rc1-a3` 镜像和 x0ken0 1214 W4A8 权重的单机 A3（16 个逻辑设备）。使用原服务用户和干净的 shell。以下按手动 watchdog 托管、服务端口 8021 编写。外部网关由运维人员摘流和放流。

| 新版本日常操作 | 在新目录执行 |
|---|---|
| 启动 | `bash scripts/watchdog.sh start` |
| 查看状态 | `bash scripts/watchdog.sh status` |
| 摘流后排空并停整组 | `bash scripts/watchdog.sh stop --all` |
| 仅停止守护进程，保留推理服务 | `bash scripts/watchdog.sh stop` |

## 已部署 b5dad52 且预热报错时

仅适用于手动 watchdog 部署，日志含 `AscendDSAV41MetadataBuilder ... has no attribute '_model_dim'`。本节替代下面的首次安装和切换操作。保持上游摘流，确认其他版本没有运行。若已回退到可用的旧组，先按第 2 节停掉它，再操作故障组。

以下假设按上版手册解包至 `/opt/dsv41-v035rc1-perf`，仅使用 `config/dsv41.local.env`，权重、状态和日志均在项目外。将**修复包和配套校验文件**放在 `/opt`。保留原绝对路径才能通过容器归属检查。若有额外配置或目录不同，先核对路径和配置。任一步失败都应保持摘流。

```bash
cd /opt &&
sha256sum -c dsv41-v035rc1-perf.tar.gz.sha256 &&
test ! -e dsv41-v035rc1-perf.b5dad52 &&
test ! -e dsv41-dsa-stage &&
mkdir -m 700 dsv41-dsa-stage &&
tar -xzf dsv41-v035rc1-perf.tar.gz -C dsv41-dsa-stage &&
install -m 600 dsv41-v035rc1-perf/config/dsv41.local.env dsv41-dsa-stage/dsv41-v035rc1-perf/config/dsv41.local.env &&
(cd dsv41-v035rc1-perf && bash scripts/watchdog.sh stop --all) &&
mv dsv41-v035rc1-perf dsv41-v035rc1-perf.b5dad52 &&
mv dsv41-dsa-stage/dsv41-v035rc1-perf . &&
rmdir dsv41-dsa-stage &&
cd dsv41-v035rc1-perf &&
bash scripts/container.sh recreate &&
bash scripts/watchdog.sh start
```

**仅本次修复需要重建故障容器。** 同名补丁内容变更会触发旧容器的校验保护。`recreate` 使用本地固定镜像，替换本实例容器的可写层并重建 KV 池。容器内未挂载的文件不会保留。编译缓存自动切换目录，池需重新预热。权重和原校验记录有效时无需重做 `make checkpoint`。按第 3 节检查本次启动的日志和健康状态，全部通过后再放流。故障目录备份只供排查，回退目标仍为上一个可用版本。

## 1. 首次安装，旧服务继续运行

将本次发布包和同批次 SHA-256 文件放入 `/opt`。保留旧目录、旧容器和配置供回退。若新目录已存在，先确认版本和实例归属，切勿覆盖。

```bash
cd /opt &&
sha256sum -c dsv41-v035rc1-perf.tar.gz.sha256 &&
test ! -e dsv41-v035rc1-perf &&
tar -xzf dsv41-v035rc1-perf.tar.gz &&
cd dsv41-v035rc1-perf &&
install -m 600 config/dsv41.docker.env.example config/dsv41.local.env &&
vi config/dsv41.local.env
```

只需核对 `DSV41_MODEL` 的绝对路径并填入原 `DSV41_API_KEY`。不要把旧配置覆盖到新模板上。确认新实例名和目录未被其他部署使用。

```bash
cd /opt/dsv41-v035rc1-perf &&
make checkpoint
```

权重校验会读取约 490 GiB，建议在低峰执行。**失败时保留旧服务，不进入下一步。** 校验成功后，同一权重和校验记录无需每次启动重做。若文件、存储或校验记录变化，请重新核对。

## 2. 切换时停止旧服务

**先在上游关闭外部流量。** 以下为旧版命令，按现场修改旧项目路径。若旧服务由 systemd 托管，用 `systemctl stop dsv41-container.service` 替代第一条 watchdog 命令，并确保旧单元不会随重启拉起。不要让两个托管方同时运行。

```bash
cd /opt/vllm-ascend-deepseek-v41-a3 &&
bash scripts/watchdog.sh stop &&
bash scripts/watchdog.sh drain-stop &&
bash scripts/container.sh down &&
bash scripts/container.sh status
```

确认旧主容器为 `exited`、旧池已关闭、设备已释放后再继续。排空默认最多等待 120 秒，超时可能中断剩余请求。首次安装且节点空闲可跳过此节。

## 3. 启动并确认就绪

```bash
cd /opt/dsv41-v035rc1-perf &&
bash scripts/watchdog.sh start
```

启动命令在后台运行。watchdog 自动创建或启动容器、应用补丁、建池、加载模型，并在解除排空前完成四个 rank 各一次鉴权短生成以及 16 个 worker 的通信、图执行和 KV 容量检查。无需再执行 `prepare`、`upgrade`、`make serve` 或 `make resume`。

```bash
tail -f /data/dsv41-v035rc1-perf/logs/watchdog.log
# 看到“服务已就绪”后按 Ctrl+C 退出日志查看
bash scripts/watchdog.sh status
bash scripts/container.sh pool-health &&
curl --noproxy '*' -fsS http://127.0.0.1:8021/router/ready &&
curl --noproxy '*' -fsS http://127.0.0.1:8021/health
```

确认 watchdog、vLLM 和 router 均在运行，状态为 `HTTP 200` 且上述检查全部成功后，才可恢复上游流量。新池需要预热。模型日志位于 `/data/dsv41-v035rc1-perf/logs/serve_*.log`。

## 4. 故障回退

手动模式下新组冷启动只尝试一次，**不会自动切回旧版本**。若失败或放流后发现异常，保持或重新执行外部摘流，保存日志。确认以下停机命令成功后，才可从原目录恢复旧组。

```bash
cd /opt/dsv41-v035rc1-perf &&
bash scripts/watchdog.sh stop --all &&
bash scripts/container.sh status
```

确认新主容器已退出或未创建、池已释放。原先使用手动 watchdog 托管的旧组执行以下命令，原先使用 systemd 的恢复原单元。

```bash
cd /opt/vllm-ascend-deepseek-v41-a3 &&
bash scripts/watchdog.sh start
```

等待旧组健康后再放流。停机或归属检查失败时，保留摘流并排查，禁止强行删除排空标记、容器或锁。

## 默认配置

- `dsv41-v035rc1-perf` 独立容器，实例 `dsv41-perf`，状态目录 `/data/dsv41-v035rc1-perf`，PID 目录 `/run/dsv41-perf`。
- 425984 上下文，TP4、DP4、EP16、DSpark K5、4096 tokens/步、32 序列/rank，保留 FULL_DECODE_ONLY、外部 cost 路由及 256 GiB device_sdma 池。主存预留 64 GiB，建池前约需 526 GiB 可用主存，加载前约需 270 GiB。
- 模板已启用 `DSV41_BOUNDED_MC2=1`。主草稿按跨 DP 最大 token 数选路，1–192 走 Fused MC2 mode 1，超过 192 走 ALLTOALL。共享专家仍按 TP4 分片，关闭共享专家多流、Shared Expert DP 和 NPUGraphEx。
- 自动应用 10 个 Python 补丁，包含 DSA 维度缓存。DSpark 分片过滤需通过权重映射审计，失败时保留完整加载。编译缓存按运行环境隔离，分词解析和流式记账优化随代码生效。

更多信息见[离线环境与排障](offline-deployment.md)、[被动观测与性能基线](automated-cutover.md#被动观测)。如需由脚本接管旧服务并自动尝试回退，请从全新目录改用[自动切换流程](automated-cutover.md)，不要混用两套操作。
