# 补丁

`v0.35.0rc1-a3` 镜像内有两套补丁基线:vllm-ascend `v0.35.0rc1`(`4ec488863`)和
vLLM `v0.35.0`(`4cc0dd4`)。补丁只改 Python,镜像里预编译的 `.so` 照常使用。

```text
scripts/patches/vllm-ascend-v0.35.0rc1/
├── 0001-kvpool-lookup-error.patch
├── 0002-kvpool-lookup-metrics.patch
├── 0003-dspark-shard-filter.patch
├── 0004-dsa-config-scalars.patch
├── 0005-bounded-mc2.patch
├── series.conf
└── README.md

scripts/patches/vllm-4cc0dd4/
├── 0001-deepseek-v41-encoding-safety.patch
├── 0002-deepseek-v41-effort-budgets.patch
├── 0003-expert-map-cpu.patch
├── 0004-dspark-runtime-evidence.patch
├── 0005-optional-torchcodec.patch
└── series.conf
```

## 1. 补丁一览

### 0001 · Memcache 查询异常按未命中处理(vllm-ascend,必需)

`lookup_key.py`。worker 处理查询出错时回 `RESP_ERR`,上游客户端按成功结果解码并抛异常,
调度器调用处没有捕获。补丁让错误应答和解码失败都返回零命中,并补发送超时,
把关闭时对服务线程的 `join` 限制在 5 秒内。接收超时、失败后重建客户端和服务端轮询上游已有。

`serve.sh` 每次 Docker 启动都执行 `apply_patches.sh verify`,校验不过拒绝启动。

### 0002 · 查询指标(vllm-ascend,可选)

保留 `vllm:ascend_store_lookup_{count,seconds}_total`(次数含失败的调用)。只影响观测。

### vLLM 0001 · DeepSeek V4.1 prompt 编码安全

- 保留原生 tokenizer 的普通文本编码，删除旧的零宽字符转义。
- 只带 tools、没有正文的 `developer` 消息可以渲染;
- 编码不再改写调用方传入的 `context`。

### vLLM 0002 · `reasoning_effort` 数值

| 取值 | 本部署(与升级前一致) | 上游 v0.35.0 与厂商参考 |
|---|---:|---:|
| `low` | 25 | 50 |
| `high`(默认) | 50 | 75 |
| `xhigh` | 75 | 75 |
| `max` | 100 | 100 |

要改用上游数值:从 `scripts/patches/vllm-4cc0dd4/series.conf` 删掉这一行,然后
`bash scripts/container.sh recreate` 并重启服务。不带 `reasoning_effort` 的请求思考预算会从
50 变为 75。

### vLLM 0003 · 专家映射日志

仅启动时将映射复制到 CPU 列表，按原顺序记录非空项。

### vLLM 0004 · DSpark 实际执行记录

Ascend DSpark 调用的 DFlash 基类首次完成真实 FULL 草稿图调度后，每个 worker 打印一次 `DSV41_DRAFT_FULL`，排除 dummy 和 profile。`make runtime-check` 检查本次启动的 DP/TP 坐标、异步调度、混合 KV、SWA 与 K。该记录仅证明首次命中，仍需观察后续是否回退。

### vLLM 0005 · 可选视频依赖

先检查 torchcodec 父包，缺失时跳过子模块探测。保留已有视频解码逻辑。

### Ascend 0003–0005 · A3 启动和推理

- 0003 仅在通过权重名称审计后，允许 DSpark 跳过整片主模型权重。混合分片保留，记录每个加载进程实际参数数目。
- 0004 在公共父类 `AscendDSAV41MetadataBuilder` 内按实例缓存固定模型维度。通用 builder 和 FlashMLA 草稿会将自身传给专用类的非绑定方法。请保留父类上的 `_model_dim`，并用 `make image-test` 验证 SMLA、QLI 和延迟回调。修改补丁内容后应重建已安装旧补丁的容器。
- 0005 在 [Docker 生产模板](../config/dsv41.docker.env.example) 默认启用的 `DSV41_BOUNDED_MC2=1` 下校验 A3、TP4/DP4/EP16、K5、容量和 DP 同步。按跨 DP 最大 token 数为主模型和草稿选择相同通信方式，1–192 走镜像内置 W4A8 融合算子，更大的批次走 ALLTOALL。仅 KV 加载的空上下文不选融合。图捕获后汇总启动证据，保留 `DSV41_DRAFT_FULL` 的独立检查。禁用时沿用原选择器。

## 2. 随 rc2 退役的补丁

| 补丁 | 原因 |
|---|---|
| `0001-envs-gates`、`0002-dsa-v41`、`0004-model-opts`、`0005-packed-cache-slot-mapping-scalar` | 针对 rc2 代码的性能改动,未移植;对应的 `VLLM_ASCEND_V41_*` 开关一并删除 |
| `0101-kvpool-mrv2-resume`、`0102-engram-lookback-safe-address` | 上游已覆盖 |
| `0103-kvpool-lookup-timeout` | 超时与重连上游已有,其余并入上面的 0001、0002 |
| `0003-dsa-v1-o-proj-2d` | 此前已移除:V4.1 不执行该路径 |

退役的性能补丁和镜像里不再提供的 jemalloc 会带来多少时延变化尚未实测,以切换窗口的负载验收为准。

## 3. 应用与回滚

```bash
bash scripts/apply_patches.sh status    # 报告各组件状态
bash scripts/apply_patches.sh check     # 只读预演两套补丁
bash scripts/apply_patches.sh apply     # 应用(幂等)
make verify                             # 校验记录、序列和已部署源码
bash scripts/apply_patches.sh revert --force
```

- 默认管理 `$DSV41_ROOTFS/vllm-workspace/` 下的 `vllm-ascend` 与 `vllm`;用 `SRC` 和 `PATCH_DIR`
  调试单组件。
- 每棵源码树的 `.patches-applied.d/manifest.json` 记录基线、有序补丁 SHA-256 和安装结果。
- 序列变更、源码漂移或 Git 基线变化会使 `verify` 失败。Git 基线一致时可用旧记录回滚后重装,
  否则重建容器。无 Git 的解包树用 `patch -p1` 安装,回滚靠重新解包。

## 4. 验收

容器内的离线用例不需要 NPU(查询 RPC、指标、编码器);`ServingTest` 需要服务已启动。

```bash
make image-test
make serving-test  # 服务启动后
```

`ServingTest` 读取 `DSV41_BASE_URL`、`DSV41_SERVED_NAME` 和 `DSV41_API_KEY`。

## 5. 升级到下一个镜像时

1. 用新镜像跑 `apply_patches.sh check`,看哪些补丁不再适用;
2. 对照上游源码确认问题是否已修复,已修复的删除并记到 §2;
3. 更新 `common.sh` 的镜像 ID 和 `patch_install.py` 两个完整 SHA;
4. 改动性能相关代码后用 `bench_8k.py` 对比**每步时延**,不要只看吞吐。
