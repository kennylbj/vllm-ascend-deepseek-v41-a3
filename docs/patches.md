# 补丁

`v0.34.0rc1-a3` 镜像内有两套补丁基线:vllm-ascend `v0.34.0rc1`(`f76408ca5`)和
vLLM `v0.34.0`(`62d4bc3`)。补丁只改 Python,镜像里预编译的 `.so` 照常使用。

```text
scripts/patches/vllm-ascend-v0.34.0rc1/
├── 0001-kvpool-lookup-error.patch
├── 0002-kvpool-lookup-metrics.patch
├── 0101 … 0107   # A3 性能补丁
├── series.original.conf
├── series.conf
└── README.md

scripts/patches/vllm-62d4bc3/
├── 0001-deepseek-v41-encoding-safety.patch
├── 0002-deepseek-v41-effort-budgets.patch
└── series.conf
```

## 1. 补丁一览

### 0001 · Memcache 查询异常按未命中处理(vllm-ascend,必需)

`lookup_key.py`。worker 处理查询出错时回 `RESP_ERR`,上游客户端按成功结果解码并抛异常,
调度器调用处没有捕获。补丁让错误应答和解码失败都返回零命中,并补发送超时,
把关闭时对服务线程的 `join` 限制在 5 秒内。接收超时、失败后重建客户端和服务端轮询上游已有。

`serve.sh` 每次启动引擎前执行 `apply_patches.sh --deployment verify`,校验不过拒绝启动。

### 0002 · 查询指标(vllm-ascend,可选)

保留 `vllm:ascend_store_lookup_{count,seconds}_total`(次数含失败的调用)。只影响观测。

### Ascend 0101–0107 · A3 推理优化

依次注册开关、缓存 DSA 静态元数据、合并槽位映射、优化整数计算、改进 RoPE 查询、融合 QNorm 动态量化、分片 Engram WKV。参考 [CJYLZS A2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2) 的优化方向，按 rc1 的 A3 路径实现。静态编译及 renderer 由启动脚本配置。详见[适用条件与回退](performance-1214.md)。

### vLLM 0001 · DeepSeek V4.1 prompt 编码安全

- 正文、reasoning、content blocks、工具结果、工具参数键值里的控制 token 转义后进入 prompt;
- 只带 tools、没有正文的 `developer` 消息可以渲染;
- 编码不再改写调用方传入的 `context`。

### vLLM 0002 · `reasoning_effort` 数值

| 取值 | 本部署(与升级前一致) | 上游 v0.34.0 与厂商参考 |
|---|---:|---:|
| `low` | 25 | 50 |
| `high`(默认) | 50 | 75 |
| `xhigh` | 75 | 75 |
| `max` | 100 | 100 |

要改用上游数值:从 `scripts/patches/vllm-62d4bc3/series.conf` 删掉这一行,然后
`bash scripts/container.sh recreate` 并重启服务。不带 `reasoning_effort` 的请求思考预算会从
50 变为 75。

## 2. 随 rc2 退役的补丁

| 补丁 | 原因 |
|---|---|
| `0001-envs-gates`、`0002-dsa-v41`、`0004-model-opts`、`0005-packed-cache-slot-mapping-scalar` | 已移除旧 rc2 实现，rc1 的实现和启用条件见 0101–0107 |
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
  调试单组件。正式启动、自检、容器安装及 `make verify` 使用 `--deployment`，忽略上述调试变量和 `DSV41_PATCH_SRC`、`DSV41_PATCH_DIR`，始终检查两个部署组件。
- 每棵源码树的 `.patches-applied.d/manifest.json` 记录基线、有序补丁 SHA-256 和安装结果。
- 序列变更、源码漂移或 Git 基线变化会使 `verify` 失败。Git 基线一致时可用旧记录回滚后重装,
  否则重建容器。无 Git 的解包树用 `patch -p1` 安装,回滚靠重新解包。

## 4. 验收

容器内的离线用例不需要 NPU(查询 RPC、指标、编码器);`ServingTest` 需要服务已启动。

```bash
DSV41_CONTAINER_SOURCE_ENV=1 bash scripts/container.sh exec -- \
  env PYTHONPATH=/vllm-workspace/vllm-ascend:/vllm-workspace/vllm \
  python3 -m unittest discover -s tests/ut -v
```

`ServingTest` 读取 `DSV41_BASE_URL`、`DSV41_SERVED_NAME` 和 `DSV41_API_KEY`。

## 5. 升级到下一个镜像时

1. 用新镜像跑 `apply_patches.sh check`,看哪些补丁不再适用;
2. 对照上游源码确认问题是否已修复,已修复的删除并记到 §2;
3. 更新 `container.sh` 里的 `DSV41_EXPECT_VLLM_ASCEND_COMMIT`;
4. 改动性能相关代码后用 `bench_8k.py` 对比**每步时延**,不要只看吞吐。
