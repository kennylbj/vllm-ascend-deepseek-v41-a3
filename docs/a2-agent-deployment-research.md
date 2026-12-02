# 六台 Atlas A2 的长上下文 Agent 部署

2026-11-13。假设目标模型仍为本项目的 DeepSeek-V4.1-Flash-1017，六台机器均有 8 个 64 GB HBM 的 910B 设备，且有可用的跨节点 NPU RDMA。建议采用 **三组独立的 W4A8 1P1D，每组一台 Prefill 加一台 Decode，组内使用 Mooncake KV Cache Pool，统一入口按会话和负载选组**。先用一组回放真实 Agent 流量，再复制到三组。硬件规格、网络、业务容量和量化精度均以现场验收为准。 [上游 A2 模型与硬件规格](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html#31-model-weight) · [华为 Atlas 800I A2 规格](https://e.huawei.com/cn/products/computing/ascend/atlas-800i-a2)

## 上游基线

| 方案 | 节点和并行布局 | 上游验证边界 |
| --- | --- | --- |
| W4A8 1P1D + Mooncake KV Cache Pool | 2 台。P `DP2/TP1/PCP4`，D `DP8/TP1`，各占用本机 8 个设备，启用 EP 和 Model Runner V2 | 启动、冒烟、16K 输入饱和测试、128K 多前缀服务。 |
| W4A8 双机混部 | 2 台，全局 `DP2/TP8/EP16`，每机 1 个 DP rank，跨机 EP | 启动、文本与图像冒烟、16K 输入。长上下文和高并发性能需现场验收。 |
| W8A8 P/D | 4 台。两台 P 共同运行 `DP4/TP4`，两台 D 共同运行 `DP8/TP2` | 是 W8A8 的独立拓扑。上线前需验证容量，剩余两台只够按上游规格部署一组混部服务。 |

依据是 `v0.32.0rc1` 标签中的模型教程 §3.1、§5.2、§5.4、§5.5 和 §11。该版本是候选版，可作为验收基线，配套 upstream vLLM `0.32.0`、CANN `9.2.1`、torch-npu `2.10.0.post7` 和 `mooncake-transfer-engine-npu` `0.3.14.rc1`。部署时锁定 A2 镜像 digest、驱动和固件组合及权重快照。模型教程首页的摘要表仍列出四节点 P/D，选型以 §3.1 按量化区分的表格和 §5.2 的 A2 实际命令为准。 [固定标签教程](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md) · [v0.32.0rc1 发布说明](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.32.0rc1) · [A2 教程更新 #20292](https://github.com/vllm-project/vllm-ascend/pull/20292)

上游把教程的 P/D 实现定位为参考示例，推荐生产采用 MindIE Motor + vLLM Ascend。生产控制面优先评估 Motor，核实本方案的具体 A2、W4A8、Mooncake 和版本组合，以及健康检查、会话路由与组级摘流。已有生产 P/D 调度和网关时，也可按同一标准验收。 [上游生产建议](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#1-introduction) · [MindIE Motor 架构](https://www.hiascend.com/document/detail/en/mindie/310/servicedeploy/servicedev/docs/en/architecture.md)

仓库实测使用 8×910C 的 A3，暴露 16 个逻辑设备，W8A8 和 `DP2/TP8`。2K 热前缀、8K 推测解码以及 1M 配置下的显存数据都来自这套 A3 环境。可复用项目的离线镜像管理、权重校验、进程监控、API 回归和 KV 感知路由的思路。A2 的 P/D 启动、两侧协调和 KV 传输应以同一上游版本的 A2 脚本为基线，现有 router 的本地 rank 拓扑及 rc2 私有补丁需逐项重新确认。 [项目 README](../README.md) · [项目压测](performance.md) · [项目路由](router.md)

选择 P/D 分离的依据是项目的长输入生产日志：平均输入约 66–84K、单步 prefill token 预算为 16384 时，两个 DP rank 同时停顿的观测窗口占 65.6%。项目将现象归因于 DP+EP 下逐步同步；缓存命中和负载均衡能减少重算或热点，无法消除这种等待。P/D 分离将长输入的计算与流式输出隔开，新增的 KV 传输、两侧排队和各自的 EP 同步仍会影响尾延迟，需在 A2 实测。 [项目生产日志分析](performance.md)

## 六台分配和运行方式

- `A2-01(P)+A2-02(D)`、`A2-03(P)+A2-04(D)`、`A2-05(P)+A2-06(D)` 各自有完整的 PD 路由与缓存池，入口对三个完整服务做主动健康检查和摘流，检查覆盖 P、D、KV 传输和端到端短请求。跨机分别验证 `hccn_tool` 链路和 NPU IP 连通，以及 KV 传输延迟和实际带宽。单机故障按一组摘除，两个健康组要通过峰值流量回放才能承诺 N−1 容量。 [A2 P/D 示例及服务验证](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment) · [Ascend 跨节点通信](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/features/pd_disaggregation_mooncake_multi_node.html#verify-multi-node-communication-environment)
- 入口按租户和会话保持组亲和，同时按排队 token、KV 占用、P/D 健康和长请求额度溢出到其他组。组内可测试 `--enable-prefill-affinity` 与稳定的 `X-Session-Id`。上游示例的亲和模式会粘住繁忙 P 端，需在回放中与默认负载路由比较。稳定消息、工具定义和文档顺序，把新增工具结果追加到尾部。故障后由 Agent 从持久化对话恢复并重算缓存，工具副作用由 Agent 层做幂等和去重。 [上游 P 端会话亲和 #19708](https://github.com/vllm-project/vllm-ascend/pull/19708) · [项目路由成本模型](router.md)
- `MooncakeHybridConnector` 传输当次请求的 P→D KV，`AscendStoreConnector` 加 Mooncake 复用跨轮前缀，V4.1 用 `use_layerwise=false`。上游示例由 P 端贡献约 192 GB DRAM 并使用本机 SSD，D 端不贡献池容量。两个角色都启用 INT8 Engram 主机卸载和同机 DP 共享，上游要求 host IPC 或至少 `320g` 的 `/dev/shm`。分别测量 Engram 驻留、池容量、锁页、容器限额与 NUMA，并给 OS 和运行时留余量。权重和缓存 SSD 按容量和 I/O 分别核算。 [A2 Mooncake 配置](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html#54-1p1d-deployment-with-mooncake-kv-cache-pool) · [项目权重清单分析](w4a8-compatibility.md)
- 初期建议把默认总窗口设在 128K 档，网关为推理、回复和工具调用保留输出预算。按输入长度和未命中 token 做准入，超长任务配额单列。用同一批 Agent 任务对比冷缓存、暖缓存、多会话并发和长工具输出的 p95/p99 TTFT、ITL、任务完成时间、任务成功率和工具调用正确性，同时核对缓存命中 token、P→D 传输、P/D 排队、HBM 和 preemption。上游启动示例设置 1,048,576，D 端每设备固定的 4.28 GiB KV 预算在 1M 请求下只剩约 2% 余量。发布时按 128K、256K、512K、1M 分档验收，业务 SLO 和 QPS 以现场压测确定。 [DeepSeek 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [A2 P/D 参数](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html#5225-key-parameter-descriptions) · [上游验证边界](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html#11-limitations)

压测从上游角色参数起步：P 的 `max-num-batched-tokens=4096`，D 为 `512`，D 的 `kv-cache-memory-bytes=4600000000`。批次预算按 DP rank 计算。用同一批业务流量回放对比普通 1P1D、带池 1P1D 和双机混部，再摘除一组，计入冷缓存重算，确认剩余两组能承接目标峰值。容量以单位时间内完成且满足延迟目标的 Agent 任务数衡量，工具调用精度用 W8A8 做对照。 [A2 角色参数](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html#5225-key-parameter-descriptions)

## 沿用仓库的部署步骤

把仓库用作离线容器和验收工具。首组以 A2 镜像、W4A8 权重和上游 P/D 启动器运行，随后把实机验证过的角色配置纳入仓库。建议为 A2 单独增加配置模板和 `serve_a2_pd.sh` 入口，角色启动参数以固定版本教程 §5.2.2 和 §5.4 为准。 [上游 A2 教程](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#52-1p1d-pd-disaggregated-deployment)

1. **复用 `container.sh`。** 首组两台预先导入验收用的 A2 镜像，在各自的 `config/dsv41.local.env` 显式设置 `DSV41_RUNTIME=docker`、`DSV41_IMAGE`、`DSV41_MODEL`、`DSV41_SKIP_PATCHES=1`、`DSV41_KV_OFFLOAD=0`，以及专用的 `DSV41_PID_DIR` 和持久化 `DSV41_STATE_DIR`。使用 `container.sh up`，进容器检查镜像版本和设备。Mooncake 配置和缓存盘可用 `DSV41_DOCKER_EXTRA_MOUNTS` 挂载。原 `DSV41_KV_OFFLOAD` 开关控制的是仓库的单机 `host_shm` Memcache。 [容器启动与挂载](../scripts/container.sh) · [单机 Memcache 配置](../scripts/kv_offload.sh)
2. **独立启动 P、D 与 P/D 代理。** 组内先起 Decode，再起 Prefill，最后挂上代理，以 `MooncakeHybridConnector` 验证 P→D 传输。加入组内前缀池时，先启动 Mooncake Master，再按上述顺序启动两侧及代理。在容器内设置各角色的网卡、设备和 `MOONCAKE_CONFIG_PATH`。`container.sh exec` 只透传部分环境变量前缀，角色模板应显式设置这些参数。仓库的 `serve.sh` 将所有 DP rank 设为本机，且预置了混部的图编译、推测解码与 HCCL 参数。 [容器 exec](../scripts/container.sh) · [现有启动器](../scripts/serve.sh) · [上游缓存池启动顺序](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#544-startup-and-verification)
3. **按完整服务组接入网关。** P/D 代理根据 Prefill 响应中的 KV 传输参数构造 Decode 请求。现有 `prefix_router.py` 每次请求只选择一个完整上游，且 `/health` 要求所有上游健康。生产入口以组为单位做会话亲和、限流和摘流。用独立服务管理 P、D、Mooncake Master 和代理。组级就绪检查覆盖组内后端与一次短请求，仓库现有 watchdog 只探测本机 `/health`。 [上游代理源码](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) · [仓库路由](../scripts/prefix_router.py) · [现有 watchdog](../scripts/watchdog.sh)
4. **复用 API 验收。** `tests/smoke_test.py` 可指向提供 `/health`、`/v1/models`、`/v1/chat/completions` 的生产入口。直接使用上游示例代理验收时，分别检查 P/D rank 的 `/health`、代理的 `/healthcheck` 和代理上的聊天请求，再验证流式工具调用和 KV 命中。将首组通过验收的配置复制到另外两组。 [仓库冒烟脚本](../tests/smoke_test.py) · [工具调用示例](api.md#5-工具调用) · [上游代理](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)

## 回退和硬件分支

先对比无外部池的 1P1D，保留 Mooncake 的 P→D 传输。若池故障处理或缓存收益达不到要求，可摘除该组后切回普通 1P1D。混合注意力的外部池加载失败有重算限制，需实际演练组级切换和 Agent 侧恢复。若 P/D 整体的 RDMA 传输或长尾达不到业务指标，比较三组两节点 W4A8 混部。混部的跨机 EP 仍需可靠互联，同样要过长上下文门槛。若 W4A8 的任务成功率达不到要求，测四台 W8A8 P/D 加两台 W8A8 混部，分别验证备用组承载能力与上下文服务等级。六台均为 32 GB HBM、卡数不足或无可靠 NPU RDMA 时，需要重新验证模型切分及容量，或使用已验证能在现有硬件上留出 KV 余量的模型。先以 `npu-smi info` 和设备清单核实每台的实配。 [固定标签教程](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md) · [AscendStore 缓存池约束](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#constraints-and-limitations) · [华为 NPU 设备型号查询](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation_basic_usage.md)
