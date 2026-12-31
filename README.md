# DeepSeek V4.1 Flash · Atlas A3

单机 16 个逻辑 NPU，使用本地 Docker 镜像 `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3` 和 x0ken0 1214 W4A8 权重。

## 首次部署

在项目目录执行。已有配置请直接编辑，保留原密钥、实例名和路径。

```bash
cp -n config/dsv41.docker.env.example config/dsv41.local.env
chmod 600 config/dsv41.local.env
```

在 `config/dsv41.local.env` 填写 `DSV41_MODEL` 和 `DSV41_API_KEY`。生产配置启用 Fused MC2，预留更多 NPU 显存。

```dotenv
DSV41_BOUNDED_MC2=1
DSV41_GPU_MEM_UTIL=0.88
```

首次安装或更换权重后运行 `make checkpoint`，然后运行 `make start`。

## 日常操作

| 命令 | 作用 |
| --- | --- |
| `make start` | 启动并等待就绪 |
| `make status` | 查看启动阶段、进程、各 rank 健康情况和显存配置 |
| `make logs` | 跟踪 watchdog、模型和路由日志 |
| `make restart` | 排空并重新加载配置 |
| `make stop` | 停止本实例的 watchdog、推理服务和缓存池 |

默认 OpenAI 接口为 `http://127.0.0.1:8021/v1`，模型名为 `dsv41`。放流前执行 `make smoke`。

以上命令适用于手动托管。升级、systemd、故障排查与回退见[运维指南](docs/operations.md)。
