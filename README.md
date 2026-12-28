# DeepSeek V4.1 Flash 1214 · TrellisMX 2.65 bpw · Flare SM89

**4 × RTX 4090 48 GB · TP4 · 8 路文本 · 800,000 token 共享池 · DSpark · 视觉输入**

这套配方从公开的 TrellisMX 源分片和 DeepSeek 官方权重开始，在本机构建 Flare、重排专家并捕获计算图。目标是用四张 48 GB Ada 卡跑完整的 1214 多模态模型。全部路由专家常驻显存。Engram 默认放在主机内存，也可选择实验性 NVMe 按需读取。视觉大矩阵使用锁页主存，计算在 GPU 上完成。

[从零部署和验收](docs/deploy.md) · [八并发、算子与 Engram](docs/design.md) · [DUO 和短对话投影](docs/steering.md) · [验证范围与安全](docs/validation.md)

| 项目 | 本配方 |
|---|---|
| 硬件 | Linux x86-64，4 张独占的 SM89 48 GB 卡，四卡之间的 12 个有向 P2P 检查均须通过 |
| 量化 | TrellisMX 混合位宽路由专家，约 2.65 bpw。Engram、主干其他张量和草稿另计 |
| 并发 | 文本最多 8 路，图像并发 1。四卡合计 6250 页 × 128 token，输入和生成共用 |
| Prefill / Decode | 1024 行分块、FP8 MoE 路径、INT6 ring、专用小批验证内核、12 个前缀状态 |
| 投机 | DSpark 每路上限 4 枚，整批验证预算 20 行，自适应深度 |
| 行为 | 第 15 层 mHC 投影默认启用。可选 WARMIND DUO，按请求调节 |
| 接口 | `http://127.0.0.1:8099/v1`，模型名 `DeepSeek-V4.1-Flash` |

## 快速部署

先看[前置依赖](docs/deploy.md)。建议至少预留 700 GiB 本地 NVMe 可用空间，内存模式建议 384 GiB 或更多主机内存。普通 24 GB 4090 不适用。显存余量很小，接显示器的卡或其他 CUDA 进程都可能使捕获失败。

```bash
git clone https://github.com/bluewowo/flare-ds1214-trellismx-sm89.git
cd flare-ds1214-trellismx-sm89
export CUDA_VISIBLE_DEVICES=0,1,2,3
export WORK="$HOME/ds1214-tp4"
./ds1214.sh up "$WORK"
```

`up` 会联网下载约 375 GiB 模型输入及构建依赖。在私有工作目录编译、组装权重并启动前台服务。首次执行前请确认磁盘、网络、模型许可和驱动。日后启动直接用 `./ds1214.sh serve "$WORK"`。按 Ctrl+C 正常停止，等待四个 rank 都退出。

默认命令包含 L15 投影，**不依赖 DUO 文件**。要复现同时支持普通请求和 DUO 请求的配置，先取得匹配的 sidecar。原地址匿名访问曾返回 HTTP 401，仓库不代发该文件。两种启动方式任选其一。

```bash
export DS_DUO=1
export DS_SIDECAR="$HOME/weights/warmind-1214-steering.safetensors"
./ds1214.sh up "$WORK"
```

内存不足时，在启动命令前设置 `DS_ENGRAM=disk`。磁盘路径已通过原生分片读取测试，尚无四卡端到端速度和稳定性结论。详见[存储选型](docs/design.md)。

## 核对服务

在另一个终端进入仓库。第一条只读元数据，第二条会发送八个请求。

```bash
python3 tests/smoke.py
python3 tests/smoke.py --run --lanes 8
```

```bash
curl -fsS http://127.0.0.1:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"用一句话解释张量并行。"}],"reasoning_effort":"high","temperature":0.3,"max_tokens":2048}'
```

## 参考结果

下表来自四张 48 GB 4090 的内存驻留部署。两组都启用了 L15 并加载同一份 sidecar。短代码请求，关闭思考，温度 1，输出上限 384，单位为整批 tok/s。提示、接受率、驱动和卡间互联都会影响结果。

| 请求设置 | 单路 | 四路合计 | 八路合计 |
|---|---:|---:|---:|
| 普通，强度 0 | 316.98 | 594.65 | 642.23 |
| DUO，强度 1 | 301.80 | 598.40 | 683.74 |

八路提升主要反映整批吞吐。长上下文、工具请求和图片不应套用这组数字。已知部分多图顺序任务会混淆颜色，详见[验证记录](docs/validation.md)。

## 分发方式和来源

本项目采用源码补丁和本机构建。`ignition debug-serve` 是上游诊断入口，本配方使用自编译运行库直接加载本地模型。无须作者的 Core、签名私钥、GitHub 账号或共享证书。仅监听本机，切勿直接暴露到公网。

- [TrellisMX 源权重](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE/tree/99b0182451539ccb567bc6373775b087a3a09d41) 和 [DeepSeek 官方 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
- [Flare 运行时](https://github.com/hughmadden/hyperflare-inference) · [配方](https://github.com/hughmadden/hyperflare-recipes) · [FlashInfer / B12X](https://github.com/hughmadden/flashinfer)，构建提交和归档摘要见 [sources.lock](sources.lock)
- [WARMIND](https://github.com/jcartu/WARMIND) 与 [karminski 的 1214 短对话分析](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov)
- 独立社区适配。代码许可和上游声明见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和 [licenses](licenses)。权重与外部文件遵循各自发布条款。
