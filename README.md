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

先看[前置依赖](docs/deploy.md)。从零下载并构建建议预留至少 700 GiB 本地 NVMe **磁盘空间**。已有约 375 GiB 源文件可直接复用，仍需为 TP4 重排、草稿和编译缓存留出空间。普通 24 GB 4090 不适用。显存余量很小，接显示器或运行其他 CUDA 进程都可能使捕获失败。

### 先选 Engram 放在哪里

| 启动设置 | 主机内存需求 | 使用建议 |
|---|---|---|
| `DS_ENGRAM=ram`（默认） | 两层表合计约 **188.83 GiB** 常驻，整机建议 **384 GiB 或更多** | 内存充足时优先使用，文末性能数据来自此模式 |
| `DS_ENGRAM=disk`（实验） | 从本地 NVMe 按需读行，**免去约 188.83 GiB 的整表常驻需求**，不沿用 384 GiB 的建议 | 需要支持直接 I/O 的文件系统，随机读延迟可能降低吞吐 |

磁盘模式仍需主存容纳视觉锁页、索引、读写缓冲、驱动和系统进程。整表大小不能直接当成实测峰值降幅。分片读取测试已通过，四卡端到端的最低内存、速度与稳定性尚未测定。两种模式都保留四卡显存中的全部路由专家和共享 KV 池。[查看存储原理](docs/design.md)

### 准备工作目录

```bash
git clone https://github.com/bluewowo/flare-ds1214-trellismx-sm89.git
cd flare-ds1214-trellismx-sm89
export CUDA_VISIBLE_DEVICES=0,1,2,3
export WORK="$HOME/ds1214-tp4"
export DS_ENGRAM=ram    # 主存有限时改为 disk
```

默认启用 L15 投影。**只有需要 DUO 时**，才在部署前额外执行下面两行，指向已取得的 [WARMIND 文件](docs/steering.md)。原下载地址匿名访问曾返回 HTTP 401，普通版无需这个文件。

```bash
export DS_DUO=1
export DS_SIDECAR="$HOME/weights/warmind-1214-steering.safetensors"
```

### A. 尚未下载模型

```bash
./ds1214.sh up "$WORK"
```

`up` 会下载依赖和两套模型输入，编译、组装、重排权重并启动前台服务。**已下载权重请直接用 B，已有完整工作目录用 C。**

### B. 已下载权重，首次部署到四卡

需要下面两个目录。使用 Hugging Face 缓存时，路径应指向具体版本的 `snapshots/<提交号>` 目录。

| 本地目录 | 需要的文件 |
|---|---|
| `TRELLIS_DIR` | [TrellisMX 源文件清单](scripts/manifest.json)，含 `trellismx_tp2/` 下 80 个分片、索引、非专家权重和 QAD 文件。仅有预编译 Core 无法重排 |
| `BASE_DIR` | [官方 1214 文件清单](scripts/official.json)，含第 1、2、43–48 片及配置、分词器、`inference/`、`encoding/` 等。已有完整 48 片也可直接用 |

把下面两行改成实际路径。**`WORK` 要和官方第 47、48 片的真实文件在同一文件系统**，组装时需要创建硬链接。跨盘或仅下载了一套权重时看[已有权重的特殊情况](docs/deploy.md#local-inputs)。

```bash
export TRELLIS_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE"
export BASE_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214"

# 在新工作目录中执行一次。若文件已分别放在 WORK/trellis 和 WORK/base，跳过两条 ln。
(
  set -eu
  mkdir -m 700 -p "$WORK"
  ln -sT "$(realpath -e "$TRELLIS_DIR")" "$WORK/trellis"
  ln -sT "$(realpath -e "$BASE_DIR")" "$WORK/base"
  ./ds1214.sh install "$WORK"
  ./ds1214.sh build "$WORK"
  ./ds1214.sh test "$WORK"
  ./ds1214.sh assets "$WORK"
  ./ds1214.sh prepare "$WORK"
  ./ds1214.sh plan "$WORK"
  ./ds1214.sh serve "$WORK"
)
```

这条路径跳过两套大权重下载。首次构建依赖和 L15 小文件仍可能联网。`prepare` 会检查输入并重排，首次会顺序读取两张 Engram 表计算摘要，即使选了 `disk` 也会有这次读盘。请保留源目录及链接。

### C. 已部署完成，重启或切换存储模式

先按 Ctrl+C 停止旧实例，等四个 rank 退出。在仓库目录恢复原来的 `WORK`、显卡和 DUO 设置，任选一条命令。切换 Engram 无需重新下载、量化或重排。

```bash
DS_ENGRAM=disk ./ds1214.sh serve "$WORK"
# 切回内存模式时，停服后改用下一条
# DS_ENGRAM=ram ./ds1214.sh serve "$WORK"
```

磁盘模式启动后检查四个 rank 是否都打印 `ENGRAM_DISK_READY`。换终端后若未指定 `DS_ENGRAM`，脚本默认使用 `ram`。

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
