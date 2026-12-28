# 从空目录到首个请求

## 1. 检查机器

目标环境为 Linux x86-64、CPython 3.12、4 张独占 48 GB SM89 卡、支持 CUDA 13.2 和设备间 P2P 的驱动。本配方不安装、修改或替换显卡驱动。普通 24 GB 卡、部分卡对 P2P 不通、虚拟机禁止设备间访问等情形均不在验证范围内。

在干净的普通用户 shell 中操作。Ubuntu 24.04 可先安装下列系统依赖。其他发行版使用对应开发包。

```bash
sudo apt-get update
sudo apt-get install -y build-essential g++-13 git curl ca-certificates patch tar gzip util-linux \
  pkg-config libssl-dev liburing-dev libnuma-dev numactl pciutils cmake ninja-build \
  nasm protobuf-compiler libprotobuf-dev python3.12-dev python3.12-venv
nvidia-smi
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
ulimit -Hn
df -h "$HOME"
free -h
```

另按 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/) 和 [rustup 安装说明](https://rustup.rs/) 安装工具链。参考构建使用 Rust 1.100.1、NVCC 13.2.86、PyTorch 2.14.1+cu132。`ulimit -Hn` 须至少 65536，容器还需共享内存、锁页内存和 IPC 权限。确保用户态链接器能找到驱动的 `libcuda.so.1`。建议先在裸机复现。

```bash
rustup toolchain install 1.100.1 --profile minimal
export RUSTUP_TOOLCHAIN=1.100.1
rustc -V
cargo -V
uv --version
protoc --version
```

选择一个仍有 **700 GiB 以上可用空间** 的本地 NVMe 文件系统。原文件合计约 375 GiB，另需 TP4 重排件、草稿、临时文件、编译和下载缓存。实际临时占用随工具版本变化。RAM 路径光两层 Engram 就约 188.83 GiB，另需锁页视觉、文件缓存、Python、驱动和系统内存。因此 RAM 模式建议整机 384 GiB 以上。磁盘模式按需读行，免去约 188.83 GiB 的整表常驻，不要求按同样的 384 GiB 预算配置。最低可用主存和整机峰值降幅尚未经过四卡验证。两种模式都要检查容器或服务的内存限额。

## 2. 获取配方

```bash
git clone https://github.com/bluewowo/flare-ds1214-trellismx-sm89.git
cd flare-ds1214-trellismx-sm89
git rev-parse HEAD
export WORK="$HOME/ds1214-tp4"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export DS_ENGRAM=ram
export DS_DUO=0
```

`WORK` 放在仓库之外，使用独立绝对路径，仅用英文、数字、下划线、连字符、点和斜线。脚本自动创建私有目录。现有目录须由本人拥有且权限为 700。请勿设置为主目录本身。更换代码版本时使用新工作目录，保留原目录以便回退。

需要 DUO 时，先读[可选文件说明](steering.md)，设置 `DS_DUO=1` 和 `DS_SIDECAR`。下文所有命令共用同一 shell 的环境变量。`CUDA_VISIBLE_DEVICES` 可改为实际四卡编号，Flare 进程内按可见顺序使用逻辑 0 至 3。启动前排空其他任务，脚本不会代停任何服务。

## 3. 一次完成或分步检查

全部执行用 `./ds1214.sh up "$WORK"`。分步操作与之共用实现。以下第 6、8 步提供额外检查。

| 顺序 | 命令 | 完成标志 |
|---|---|---|
| 1 | `./ds1214.sh sources "$WORK"` | 逐一校验 7 个归档，将两份补丁以零模糊匹配应用到固定提交 |
| 2 | `./ds1214.sh install "$WORK"` | 私有 venv、按哈希安装依赖、本地可编辑安装 FlashInfer 和两个 Flare 工程 |
| 3 | `./ds1214.sh build "$WORK"` | 本地编译 10 个 cubin、4 个辅助共享库和 Rust 扩展，检查 CLI 及模块导入 |
| 4 | `./ds1214.sh test "$WORK"` | Rust RAM / SSD 读取测试和 Python 非连续分片测试 |
| 5 | `./ds1214.sh download "$WORK"` | L15、可选 DUO、83 个量化输入、41 个官方输入检查通过 |
| 6 | `./ds1214.sh verify "$WORK"` | 可选强校验。顺序读取模型输入并验证 LFS SHA-256 和小文件 Git blob，可能耗时较长 |
| 7 | `./ds1214.sh prepare "$WORK"` | 3921 个主索引张量、4 个外部平面、160 个主专家包、12 个草稿包 |
| 8 | `./ds1214.sh plan "$WORK"` | 只读取已组装权重，用模拟硬件验证 CLI 计划。不会分配 GPU，也不能证明显存够用 |
| 9 | `./ds1214.sh check "$WORK"` | 实卡检查显存规格、双向 P2P、L15 投影误差。需空闲 GPU |
| 10 | `./ds1214.sh serve "$WORK"` | 先自动执行 check，再捕获计算图并前台监听本机 8099 |

`install` 自动执行 sources，`build` 会复核来源标记。`JOBS=4` 可降低 Rust 构建并发。`--no-compile` 属于 Ignition 的 forward 编译选项，仍须构建 cubin、Rust 扩展和运行时 JIT 组件。构建依赖、Hugging Face 和 GitHub 公共下载均需可用网络。若模型需要授权，只在本机使用 Hugging Face 官方登录工具，切勿把凭据写进脚本或 issue。

<a id="local-inputs"></a>
### 已有权重的特殊情况

两套源输入齐全时，按[首页的本地部署步骤](../README.md)执行。`assets` 只准备 L15 和可选 DUO。`prepare` 按两份清单核对路径、文件大小和小文件内容，不会下载缺失的大权重。对来源不确定的本地副本，先在 `assets` 之后执行 `./ds1214.sh verify "$WORK"` 校验全部输入。

**只下载了一套，或官方权重在另一块盘。** 可用下面的命令替代首页 B 中的两条 `ln` 和 `install`。在仓库根目录运行，先按首页导出 `WORK`、`TRELLIS_DIR`、`BASE_DIR`。没有下载的那一套将对应变量设为空，例如 `export BASE_DIR=""`。使用全新工作目录。脚本只对空变量对应的仓库发起模型下载。若已有目录不完整，会报告缺少的路径。不会向已有模型目录写入文件。

```bash
./ds1214.sh install "$WORK" &&
"$WORK/venv/bin/python" - <<'PY_LOCAL'
import json, os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download

work = Path(os.environ["WORK"]).resolve(strict=True)
for var, folder, manifest, repo in [
    ("TRELLIS_DIR", "trellis", "manifest", "local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE"),
    ("BASE_DIR", "base", "official", "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
]:
    src = os.environ[var]
    dest = work / folder
    if dest.exists() or dest.is_symlink():
        raise SystemExit(f"Use a fresh directory, found {dest}")
    meta = json.loads(Path(f"scripts/{manifest}.json").read_text())
    names = [item["rfilename"] for item in meta["siblings"]]
    if not src:
        snapshot_download(repo, revision=meta["sha"], allow_patterns=names,
                          local_dir=dest, max_workers=3)
        continue
    root = Path(src).resolve(strict=True)
    for name in names:
        if not (root / name).is_file():
            raise SystemExit(f"Missing input: {root / name}")
    if folder == "trellis":
        dest.symlink_to(root, target_is_directory=True)
        continue
    dest.mkdir()
    for name in sorted({Path(n).parts[0] for n in names}):
        source = (root / name).resolve(strict=True)
        target = dest / name
        if name.startswith(("model-00047-", "model-00048-")):
            if source.stat().st_dev != work.stat().st_dev:
                print("Copying to work volume:", name, flush=True)
                shutil.copyfile(source, target)
                continue
        target.symlink_to(source, target_is_directory=source.is_dir())
PY_LOCAL
```

执行成功后从首页 B 的 `./ds1214.sh build "$WORK"` 继续，依次执行 `test`、`assets`、`prepare`、`plan` 和 `serve`。不要再执行 `up` 或 `download`，它们会调用两套权重的下载逻辑。

- 上例仅在跨文件系统时复制官方第 47、48 片，两片合计约 189.13 GiB。两个大文件都在工作盘上时只建链接。若同盘仍因权限或文件系统限制无法创建硬链接，换用归本人所有且支持硬链接的本地文件副本。
- `WORK` 下的 `base`、`trellis`、`clean` 都可能引用原文件。不要移动、覆盖或清理源目录。替换模型版本需要新工作目录。
- 磁盘模式应把实际承载大表的文件放在支持直接 I/O 的本地 NVMe。启动时观察 `ENGRAM_DISK_READY`。首次 `prepare` 的顺序摘要读取与推理时的按需读取是两个独立阶段。

## 4. 从原权重生成本地布局

1. [量化清单](../scripts/manifest.json) 固定到包含 `trellismx_tp2` 的源提交。下载 40 层 × 2 个源 rank 的路由专家、索引、非专家权重和 QAD 替换文件。其他平台预编译的 Core 无法作为这些输入。
2. [官方清单](../scripts/official.json) 只取官方 48 份权重中的 1、2、43、44、45、46、47、48，以及配置、分词、视觉和编码所需文件。不要拼接另一版本的 1214 或自行替换模型配置。
3. [assemble.py](../scripts/assemble.py) 按张量名应用 9 项替换，重新计算布局和偏移。第 43 片重建，47、48 片分别抽出 4 个投影张量，完整文件以硬链接留作 Engram 数据源。主索引从 3925 项变为 3921 项，4 个大表平面单独走行索引。保留 `base`、`trellis` 及 `clean`，目录之间存在链接。
4. [pack.py](../src/pack.py) 把原 TP2 的每半边 1152 个中间通道分成互补的 512 和 640，按专家位宽和累计负载调整分配。校验尺度重建结果。4 个 rank 各载入一份本地布局。`verifyshape.py` 校验 61,440 个专家切片的宽度、码率及对应关系。
5. [pack10.py](../src/pack10.py) 从第 44 至 46 片取草稿层，每层 128 个专家，分成四个 rank。`DBITS=1` 只描述该草稿编码参数。主模型仍用源 TrellisMX 码率。

## 5. 首次验收和再次启动

等待四个 rank 完成 `GROW12`。核对 `ENGRAM_SPANS`、`DSPARK_REAL10`、`L15_HC_READY`。磁盘模式还应看到 `ENGRAM_DISK_READY`。任一 rank 失败都要先查首个错误，不能仅凭 HTTP 端口存在判断新实例已经接管。

```bash
python3 tests/smoke.py
python3 tests/smoke.py --lanes 1 --run
python3 tests/smoke.py --lanes 4 --run
python3 tests/smoke.py --lanes 8 --run
```

客户端默认用 `http://127.0.0.1:8099/v1`。需要远程访问时在自己的受控网关处理鉴权和限流。脚本未安装 systemd，也不会修改开机设置。

停止时在前台按 Ctrl+C，确认所有子进程释放显存。再次启动只要回到仓库，恢复 `WORK`、`CUDA_VISIBLE_DEVICES`、`DS_ENGRAM` 和 `DS_DUO` 环境变量，然后运行 `./ds1214.sh serve "$WORK"`。重启会重新准备运行期资源及捕获图，磁盘上的重排文件可以复用。
