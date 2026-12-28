# DUO 与第 15 层投影

| 项目 | WARMIND DUO | L15 短对话修复 |
|---|---|---|
| 控制 | 启动时加载文件，请求中选强度 | 当前配方固定启用，覆盖普通和 DUO |
| 位置 | 第 4 至 36 层的注意力与共享专家 | 第 15 层完成后的完整 mHC 残差 |
| 文件 | `warmind-1214-steering.safetensors` | 从 `subspace_L15_1214.pt` 提取 `l15.f32` |
| 检查 | 模型元数据和同批交错强度 | 基向量正交性、GPU 数值对照、短问候回归 |

## 启动 DUO

[WARMIND 项目](https://github.com/jcartu/WARMIND) 的 [1214 sidecar](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar) 固定到 `5f0776ccd27039f81789e1ef899389462a1f0000`。发布前匿名下载返回过 HTTP 401。仓库没有转存该文件。有访问权时可在本地认证后运行 `DS_DUO=1 ./ds1214.sh assets "$WORK"`，也可按下文导入已合法取得的本地副本。若文件不可用，基础版仍支持八并发、投机、视觉和 L15。

文件应为 684,164 字节，SHA-256 应为 `eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f`。不要拿编辑过的整模、异构 GPU 的预编译 Core 或其他版本的方向文件替代。脚本会在下载大模型前检查该文件，显式要求 DUO 时校验失败就退出。

```bash
# 已完成基础版部署，先正常停服
export DS_DUO=1
export DS_SIDECAR="$HOME/weights/warmind-1214-steering.safetensors"
./ds1214.sh assets "$WORK"
./ds1214.sh plan "$WORK"
./ds1214.sh serve "$WORK"
```

重启后检查 `python3 tests/smoke.py --duo`。可用 `python3 tests/smoke.py --duo --run --lanes 8` 交错发送两档请求。这个检查只验证接口可调用，强度隔离需要进一步对比固定输入的首 token 分布。

```bash
curl -fsS http://127.0.0.1:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"请解释光合作用。"}],"reasoning_effort":"high","temperature":0.3,"max_tokens":2048,"core_parameters":{"steering_scale":1.0}}'
```

同一个模型名下，省略 `core_parameters` 或传 0 即使用普通档。启用 sidecar 后范围为 0 到 1，默认 0。中间值是干预强度。切回不带 sidecar 的进程用 `DS_DUO=0 ./ds1214.sh serve "$WORK"`，客户端应省略该参数。两种启动方式都可复用原来的 TP4 权重。

每层有 FP32 标量 `alpha`、BF16 方向 `direction[5120]` 和行增益 `attn_row_gain[5120]`，合计 99 个张量。运行时按请求强度调整注意力输出和共享专家的局部结果。混合批内每个 token 按所属请求取值。它会改变模型行为，不能假定不同强度的准确率或工具调用表现相同。

## 投影补丁如何工作

参考 [karminski 的固定版本](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov/tree/6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2)。仅下载 `results/fix/subspace_L15_1214.pt`，先校验 SHA-256，再在 CPU 上用 `torch.load(weights_only=True)` 读取。检查层号 15、FP32、形状 2 × 20480 和两行正交归一。序列化为 163,840 字节小端 FP32，再核验原始数据摘要。两个摘要都固定在 [assets.py](../scripts/assets.py)。

[ds_l15.py](../src/ds_l15.py) 将每个 token 的 4 条 mHC 流、每条 5120 维展平，得到行向量 h。令 B 为两行单位正交基，输出为 `h − (h Bᵀ) B`。这里的 4 来自 mHC，与四张显卡无关。第 15 层须完成 post 和归约，不能延迟到下一层再处理。投影先于后续辅助输入采集，覆盖 BOS、prefill、decode 和投机验证。每张卡对完整残差执行相同操作。

本方案保留全部专家，没有叠加旧的 22 专家屏蔽。`DS25_P15` 是验证图选择开关，与本投影无关。`steering_scale=0` 也不会关闭投影。升级配方时复核延迟归约、残差布局、辅助输入顺序和所有图形状。

`check` 在 1、20、1024 行下把 Triton 结果与 FP32 参考投影转为 BF16 后对比。要求数值有限，不同元素占比小于 0.001，最大绝对差不超过 0.032。上线后观察 `L15_HC_READY` 以及三种阶段日志，再分别回归中英文短问候、混合强度、工具调用和图片。
