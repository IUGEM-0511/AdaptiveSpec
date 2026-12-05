# AdaptiveSpec

面向消费级 GPU 的自适应推测解码学习与实验项目。

## 当前状态

开发中。目前已完成 GPU 验证，并使用 Transformers 的 generate 接口，
在 GPU 上运行 Qwen2.5-0.5B-Instruct，实现贪心文本生成。
推测解码和性能评测尚未实现，暂无加速效果结论。

## 项目目标

- 实现普通自回归生成基线。
- 实现固定起草长度的推测解码。
- 验证贪心解码输出与基线一致。
- 探索根据接受率和耗时调整起草长度的策略。
- 报告速度、显存占用、适用条件与失败案例。

动态起草已有相关研究。本项目将明确记录参考实现与自己的改动。

## 已验证环境

- Windows
- Python 3.13
- NVIDIA GeForce RTX 5060 Laptop GPU，8GB 显存
- NVIDIA 驱动 592.15
- PyTorch 2.11.0+cu128

依赖的具体版本见 requirements.txt。

## 安装与运行

以下命令在 Windows PowerShell 中运行：

```powershell
git clone https://github.com/IUGEM-0511/AdaptiveSpec.git
cd AdaptiveSpec
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_gpu.py
```

GPU 检查应显示 CUDA 可用，并输出矩阵乘法结果：

```text
tensor([[14., 32.],
        [32., 77.]])
```

## 开发进度

- [x] 配置 Python 虚拟环境
- [x] 验证 PyTorch GPU 运算
- [ ] 实现普通生成基线
- [ ] 实现固定长度推测解码
- [ ] 实现自适应策略
- [ ] 完成性能对比与消融实验

## 文件说明

- check_gpu.py：GPU 可用性与矩阵计算检查
- requirements.txt：当前环境依赖版本
- .gitignore：忽略虚拟环境、模型权重和本地敏感配置

## 文本生成示例

运行：

```powershell
.\.venv\Scripts\python.exe generate.py
```

首次运行需要从 Hugging Face 下载模型。
模型文件缓存于 `.cache/huggingface`，不提交到 Git。

当前配置：

- 模型：Qwen/Qwen2.5-0.5B-Instruct
- 精度：FP16
- 设备：CUDA GPU
- 解码方式：贪心解码
- 最大新增 token 数：128

### 兼容性记录

本机环境曾在加载 Liger Hub 内核时出现缺少 Triton 的错误。
模型加载时设置 `use_kernels=False`，使用标准 PyTorch 运算。

已验证能够生成中文回答；尚未进行正式性能评测。

模型来源：https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

## 分词与手写贪心解码

运行分词观察程序：

    .\.venv\Scripts\python.exe inspect_tokens.py

运行手写贪心解码及对照验证：

    .\.venv\Scripts\python.exe greedy_decode.py

手写循环每一步选取最后一个位置 logits 最大的 token，
将其追加到输入，遇到结束标记或达到生成上限时停止。

当前已在一条中文提示上，与 generate() 的完整 token 序列对比通过。
这只是初步验证，尚未覆盖多种输入。

对照时显式关闭重复惩罚，统一生成参数。
曾发现模型默认的重复惩罚导致两条生成路径输出不同。

此实现关闭 KV 缓存，每一步重新计算完整序列，
用于学习与正确性检查，不作为性能评测中的高性能基线。

## KV 缓存

已实现使用 DynamicCache 的手写贪心生成：
第一轮处理完整提示，后续每轮只处理新 token，
同时保留覆盖完整历史的 attention_mask。

当前在一条中文提示上，缓存版、无缓存版和 generate()
的完整 token 序列一致。尚未完成多输入验证和正式性能评测。

缓存接口使用 cache，避免使用已弃用的 past_key_values 参数。

## 多输入正确性验证

运行：

```powershell
.\.venv\Scripts\python.exe validate_decoding.py
```

当前测试包含中文、英文、代码、算术和较长上下文，共 5 条输入。

在当前记录的环境中：
- 手写缓存版与无缓存版：5/5 完整 token 序列一致。
- 手写缓存版与开启缓存的 generate()：5/5 完整 token 序列一致。

环境版本、输入内容和结果保存在：
`results/decoding_validation.json`

这些测试验证生成实现的一致性，不评估回答质量，也不保证所有输入都一致。

## 初步生成性能评测

运行：

    .\.venv\Scripts\python.exe benchmark_decoding.py

实验设置：
- RTX 5060 Laptop GPU，FP16，batch size 1
- Qwen2.5-0.5B-Instruct
- 最大新增 token 数为 64，遇到 EOS 提前停止
- 每个测试中，每种实现预热 2 次、正式测量 6 次
- 轮换执行顺序，计时前后同步 GPU
- 计时包含提示处理与生成，不包含模型加载、分词和文本解码
- 每次输出均与 HF 缓存版进行完整 token 序列比较

下表为完整生成耗时的中位数，单位为秒：

| 输入 | 手写无缓存 | 手写缓存 | HF 缓存 |
|---|---:|---:|---:|
| 中文 | 0.979 | 0.898 | 0.899 |
| 英文 | 1.174 | 1.071 | 1.077 |
| 代码 | 2.248 | 2.055 | 2.041 |
| 算术 | 0.105 | 0.101 | 0.103 |
| 较长上下文 | 0.667 | 0.613 | 0.611 |

初步结论：
- 手写缓存版相对无缓存版降低约 3.8%～8.8% 的生成耗时。
- 手写缓存版与 HF 缓存版表现接近，尚未证明有性能优势。
- 所有预热与正式测量的输出一致性检查均通过。
- 当前仅覆盖少量短输入，不代表长上下文或并发场景。
- 代码任务达到 64-token 上限，不代表完整回答耗时。
- 本实验展示 KV 缓存效果，不属于新的算法贡献。

环境信息和全部原始耗时见：
`results/decoding_benchmark.json`

## 固定输出长度的输入长度实验

运行：

    .\.venv\Scripts\python.exe benchmark_context_length.py

设置：
- 合成输入长度：128、256、512、1024 token
- 固定生成 64 token，关闭 EOS 提前停止
- FP16，batch size 1
- 每种实现、每种长度预热 10 次，正式测量 12 次
- 计时包含提示处理和生成，排除模型加载与分词
- 运行时接电，关闭视频播放及其他较重任务

完整生成耗时中位数：

| 输入 token 数 | 无缓存/秒 | 手写缓存/秒 | HF 缓存/秒 | 缓存相对无缓存 |
|---|---:|---:|---:|---:|
| 128 | 2.279 | 2.042 | 2.041 | 1.12x |
| 256 | 2.272 | 2.102 | 2.044 | 1.08x |
| 512 | 2.705 | 2.105 | 2.086 | 1.28x |
| 1024 | 10.005 | 2.156 | 2.180 | 4.64x |

四种输入长度下，预热与正式测量均通过输出一致性检查。

限制：
- 以上为本机单次实验中的中位数，不代表跨设备或所有任务的性能。
- 输入为重复文本构造的合成序列，不评估回答质量。
- 无缓存教学版还会重复计算所有位置的词表分数；
  加速比反映当前实现的整体差异，并非单独隔离的 KV 缓存收益。
- 手写缓存版与 HF 缓存版表现接近，未证明优于 HF。
- 本阶段属于基线复现和工程验证，不属于算法创新。

原始测量与环境信息：
`results/context_length_benchmark.json`

### 测速干扰记录

一次短输入测速期间播放了视频，三种实现随后同时明显变慢。
关闭视频后的复测未再出现同样的持续性突变。
这支持视频播放干扰测速的解释，但未确定具体资源竞争机制。

保留相关原始记录，不把受干扰实验中的异常加速比作为成果：
- `results/decoding_benchmark_video_run.json`
- `results/decoding_benchmark_no_video.json`
- `results/decoding_benchmark_recheck.json`

## 第一个贪心推测解码原型

运行：

    .\.venv\Scripts\python.exe speculative_decode.py

配置：
- 起草模型：Qwen2.5-0.5B-Instruct
- 目标模型：Qwen2.5-1.5B-Instruct
- FP16，单条输入，每轮最多起草 4 个 token
- 两个模型均关闭 KV 缓存
- 检查两个分词器的 token 编号映射一致

在当前中文提示上的结果：
- 与目标模型独立贪心生成的完整 token 序列一致。
- 最终生成 20 个 token。
- 共起草 36 个 token，接受 11 个，接受率约 30.6%。
- 目标模型前向计算次数从 20 次降至 9 次。
- 日志覆盖部分接受、零接受、全部接受并补充 token 的情况。

该版本用于理解和验证算法，尚未进行性能评测。
目标模型调用次数减少不等于实际耗时同比例下降。
目前只验证了一条提示，不代表边界条件已全部通过。

原始结果：results/speculative_first_run.json

## 推测解码边界测试

运行：

    .\.venv\Scripts\python.exe -m unittest -v test_speculative_decode

使用 CPU 上的模拟模型，直接测试项目中的 speculative_greedy 函数。
无需下载模型或使用 GPU。

当前 9 项测试全部通过：
- 零接受时仍能前进
- 部分接受后丢弃被拒绝的草稿后缀
- 全部接受后添加 bonus token
- 接受草稿中的 EOS 后停止
- 拒绝草稿中的 EOS 后继续
- 纠正 token 为 EOS 时停止
- bonus token 为 EOS 时停止
- 长度预算耗尽时不添加 bonus
- 连续拒绝时仍遵守输出长度上限

测试检查手工预期输出、目标模型逐步生成结果、
每轮接受与输出数量，以及模型调用次数。

这些测试覆盖控制逻辑，不验证真实模型的浮点数值误差或性能。

## KV 缓存裁剪验证

运行：

    .\.venv\Scripts\python.exe check_cache_crop.py

在 Transformers 5.25.1 下，crop 使用负数表示删除末尾的 token 数。

本次验证：
- 缓存长度按 27 → 30 → 27 → 29 变化。
- 裁剪后所有层保留的提示 K/V 完全不变。
- 加入替换分支后，K/V 与全新缓存的计算结果比较通过。
- 最后位置 logits 最大绝对差为 0，下一 token 编号一致。

该实验验证单模型缓存的回退与续算，
尚未验证完整的双模型推测解码缓存管理。

## 双模型 KV 缓存推测解码

运行：

    .\.venv\Scripts\python.exe speculative_decode_cached.py

实现内容：
- 起草模型与目标模型分别维护独立的 DynamicCache。
- 根据各自缓存长度，仅计算尚未缓存的 token。
- 拒绝草稿后，裁掉不应保留的缓存后缀。
- Transformers 5.25.1 使用负数 crop 参数表示删除量。

当前中文示例验证通过：
- 与目标模型独立贪心生成的完整 token 序列一致。
- 与无缓存推测解码的完整 token 序列一致。
- 逐轮接受数量与无缓存原型一致。
- 日志观察到拒绝后的缓存回退，以及全接受后的缓存长度差异。

限制：
- 目前只验证一条真实输入，尚未完成缓存版边界测试。
- 本示例在 bonus 轮结束，尚未覆盖 bonus 后下一轮补算路径。
- 尚未进行缓存版推测解码的性能评测。

原始记录：
results/speculative_cached_first_run.json

## 双模型缓存边界测试

运行全部推测解码单元测试：

    .\.venv\Scripts\python.exe -m unittest -v test_speculative_decode test_speculative_cached

当前共 14 项通过：
- 无缓存推测解码：9 项。
- 双模型缓存推测解码：5 项。

缓存版测试用 token 列表模拟缓存，直接调用实际的缓存版解码函数，
检查缓存内容、裁剪操作、下一轮输入及最终输出。

覆盖：
- 部分拒绝后的双缓存清理。
- 零接受后补算纠正 token。
- 全接受并添加 bonus 后，小模型补算两个 token。
- 接受 EOS 后保留有效缓存前缀。
- 达到长度上限时不额外输出 bonus。

模拟测试不验证真实模型的浮点数值误差或 GPU 性能。
真实 DynamicCache 的裁剪与续算另由 check_cache_crop.py 验证。

## 真实模型多输入验证

运行：

    .\.venv\Scripts\python.exe validate_speculative_cached.py

配置：
- 起草模型：Qwen2.5-0.5B-Instruct
- 目标模型：Qwen2.5-1.5B-Instruct
- FP16，batch size 1，最多生成 32 个新 token
- 五条提示，草稿长度分别为 1、2、4，共 15 组
- 参考实现：目标模型开启 KV 缓存的 HF 贪心生成
- 显式关闭重复惩罚，统一结束标记和生成上限

结果：15/15 完整 token 序列一致。

| 提示 | 长度1接受率 | 长度2接受率 | 长度4接受率 |
|---|---:|---:|---:|
| 中文 | 61.5% | 45.5% | 30.6% |
| 英文 | 50.0% | 36.4% | 34.5% |
| 代码 | 94.1% | 87.5% | 63.9% |
| 算术 | 75.0% | 57.1% | 45.5% |
| 较长上下文 | 100.0% | 92.9% | 88.2% |

观察：较长草稿可能降低接受率，同时减少目标模型验证次数。
是否降低总耗时，需要进一步测速。

限制：
- 每类只有一条提示，不代表对应任务类别的整体表现。
- 代码示例达到 32-token 上限，不代表完整回答。
- 本验证不证明所有输入均一致，也不评估回答质量。

原始 token、逐轮缓存记录和环境信息：
results/speculative_cached_validation.json

## 缓存推测解码初步性能评测

运行：

    .\.venv\Scripts\python.exe benchmark_speculative.py

设置：
- 起草模型：Qwen2.5-0.5B-Instruct
- 目标模型：Qwen2.5-1.5B-Instruct
- FP16，batch size 1，最多生成 32 个新 token
- 两个模型在所有测试期间均驻留显存
- 每种方法预热 10 次，正式测量 12 次，轮换执行顺序
- 参考方法为目标模型独立使用 HF 缓存贪心生成
- 全部预热与正式测量的输出一致性检查通过

相对参考方法的加速比，按耗时中位数计算：

| 提示 | 草稿长度1 | 草稿长度2 | 草稿长度4 |
|---|---:|---:|---:|
| 中文 | 0.82x | 0.65x | 0.49x |
| 英文 | 0.81x | 0.60x | 0.52x |
| 代码 | 1.03x | 0.98x | 0.78x |
| 算术 | 0.95x | 0.70x | 0.55x |
| 较长上下文 | 1.06x | 1.01x | 0.96x |

结论与限制：
- 当前配置下，多数推测解码组合慢于目标模型独立生成。
- 草稿长度 4 在五条提示上均未获得加速。
- 部分小幅收益的测量范围与基线重叠，尚未证明稳定优势。
- 目标验证次数减少，不等于端到端耗时减少。
- 计时包含当前实现的逐轮诊断记录构造和 Python 调度开销。
- 每类仅一条提示，不代表完整任务类别的表现。

原始测量：
results/speculative_benchmark_20261205T004805_417280Z.json

## 推测解码阶段耗时诊断

运行：

    .\.venv\Scripts\python.exe profile_speculative.py

选取 chinese 和 longer_context 两条提示，
测试草稿长度 1、2、4，每组预热 3 次、测量 3 次。

诊断在阶段边界同步 GPU，记录：
- draft：起草前向计算、token 选择和草稿拼接。
- verify：目标验证和验证结果提取。
- accept_and_cache：接受判断、结果拼接、缓存裁剪和本轮记录构造。
- other：未包含在上述阶段内的调用开销。

观察：
- 长度 4 时，起草阶段约占诊断总耗时的 75%～79%。
- 起草长度增加所增加的成本，超过了验证阶段节省的成本。
- 接受与缓存处理在本次测量中约占 0.1%～0.3%，不是优先优化对象。
- 这些阶段包含 Python 和同步开销，不能直接解释为纯 GPU 内核耗时。
- 额外同步改变执行节奏，因此诊断结果不代替正式性能评测。
- 全部输出检查通过；原有 14 项单元测试通过。

原始记录：
results/speculative_profile_20261205T010601_965037Z.json

### 起草模型最后位置 logits 优化

起草模型使用 `logits_to_keep=1`，仅对最后位置计算词表 logits。
所有待补算 token 仍参与前向计算并更新 KV 缓存。
目标模型保留多位置 logits，用于验证草稿并预测 correction/bonus token。

验证结果：
- 14 项模拟测试通过。
- 5 条提示 × 3 种草稿长度，共 15 组真实模型验证通过。
- 测速期间全部输出与目标模型独立贪心生成一致。

本次测速使用 batch size 1、最多生成 32 token、10 轮预热和
12 轮正式测量，以耗时中位数计算相对速度。

| 提示 | k=1 | k=2 | k=4 |
|---|---:|---:|---:|
| chinese | 0.85x | 0.67x | 0.50x |
| english | 0.86x | 0.62x | 0.54x |
| code | 1.05x | 0.98x | 0.78x |
| arithmetic | 0.97x | 0.70x | 0.55x |
| longer_context | 1.06x | 1.01x | 0.96x |

速度以本轮目标模型独立缓存生成为基准，大于 1 表示更快。
多数案例仍未获得加速；这些短输出实验中的小幅收益不能推广为稳定加速。
优化前后来自不同运行，尚未通过同次运行的开关对照隔离优化收益。

原始报告：
`results/speculative_benchmark_20261205T023447_908783Z.json`

## 成本控制器与缓存回退

已实现实验性成本控制器：
- 根据已观察轮次的总耗时与实际输出 token 数估计成本。
- 探测若干轮后，收益不足时停止起草。
- 回退后保留目标模型缓存，仅补算尚未缓存的 token。
- 同一请求内不重新启用起草模型。

模拟测试：33 项全部通过，覆盖成本决策、缓存清理、
bonus 后续算、EOS、长度上限及控制器接入。

真实模型强制切换验证：
- 5 条提示 × 草稿长度 1、2、4 × 切换时机 0、1、3 轮。
- 45/45 完整 token 序列与目标模型独立缓存生成一致。
- 15 组从一开始使用目标模型。
- 29 组实际执行了推测后的缓存回退。
- 1 组在执行回退步骤前结束生成，不计入实际切换覆盖。

运行验证：

    .\.venv\Scripts\python.exe validate_adaptive_forced.py

原始报告：
`results/adaptive_forced_validation_20261205T063402_127624Z.json`

本实验按指定轮数切换，仅验证正确性。
尚未完成真实成本校准，也未证明成本驱动策略能够加速。
