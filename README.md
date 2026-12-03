# AdaptiveSpec

面向消费级 GPU 的自适应推测解码学习与实验项目。

## 当前状态

开发中。目前已完成 Python 环境配置和 PyTorch GPU 运算验证。
推测解码与性能评测尚未实现，暂无加速效果结论。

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
