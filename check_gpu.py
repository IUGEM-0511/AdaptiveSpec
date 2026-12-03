import torch

print("PyTorch 版本:", torch.__version__)
print("CUDA 是否可用:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("没有检测到可用的 CUDA GPU")

print("显卡:", torch.cuda.get_device_name(0))

# 张量可以理解为多维数组。这里创建一个 2 行 3 列的张量。
x = torch.tensor(
    [[1.0, 2.0, 3.0],
     [4.0, 5.0, 6.0]],
    device="cuda",
)

# x.T 将行列交换：形状从 (2, 3) 变成 (3, 2)。
# @ 表示矩阵乘法，因此结果形状为 (2, 2)。
y = x @ x.T
torch.cuda.synchronize()

print("x 所在设备:", x.device)
print("x 的形状:", x.shape)
print("矩阵乘法结果:")
print(y.cpu())