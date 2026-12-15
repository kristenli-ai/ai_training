import torch
import torch.nn as nn

y_true = torch.tensor([3.0, -0.5, 2.0, 7.0])
y_pred = torch.tensor([2.5, 0.0, 2.0, 8.0])

# 确保形状一致，避免广播 bug
assert y_pred.shape == y_true.shape

#MSE（均方误差）
mse_loss = nn.MSELoss()(y_pred, y_true)
print(f"MSE: {mse_loss.item():.4f}")

#RMSE（均方根误差）
rmse = torch.sqrt(mse_loss)
print(f"RMSE: {rmse.item():.4f}")

#MAE（平均绝对误差）
mae_loss = nn.L1Loss()(y_pred, y_true)
print(f"MAE: {mae_loss.item():.4f}")

#R²（决定系数）
ss_res = torch.sum((y_true - y_pred) ** 2)
ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2)
r2 = 1 - ss_res / ss_tot
print(f"R²: {r2.item():.4f}")
