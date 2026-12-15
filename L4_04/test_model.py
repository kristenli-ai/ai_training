import torch
from torch import nn
from peft import LoraConfig, get_peft_model, PeftModel
import time


print(torch.cuda.device_count())
print(torch.cuda.is_available())
#训练数据随机生成
x_train = torch.randn((1, 512)).cuda()
y_train = torch.randn((1, 1)).cuda()

#模型建立
net = nn.Sequential(
    nn.Linear(512, 512, bias=False),
    nn.Linear(512, 512, bias=False),
    nn.Linear(512, 1, bias=False)
)
lora_net = nn.Sequential(
    nn.Linear(512, 512, bias=False),
    nn.Linear(512, 512, bias=False),
    nn.Linear(512, 1, bias=False)
)

for param in lora_net.parameters():
    param.requires_grad = False

#Lora参数设置及模型生成，使用peft库
config = LoraConfig(target_modules=["0", "1"], r=2)
model = get_peft_model(lora_net, config)

net = net.cuda()
model = model.cuda()
print(net)
print(model)# 加了lora的网络
criterion = torch.nn.MSELoss(reduction='mean')            # 定义损失函数，采用均方误差
optimizer_base = torch.optim.Adam(net.parameters(), lr=0.3)  # 定义优化器，采用Adam
optimizer_lora = torch.optim.Adam(model.parameters(), lr=0.3)  # 定义优化器，采用Adam


# 防止缓存问题
for i in range(10000):
    y_pre = net(x_train)            # 前向传播

# base 前向计算时间
time1 = time.time()
for i in range(10000):
    y_pre = net(x_train)            # 前向传播
print("base 前向计算时间: ", time.time() - time1)

# lora 前向计算时间
time1 = time.time()
for i in range(10000):
    y_pre = model(x_train)            # 前向传播
print("lora 前向计算时间", time.time() - time1)

# base 反向传播时间
time1 = time.time()
for i in range(10000):
    y_pre = net(x_train)            # 前向传播
    loss = criterion(y_pre, y_train)  # 计算损失
    optimizer_base.zero_grad()             # 梯度清零
    loss.backward()                   # 反向传播
    optimizer_base.step()                  # 使用优化器更新梯度
print("base 反向计算时间", time.time() - time1)

# lora 反向传播时间
time1 = time.time()
for i in range(10000):
    y_pre = model(x_train)            # 前向传播
    loss = criterion(y_pre, y_train)  # 计算损失
    optimizer_lora.zero_grad()             # 梯度清零
    loss.backward()                   # 反向传播
    optimizer_lora.step()                  # 使用优化器更新梯度
print("lora 反向计算时间", time.time() - time1)