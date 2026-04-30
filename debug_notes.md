# CNN训练调试记录

## 目录
1. 维度不匹配问题
2. 梯度消失/爆炸问题
3. 过拟合问题
4. 欠拟合问题
5. 学习率选择问题
6. 数据加载与预处理问题

---

## 1. 维度不匹配问题
### 问题现象
RuntimeError: Given groups=1, weight of size [32, 16, 3, 3], expected input[128, 32, 14, 14] to have 16 channels, but got 32 channels instead

### 问题原因
卷积层输入通道数与上一层输出通道数不匹配。

### 解决方案
# 正确写法：手动计算维度
# Input: 1x28x28
# Conv1(1→16, 3x3, pad=1): 16x28x28
# MaxPool2d(2): 16x14x14
# Conv2(16→32, 3x3, pad=1): 32x14x14
# MaxPool2d(2): 32x7x7
# Flatten: 32*7*7 = 1568
self.fc = nn.Linear(1568, 10)

# 调试技巧：在forward函数中打印各层输出的shape
def forward(self, x):
    x = self.pool2(self.relu2(self.conv2(x)))
    print(f"Before flatten shape: {x.shape}")
    x = x.view(x.size(0), -1)
    print(f"After flatten shape: {x.shape}")
    return self.fc(x)

---

## 2. 梯度消失/爆炸问题
### 问题现象
- 损失函数几乎不下降
- 梯度值接近0（梯度消失）或非常大（梯度爆炸）

### 解决方案
#### 2.1 权重初始化
# 使用He初始化（适用于ReLU）
nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
if m.bias is not None:
    nn.init.constant_(m.bias, 0)

#### 2.2 使用Batch Normalization
# 在卷积层后添加BN层
self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
self.bn1 = nn.BatchNorm2d(16)
self.relu1 = nn.ReLU()

# forward中使用
out = self.relu1(self.bn1(self.conv1(x)))

#### 2.3 梯度裁剪
# 在反向传播后、优化器更新前
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()

---

## 3. 过拟合问题
### 问题现象
- 训练准确率很高（如99%），但测试准确率低
- 训练损失持续下降，验证损失先降后升

### 解决方案
#### 3.1 数据增强
transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

#### 3.2 Dropout正则化
# 在全连接层前添加Dropout
self.dropout = nn.Dropout(p=0.5)

def forward(self, x):
    x = x.view(x.size(0), -1)
    x = self.dropout(x)
    x = self.fc(x)
    return x

#### 3.3 权重衰减
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)

#### 3.4 早停
best_val_loss = float('inf')
patience = 5
counter = 0

for epoch in range(num_epochs):
    train(...)
    val_loss = validate(...)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        counter += 1
        if counter >= patience:
            print("早停！验证损失不再下降")
            break

---

## 4. 欠拟合问题
### 问题现象
- 训练准确率和测试准确率都很低
- 训练损失下降缓慢或停滞

### 解决方案
#### 4.1 增加模型容量
# 增加通道数或网络深度
self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

#### 4.2 减少正则化强度
# 调整到合适强度
nn.Dropout(p=0.3)
weight_decay=1e-5

---

## 5. 学习率选择问题
### 学习率调度策略
# 1. 步长衰减
scheduler = StepLR(optimizer, step_size=7, gamma=0.1)

# 2. 余弦退火
scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

# 3. 验证集自适应调整
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)

---

## 6. 数据加载与预处理问题
### 6.1 数据标准化
# 使用数据集统计量标准化
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

### 6.2 训练/测试模式切换
def train():
    model.train()  # 训练模式
    ...

def test():
    model.eval()  # 测试模式
    with torch.no_grad():
        ...