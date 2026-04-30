"""
LeNet-5完整训练代码
实现经典的LeNet-5网络结构，包含完整的训练、验证、测试、模型保存和结果可视化
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


# ==================== 配置参数 ====================
class Config:
    BATCH_SIZE = 128
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 20
    VALIDATION_SPLIT = 0.1  # 10%作为验证集
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    SAVE_DIR = './checkpoints'
    RANDOM_SEED = 42


# 设置随机种子保证可复现性
torch.manual_seed(Config.RANDOM_SEED)
np.random.seed(Config.RANDOM_SEED)

# 创建保存目录
os.makedirs(Config.SAVE_DIR, exist_ok=True)


# ==================== 1. 数据预处理与加载 ====================
def get_data_loaders():
    # LeNet-5输入为32x32，需要将MNIST的28x28填充到32x32
    transform = transforms.Compose([
        transforms.Resize((32, 32)),  # 调整到32x32
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 加载完整训练集
    full_train_dataset = datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )

    # 划分训练集和验证集
    val_size = int(len(full_train_dataset) * Config.VALIDATION_SPLIT)
    train_size = len(full_train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(Config.RANDOM_SEED)
    )

    # 测试集
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=Config.BATCH_SIZE,
        shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=Config.BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=Config.BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=True
    )

    print(f"训练集大小: {train_size}")
    print(f"验证集大小: {val_size}")
    print(f"测试集大小: {len(test_dataset)}")

    return train_loader, val_loader, test_loader


# ==================== 2. LeNet-5网络结构定义 ====================
class LeNet5(nn.Module):
    """
    经典LeNet-5网络结构:
    Input(1x32x32) -> C1(6@28x28) -> S2(6@14x14) -> C3(16@10x10) -> S4(16@5x5)
    -> C5(120@1x1) -> F6(84) -> Output(10)
    """

    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()

        # 特征提取部分
        self.features = nn.Sequential(
            # C1: 卷积层 1@32x32 -> 6@28x28
            nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0),
            nn.Tanh(),  # 原始LeNet使用tanh激活函数
            # S2: 平均池化层 6@28x28 -> 6@14x14
            nn.AvgPool2d(kernel_size=2, stride=2),

            # C3: 卷积层 6@14x14 -> 16@10x10
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
            nn.Tanh(),
            # S4: 平均池化层 16@10x10 -> 16@5x5
            nn.AvgPool2d(kernel_size=2, stride=2),

            # C5: 卷积层 16@5x5 -> 120@1x1
            nn.Conv2d(16, 120, kernel_size=5, stride=1, padding=0),
            nn.Tanh()
        )

        # 分类器部分
        self.classifier = nn.Sequential(
            # F6: 全连接层 120 -> 84
            nn.Linear(120, 84),
            nn.Tanh(),
            # Output: 输出层 84 -> 10
            nn.Linear(84, num_classes)
        )

    def forward(self, x):
        # 特征提取
        x = self.features(x)
        # 展平
        x = x.view(x.size(0), -1)
        # 分类
        x = self.classifier(x)
        return x

    def get_activations(self, x, layer_name):
        """获取中间层激活值，用于可视化"""
        activations = {}
        for name, layer in self.features.named_children():
            x = layer(x)
            if name == layer_name:
                return x
        return None


# ==================== 3. 训练函数 ====================
def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    for data, target in pbar:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


# ==================== 4. 验证/测试函数 ====================
def validate(model, val_loader, criterion, device, epoch, phase='Val'):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [{phase}]')
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            output = model(data)
            loss = criterion(output, target)

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc, all_preds, all_labels


# ==================== 5. 可视化函数 ====================
def plot_training_curves(train_losses, train_accs, val_losses, val_accs):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Loss曲线
    axes[0].plot(train_losses, 'b-', linewidth=2, label='Training Loss')
    axes[0].plot(val_losses, 'r-', linewidth=2, label='Validation Loss')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Accuracy曲线
    axes[1].plot(train_accs, 'b-', linewidth=2, label='Training Accuracy')
    axes[1].plot(val_accs, 'r-', linewidth=2, label='Validation Accuracy')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{Config.SAVE_DIR}/training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{Config.SAVE_DIR}/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()


def visualize_feature_maps(model, test_loader, device):
    """可视化卷积层特征图"""
    model.eval()
    data, _ = next(iter(test_loader))
    data = data[:1].to(device)  # 取第一张图

    # 获取各层激活值
    with torch.no_grad():
        # C1层特征图
        c1_activations = model.get_activations(data, '0')  # 第一个卷积层

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, ax in enumerate(axes.flat):
        if i < 6:
            ax.imshow(c1_activations[0, i].cpu().numpy(), cmap='gray')
            ax.set_title(f'Feature Map {i + 1}', fontsize=10)
            ax.axis('off')

    plt.suptitle('C1 Layer Feature Maps Visualization', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{Config.SAVE_DIR}/feature_maps.png', dpi=300, bbox_inches='tight')
    plt.close()


# ==================== 6. 主函数 ====================
def main():
    print("=" * 60)
    print("LeNet-5 训练开始")
    print(f"使用设备: {Config.DEVICE}")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    train_loader, val_loader, test_loader = get_data_loaders()

    # 2. 初始化模型
    print("\n[2/5] 初始化模型...")
    model = LeNet5().to(Config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = StepLR(optimizer, step_size=7, gamma=0.1)  # 学习率衰减

    print("\n网络结构:")
    print(model)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 3. 训练循环
    print("\n[3/5] 开始训练...")
    best_val_acc = 0.0
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []

    for epoch in range(1, Config.NUM_EPOCHS + 1):
        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch}/{Config.NUM_EPOCHS}")
        print(f"学习率: {optimizer.param_groups[0]['lr']:.6f}")
        print('=' * 50)

        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, Config.DEVICE, epoch
        )

        # 验证
        val_loss, val_acc, _, _ = validate(
            model, val_loader, criterion, Config.DEVICE, epoch, phase='Val'
        )

        # 学习率调整
        scheduler.step()

        # 记录历史
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, f'{Config.SAVE_DIR}/best_model.pth')
            print(f"✓ 保存最佳模型 (验证准确率: {val_acc:.2f}%)")

        # 保存最新检查点
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_losses': train_losses,
            'train_accs': train_accs,
            'val_losses': val_losses,
            'val_accs': val_accs,
        }, f'{Config.SAVE_DIR}/latest_checkpoint.pth')

    # 4. 测试最佳模型
    print("\n[4/5] 测试最佳模型...")
    checkpoint = torch.load(f'{Config.SAVE_DIR}/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_acc, test_preds, test_labels = validate(
        model, test_loader, criterion, Config.DEVICE,
        checkpoint['epoch'], phase='Test'
    )

    print(f"\n最终测试结果:")
    print(f"测试损失: {test_loss:.4f}")
    print(f"测试准确率: {test_acc:.2f}%")
    print(f"\n分类报告:")
    print(classification_report(test_labels, test_preds, digits=4))

    # 5. 结果可视化
    print("\n[5/5] 生成可视化结果...")
    plot_training_curves(train_losses, train_accs, val_losses, val_accs)
    plot_confusion_matrix(test_labels, test_preds, classes=[str(i) for i in range(10)])
    visualize_feature_maps(model, test_loader, Config.DEVICE)

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print(f"最终测试准确率: {test_acc:.2f}%")
    print(f"结果已保存到: {Config.SAVE_DIR}/")
    print("=" * 60)


if __name__ == '__main__':
    main()