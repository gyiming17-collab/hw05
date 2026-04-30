# 人工智能通识课 - CNN手写数字识别实验

本项目是人工智能通识课的卷积神经网络（CNN）作业实现，包含从简单CNN到经典LeNet-5网络的完整训练代码、调试指南和实验报告。

---

## 项目结构
hw05/
├── README.md                    # 项目说明文档
├── requirements.txt             # Python依赖配置
├── simple_cnn.py               # 极简2层CNN示例代码
├── train_lenet.py              # LeNet-5完整训练代码
├── debug_notes.md              # CNN训练调试记录
├── report.md                   # 实验报告
├── data/                       # MNIST数据集（自动下载）
└── checkpoints/                # 模型检查点（自动生成）

---

## 快速开始
### 1. 环境配置
# 进入项目目录
cd D:\study\2025.9\作业\研一下\人工智能通识课\hw05

# 安装依赖
pip install -r requirements.txt

### 2. 运行简单CNN示例
python simple_cnn.py

### 3. 运行LeNet-5完整训练
python train_lenet.py

---

## 预期结果
### simple_cnn.py
- 训练时间：约30秒（GPU）/ 2分钟（CPU）
- 测试准确率：约 98.5% - 99.0%

### train_lenet.py
- 训练时间：约1.5分钟（GPU）/ 8分钟（CPU）
- 测试准确率：约 99.0% - 99.3%

---

## 自定义调参
### 修改超参数
编辑 train_lenet.py 中的配置：
BATCH_SIZE = 128           # 批次大小
LEARNING_RATE = 0.001      # 学习率
NUM_EPOCHS = 20            # 训练轮数

### 添加正则化
# 添加Dropout
self.dropout = nn.Dropout(p=0.5)

# 在优化器中添加权重衰减
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)

---

## 常见问题排查
### 1. CUDA out of memory
解决方案：减小 BATCH_SIZE（如从128改为64或32）

### 2. 训练准确率不提升
- 检查学习率是否过大或过小
- 确认数据预处理正确
- 参考 debug_notes.md 中的详细调试指南

### 3. 导入错误
解决方案：确保已激活正确的虚拟环境，并重新安装依赖

---

## 文件说明
| 文件名 | 说明 |
|--------|------|
| requirements.txt | Python依赖包列表 |
| simple_cnn.py | 入门级CNN实现 |
| train_lenet.py | 工业级完整训练代码 |
| debug_notes.md | CNN训练常见问题及解决方案 |
| report.md | 完整的实验报告模板 |
| README.md | 项目使用说明 |

---

## 学习建议
### 初学者路线
1. 先运行 simple_cnn.py - 理解CNN的基本结构
2. 阅读 debug_notes.md - 了解可能遇到的问题
3. 运行 train_lenet.py - 学习完整的训练流程
4. 参考 report.md - 学习如何撰写实验报告

---

## 作业提交要求
1. 代码文件：确保所有Python代码可以正常运行
2. 运行结果：保存训练曲线和测试准确率截图
3. 实验报告：根据 report.md 模板撰写完整的实验报告
4. 调试记录：记录自己在实验中遇到的问题及解决方法

---

## 许可证
本项目仅供学习交流使用，MIT License.