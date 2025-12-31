import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import h5py
import os

# Import the EEGNet model from your existing script
from EEGNet import EEGNet


# 真实EEG数据集类（替换模拟数据）
class EEGDataset(Dataset):
    def __init__(self, data_root='预处理结果', subjects=None, train=True, train_ratio=0.8):
        """
        :param data_root: 预处理结果文件夹路径
        :param subjects: 被试列表，如果为None则加载所有被试
        :param train: 是否训练集
        :param train_ratio: 训练集比例
        """
        self.data = []
        self.labels = []

        # 如果未指定被试，加载所有9个被试
        if subjects is None:
            subjects = [f'A0{i}' for i in range(1, 10)]  # A01到A09

        for subject in subjects:
            mat_file = os.path.join(data_root, f'{subject}_preprocessed_final.mat')
            if os.path.exists(mat_file):
                # 使用h5py读取v7.3格式的mat文件
                with h5py.File(mat_file, 'r') as f:
                    # 获取数据
                    epoch_data = np.array(f['epoch_data'])
                    imag_labels = np.array(f['imag_labels'])

                    # HDF5存储是转置的，需要调整形状
                    if epoch_data.shape[0] == 22:  # 如果第一个维度是通道数
                        epoch_data = epoch_data.transpose(2, 1, 0)  # [trials, timepoints, channels]

                    subject_data = torch.tensor(epoch_data, dtype=torch.float32)
                    subject_labels = torch.tensor(imag_labels.squeeze(), dtype=torch.long) - 1  # 标签转为0-3

                    # 分割训练集和测试集
                    n_trials = len(subject_data)
                    split_idx = int(n_trials * train_ratio)

                    if train:
                        self.data.append(subject_data[:split_idx])
                        self.labels.append(subject_labels[:split_idx])
                    else:
                        self.data.append(subject_data[split_idx:])
                        self.labels.append(subject_labels[split_idx:])

                print(f"已加载 {subject}: {n_trials} 个试次")
            else:
                print(f"警告: 文件 {mat_file} 不存在")

        # 合并所有被试的数据
        if self.data:
            self.data = torch.cat(self.data, dim=0)
            self.labels = torch.cat(self.labels, dim=0)
        else:
            raise FileNotFoundError("未找到任何预处理数据文件")

        print(f"数据集加载完成: {len(self.data)} 个试次")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


# Training function (保持原样)
def train(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss, correct = 0, 0
    for data, labels in dataloader:
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(data)  # Shape: (batch_size, num_classes)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
    return total_loss / len(dataloader), correct / len(dataloader.dataset)


# Evaluation function (保持原样)
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct = 0, 0
    with torch.no_grad():
        for data, labels in dataloader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
    return total_loss / len(dataloader), correct / len(dataloader.dataset)


if __name__ == "__main__":
    # Hyperparameters (修改为预处理数据的真实参数)
    num_epochs = 10
    batch_size = 32
    learning_rate = 0.001
    num_classes = 4
    num_timesteps = 1250  # 修改：预处理后时间点数
    num_channels = 22  # 修改：预处理后通道数

    # Device setup (保持原样)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize EEGNet model (修改参数以适配预处理数据)
    model = EEGNet(
        num_temporal_filts=64,
        num_spatial_filts=4,
        num_chans=num_channels,
        window_length=num_timesteps,
        avgpool_factor=8,  # 修改：适配1250时间点
        num_classes=num_classes
    )
    model.to(device)

    # Load data (替换为真实数据)
    print("加载训练集...")
    train_dataset = EEGDataset(data_root='预处理结果', train=True, train_ratio=0.8)
    print("加载测试集...")
    test_dataset = EEGDataset(data_root='预处理结果', train=False, train_ratio=0.8)

    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Loss function & optimizer (保持原样)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop (保持原样)
    for epoch in range(num_epochs):
        train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(
            f"Epoch {epoch + 1}/{num_epochs}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")