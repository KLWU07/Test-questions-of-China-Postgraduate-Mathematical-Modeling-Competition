# task234.py
# -*- coding: utf-8 -*-
"""
2025国赛E题 - 任务2-3-4
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# ==================== 配置 ====================
FEATURE_ROOT = "./e_task1_features"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 加载数据 ====================
print("正在加载特征...")
X_source = np.load(os.path.join(FEATURE_ROOT, "source_features_20d.npy"))
y_source_raw = np.load(os.path.join(FEATURE_ROOT, "source_labels.npy"))
X_target = np.load(os.path.join(FEATURE_ROOT, "target_features_20d.npy"))
target_names = np.load(os.path.join(FEATURE_ROOT, "target_names.npy"), allow_pickle=True).tolist()  # 转list更保险

# 外圈标签合并
y_source = y_source_raw.copy()
y_source[(y_source == 30) | (y_source == 31) | (y_source == 32)] = 3
print(f"标签分布: {Counter(y_source)}")

# 标准化
scaler = StandardScaler()
X_source_scaled = scaler.fit_transform(X_source)
X_target_scaled = scaler.transform(X_target)

# ==================== 任务2：源域CNN ====================
class SourceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 4)
        )
    def forward(self, x): return self.net(x.unsqueeze(1))

def train_source():
    X_tr, X_te, y_tr, y_te = train_test_split(X_source_scaled, y_source, test_size=0.2, stratify=y_source, random_state=42)
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)), batch_size=128, shuffle=True)

    model = SourceCNN().to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=0.001)

    print("\n【任务2】训练源域CNN（300轮）...")
    for epoch in range(300):    #300轮
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.FloatTensor(X_te).to(device)).cpu().argmax(1).numpy()
    acc = accuracy_score(y_te, pred)
    print(f"源域准确率: {acc*100:.3f}%")

    cm = confusion_matrix(y_te, pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['正常','内圈','滚动体','外圈'],
                yticklabels=['正常','内圈','滚动体','外圈'])
    plt.title('源域混淆矩阵')
    plt.savefig("task2_confusion.png", dpi=300, bbox_inches='tight')
    plt.close()
    return model

source_model = train_source()

# ==================== 任务3：DANN ====================
class ReverseLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha): ctx.alpha = alpha; return x
    @staticmethod
    def backward(ctx, grad_output): return grad_output.neg() * ctx.alpha, None

class DANN(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.feature = nn.Sequential(*list(base.net.children())[:-1])
        self.classifier = list(base.net.children())[-1]
        self.domain = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x, alpha=0):
        x = x.unsqueeze(1)
        f = self.feature(x).view(x.size(0), -1)
        rev_f = ReverseLayer.apply(f, alpha)
        return self.classifier(f), self.domain(rev_f)

def train_dann():
    model = DANN(source_model).to(device)
    opt = optim.Adam(model.parameters(), lr=5e-4)
    c_loss = nn.CrossEntropyLoss()
    d_loss = nn.BCEWithLogitsLoss()

    src_loader = DataLoader(TensorDataset(torch.FloatTensor(X_source_scaled), torch.LongTensor(y_source)),
                            batch_size=128, shuffle=True)

    print("\n【任务3】DANN训练中（150轮）...")
    for epoch in range(150):    # 150轮
        model.train()
        epoch_loss = 0
        for xs, ys in src_loader:  # 正确解包！
            xs, ys = xs.to(device), ys.to(device)
            idx_t = np.random.choice(len(X_target_scaled), xs.size(0))
            xt = torch.FloatTensor(X_target_scaled[idx_t]).to(device)

            alpha = 2 / (1 + np.exp(-10 * epoch / 150)) - 1
            x_all = torch.cat([xs, xt])
            cout, dout = model(x_all, alpha)

            loss_c = c_loss(cout[:len(xs)], ys)
            loss_d = d_loss(dout.squeeze(), torch.cat([torch.zeros(len(xs)), torch.ones(len(xt))]).to(device))
            loss = loss_c + loss_d
            epoch_loss += loss.item()

            opt.zero_grad()
            loss.backward()
            opt.step()

        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1}/150, AvgLoss: {epoch_loss/len(src_loader):.4f}")

    # 目标域预测 + 投票
    model.eval()
    with torch.no_grad():
        seg_pred = model(torch.FloatTensor(X_target_scaled).to(device), 0)[0].cpu().argmax(1).numpy()

    print("\n【任务3】目标域16文件最终诊断结果（多数投票）")
    file_to_preds = {}
    for name, pred in zip(target_names, seg_pred):
        if name not in file_to_preds:
            file_to_preds[name] = []
        file_to_preds[name].append(pred)

    label_map = ['正常(N)', '内圈故障(IR)', '滚动体故障(B)', '外圈故障(OR)']
    for i in range(16):
        filename = f"{chr(65+i)}.mat"
        if filename not in file_to_preds or not file_to_preds[filename]:
            print(f"{filename} → 无数据，跳过")
            continue
        votes = Counter(file_to_preds[filename])
        final_label = votes.most_common(1)[0][0]  # 这里必须是[0]
        print(f"{filename} → {label_map[final_label]} (共{len(file_to_preds[filename])}段)")

    # t-SNE
    with torch.no_grad():
        sf = model.feature(torch.FloatTensor(X_source_scaled[:1500]).unsqueeze(1).to(device)).cpu().view(-1,128).numpy()
        tf = model.feature(torch.FloatTensor(X_target_scaled).unsqueeze(1).to(device)).cpu().view(-1,128).numpy()
    tsne = TSNE(2, random_state=42).fit_transform(np.vstack([sf, tf]))
    plt.figure(figsize=(8,6))
    plt.scatter(tsne[:1500,0], tsne[:1500,1], c=y_source[:1500], cmap='Set1', s=8, alpha=0.7, label='源域')
    plt.scatter(tsne[1500:,0], tsne[1500:,1], c=seg_pred, cmap='Set1', marker='^', s=50, edgecolor='k', label='目标域')
    plt.legend()
    plt.title('DANN迁移后t-SNE分布')
    plt.savefig("task3_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()

    return model

dann_model = train_dann()

print("\n全部完成！了！")
print("所有图+16个最终标签已结束！")