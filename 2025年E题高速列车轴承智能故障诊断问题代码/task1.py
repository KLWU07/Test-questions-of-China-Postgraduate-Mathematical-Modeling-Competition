# -*- coding: utf-8 -*-
"""
2025国赛E题 - 任务1：数据分析与故障特征提取  (官方对齐版)
"""
import os
import re
import warnings
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq
from scipy.signal import welch, hilbert, find_peaks

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ========== 路径 ==========
DATA_ROOT = "数据集"
SOURCE_ROOT = os.path.join(DATA_ROOT, "源域数据集")
TARGET_ROOT = os.path.join(DATA_ROOT, "目标域数据集")
SAVE_ROOT = "./e_task1_features"
os.makedirs(SAVE_ROOT, exist_ok=True)

# ========== 轴承公式 ==========
def fault_freq_6205(rpm):
    """SKF6205 驱动端"""
    fr = rpm / 60.0
    n, d, D = 9, 0.3126, 1.537
    bpfo = fr * n / 2 * (1 - d / D)
    bpfi = fr * n / 2 * (1 + d / D)
    bsf = fr * D / (2 * d) * (1 - (d / D) ** 2)
    return bpfo, bpfi, bsf


def fault_freq_6203(rpm):
    """SKF6203 风扇端"""
    fr = rpm / 60.0
    n, d, D = 9, 0.2656, 1.122
    bpfo = fr * n / 2 * (1 - d / D)
    bpfi = fr * n / 2 * (1 + d / D)
    bsf = fr * D / (2 * d) * (1 - (d / D) ** 2)
    return bpfo, bpfi, bsf


# ========== 20 维特征 ==========
def extract_features(signal, fs=12000, rpm=1750, bearing='6205'):
    if len(signal) < 2048:
        return None
    # 时域 11
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(np.abs(signal))
    pp = np.ptp(signal)
    mean = np.mean(signal)
    std = np.std(signal, ddof=1)
    skewness = skew(signal)
    kurt = kurtosis(signal)
    crest_factor = peak / rms if rms else 0
    clearance_factor = peak / (np.mean(np.sqrt(np.abs(signal))) ** 2 + 1e-12)
    shape_factor = rms / (np.mean(np.abs(signal)) + 1e-12)
    impulse_factor = peak / (np.mean(np.abs(signal)) + 1e-12)

    # 频域 6
    freqs = rfftfreq(len(signal), 1 / fs)
    spectrum = np.abs(rfft(signal))
    freq_peak_val = np.max(spectrum)
    freq_peak_loc = freqs[np.argmax(spectrum)]
    energy = np.sum(spectrum ** 2)
    psd_norm = spectrum / spectrum.sum() + 1e-12
    entropy = -np.sum(psd_norm * np.log2(psd_norm))
    mean_freq = np.sum(freqs * spectrum) / np.sum(spectrum)
    std_freq = np.sqrt(np.sum((freqs - mean_freq) ** 2 * spectrum) / np.sum(spectrum))

    # 包络谱 3
    envelope = np.abs(hilbert(signal - mean))
    f_env, Penv = welch(envelope, fs=fs, nperseg=min(2048, len(envelope)))
    env_peak = np.max(Penv)
    env_kurt = kurtosis(Penv)
    env_energy = np.sum(Penv ** 2)

    feature = np.array([rms, peak, pp, std, skewness, kurt, crest_factor,
                        clearance_factor, shape_factor, impulse_factor,
                        mean_freq, std_freq, freq_peak_val, freq_peak_loc,
                        energy, entropy, env_peak, env_kurt, env_energy, rpm])
    return feature


# ========== RPM 解析 ==========
def parse_rpm(mat, filename):
    # 1. 文件名
    m = re.search(r'\((\d+)rpm\)', filename, re.I)
    if m:
        return int(m.group(1))
    # 2. 变量名
    for k in mat.keys():
        if 'rpm' in k.lower():
            rpm = mat[k].item() if hasattr(mat[k], 'item') else mat[k][0, 0]
            return int(rpm)
    return None


def estimate_rpm(signal, fs, bearing='6205'):
    """利用外圈特征频率反推转速（可选）"""
    envelope = np.abs(hilbert(signal - np.mean(signal)))
    f_env, Penv = welch(envelope, fs=fs, nperseg=2048)
    # 搜 3~8 阶 fr 范围
    search_mask = (f_env > 100) & (f_env < 300)
    idx = np.argmax(Penv[search_mask])
    f_peak = f_env[search_mask][idx]
    if bearing == '6205':
        bpfo,_ ,_ = fault_freq_6205(1750)   # 先假设 1750
    else:
        bpfo,_ ,_ = fault_freq_6203(1750)
    fr_est = f_peak / (bpfo / (1750/60.0))
    rpm_est = int(fr_est * 60)
    return rpm_est


# ========== 源域加载 ==========
def load_source(use_ba=False):
    X, y, info = [], [], []
    print('【1】开始递归加载源域数据...')
    for root, _, files in os.walk(SOURCE_ROOT):
        for file in files:
            if not file.endswith('.mat'): continue
            path = os.path.join(root, file)
            try:
                mat = scipy.io.loadmat(path)
            except NotImplementedError:
                print('! 跳过 v7.3 文件：', path)
                continue

            # ---- 标签 ----
            label = 0
            if 'Normal' in root or 'N_' in file:
                label = 0
            elif 'B' in root and 'B0' in file:
                label = 2
            elif 'IR' in root and 'IR0' in file:
                label = 1
            elif 'OR' in root:
                # 外圈细分
                if '@3' in file or 'Orthogonal' in root:
                    label = 30
                elif '@12' in file or 'Opposite' in root:
                    label = 32
                else:  # @6 Centered
                    label = 31

            # ---- 采样率 & 轴承型号 ----
            if '48kHz' in root:
                fs = 48000
            else:
                fs = 12000
            bearing = '6203' if '12kHz_FE' in root else '6205'

            # ---- 选通道 ----
            keys = [k for k in mat.keys() if not k.startswith('__')]
            sig_key = None
            for k in keys:
                if 'DE_time' in k:
                    sig_key = k; break
                if 'FE_time' in k and sig_key is None:
                    sig_key = k
                if use_ba and 'BA_time' in k and sig_key is None:
                    sig_key = k
            if sig_key is None:
                print('! 无信号变量：', file); continue
            signal = mat[sig_key].flatten()

            # ---- RPM ----
            rpm = parse_rpm(mat, file)
            if rpm is None:
                rpm = estimate_rpm(signal, fs, bearing)
            rpm = rpm or 1750

            # ---- 滑窗分段 ----
            seg_len, step = 4096, 2048
            count = 0
            for i in range(0, len(signal)-seg_len+1, step):
                feat = extract_features(signal[i:i+seg_len], fs, rpm, bearing)
                if feat is not None:
                    X.append(feat); y.append(label)
                    info.append(f'{file}#{count}')
                    count += 1
            print(f'加载: {file:<25} 标签:{label:>2}  rpm:{rpm:4d}  段数:{count}')

    X, y = np.array(X), np.array(y)
    print('源域完成，样本:', X.shape)
    np.save(os.path.join(SAVE_ROOT, 'source_features_20d.npy'), X)
    np.save(os.path.join(SAVE_ROOT, 'source_labels.npy'), y)
    np.save(os.path.join(SAVE_ROOT, 'source_info.npy'), info)
    return X, y, info


# ========== 目标域加载 ==========
def load_target():
    X, names = [], []
    print('【2】加载目标域 16 文件...')
    for file in sorted(os.listdir(TARGET_ROOT)):
        if not file.endswith('.mat'): continue
        path = os.path.join(TARGET_ROOT, file)
        try:
            mat = scipy.io.loadmat(path)
        except NotImplementedError:
            print('! 跳过 v7.3 文件：', file); continue
        key = [k for k in mat.keys() if not k.startswith('__')][0]
        signal = mat[key].flatten()
        fs, rpm = 32000, 600          # 官方给定
        seg_len, step = 4096, 2048
        for i in range(0, len(signal)-seg_len+1, step):
            feat = extract_features(signal[i:i+seg_len], fs, rpm, '6205')
            if feat is not None:
                X.append(feat); names.append(file)
        print(f'目标域加载: {file}  段数: {(len(signal)-seg_len)//step +1}')

    X = np.array(X)
    np.save(os.path.join(SAVE_ROOT, 'target_features_20d.npy'), X)
    np.save(os.path.join(SAVE_ROOT, 'target_names.npy'), names)
    return X, names


# ========== 可视化 ==========
def plot_representative():
    examples = {0: None, 1: None, 2: None, 30: None}
    for root, _, files in os.walk(SOURCE_ROOT):
        for f in files:
            if examples[0] is None and 'Normal' in root: examples[0] = os.path.join(root, f)
            if examples[1] is None and 'IR007_0' in f:  examples[1] = os.path.join(root, f)
            if examples[2] is None and 'B007_0' in f:   examples[2] = os.path.join(root, f)
            if examples[30] is None and 'OR007@6_0' in f: examples[30] = os.path.join(root, f)
            if all(examples.values()): break
        if all(examples.values()): break

    plt.figure(figsize=(15, 10))
    for idx, (lab, path) in enumerate(examples.items(), 1):
        mat = scipy.io.loadmat(path)
        key = [k for k in mat.keys() if 'DE_time' in k][0]
        sig = mat[key].flatten()[:10240]
        fs = 48000 if '48kHz' in path else 12000
        t = np.arange(len(sig)) / fs

        plt.subplot(4, 3, (idx-1)*3+1); plt.plot(t, sig); plt.title(f'{lab} 时域')
        plt.subplot(4, 3, (idx-1)*3+2)
        f = rfftfreq(len(sig), 1/fs); plt.plot(f, np.abs(rfft(sig))); plt.xlim(0, fs/4); plt.title('频谱')
        plt.subplot(4, 3, (idx-1)*3+3)
        env = np.abs(hilbert(sig-np.mean(sig))); fe, Pe = welch(env, fs=fs, nperseg=2048)
        plt.plot(fe, Pe); plt.xlim(0, 600); plt.title('包络谱')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_ROOT, '四类代表性样本.png'), dpi=300)
    plt.show()


# ========== main ==========
if __name__ == '__main__':
    Xs, ys, _ = load_source(use_ba=False)
    Xt, names = load_target()
    plot_representative()
    print('【完毕】特征已保存至', SAVE_ROOT)