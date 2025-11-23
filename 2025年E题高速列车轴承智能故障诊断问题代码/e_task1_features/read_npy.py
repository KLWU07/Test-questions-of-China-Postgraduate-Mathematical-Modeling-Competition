# 查看npy数据
import numpy as np
a = np.load('source_labels.npy')   # 任意 .npy
print('shape :', a.shape)
print('dtype :', a.dtype)
print('前5行 :')
print(a[:5])