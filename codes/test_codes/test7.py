import torch
import numpy as np

a = torch.tensor([[1.1, 2.1], [2.2, 3.2]], requires_grad=True)
print(a)
# 第一个元素是规定了输出的格式，里面的1表示选取该维度的第二个元素。第二个元素规定了选取的是哪一个维度,具体的内容看下面的实例
b = a[[0, 1, 1], 0]
c = a[[0, 1], 1]
d = a[[1, 1, 0], :]
l = a[np.array(sorted([1, 1, 0])), :]
e = a[[0, 1], :]
f = a[0, [0, 1]]
g = a[1, [0, 1]]
"""print(a)
print(b)
print(c)"""
print(d)
print(l)
"""print(f)
print(g)"""
