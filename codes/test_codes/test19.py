import torch
"""a = torch.ones(500,512)
b = a[400:500, :]
print(b.shape)"""
a = torch.randn(4,3)
b = a[0:1,:]
print(a)
print(b)