import torch

a = torch.ones(1, 512, requires_grad=True)
print(a.shape)
b = a[[0,0,0,0,0,0,0], :]
print(b.shape)
