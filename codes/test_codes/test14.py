import torch
a = torch.ones(2,3,requires_grad=False)
print(a)
print(a.squeeze(0))
print(a.squeeze(1))