import torch

x = {"a": torch.ones(1,2,1,1, requires_grad=True)}
print(x)
x = x['a'][0,:,0,0]
print(x)
print(torch.ones(2,1,3,requires_grad=True))