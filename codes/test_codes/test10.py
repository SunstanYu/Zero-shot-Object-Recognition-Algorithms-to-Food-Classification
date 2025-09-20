import torch

a = torch.tensor([[1,2,9],[3,4,5],[5,6,7]], requires_grad=False)
print(a[1:])
print(a[1,:])  #注意这两者的区别
# b = a[:, 1]
# print(b)
# print(b.shape)
