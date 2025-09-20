import torch
import numpy
import numpy as np

list = []
print(torch.ones(1, 2, requires_grad=True))
a = torch.ones(1, 512, requires_grad=True)
b = a.detach().numpy()
print(b)
list.append(b)
print(b.size)
print(list)
features = np.array(list)[:, 0, :]
print(features)
features = torch.from_numpy(features)
print(features.shape)
features_train = features[:, np.array(sorted([1, 2, 3, 5, 4]))]
print(features_train.shape)
