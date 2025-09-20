import torch
import torch.nn as nn

net = nn.Sequential(nn.Linear(512, 64), nn.Dropout(0.25), nn.LeakyReLU(inplace=True),
                    nn.Linear(64, 5))  # 添加Droupout层，减小过拟合


def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)


#net.apply(init_weights(net[i] for i in range(0, 4)))  # 将模型参数用到网络上
print(type(net[3]) == nn.Linear)

