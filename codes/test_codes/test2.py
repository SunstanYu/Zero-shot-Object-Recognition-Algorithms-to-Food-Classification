# 这个程序用来理解getFeature中的model.named_children()方法的用法
import torch
import torch.nn as nn


class TestModule(nn.Module):
    def __init__(self):
        super(TestModule, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(16, 32, 3, 1),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(32, 10)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)


model = TestModule()

for name, module in model.named_children():
    print('children module:', name)

for name, module in model.named_modules():
    print('modules:', name)
# 可以看到named_children只输出了layer1和layer2两个子module，而named_modules输出了包括layer1和layer2下面所有的modolue。
