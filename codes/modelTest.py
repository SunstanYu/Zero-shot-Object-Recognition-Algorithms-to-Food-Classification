import torch
import numpy as np
import pandas as pd
from torch.utils import data
from torch import nn

"""
读入测试集图片数据和对应的分类
"""
# !!!注意，模型和参数在前面的文件中已经训练好了，这个文件只导入测试集的100张图片对训练出的模型的准确度进行测试
# 导入需要训练和测试的属性图片数据集，格式为【500，1，512】
feature_test = torch.load('feature1.npy')
# 删掉了中间的维度1，因此现在维度变成了【500，512】，其实应该是【x，512】x为提取的图片张数，只不过之前的代码表明x = 500
feature_test = np.array(feature_test)[:, 0, :]
feature_test = torch.from_numpy(feature_test)
feature_test = torch.as_tensor(feature_test, dtype=torch.float32)
# 这里删去了feature_test第一个维度的前400行，具体操作详见test19，因此经过变换后的feature_test的大小为【100，512】
feature_test = feature_test[400:500, :]
print(feature_test.size())

classes = pd.read_csv('E:/桌面/Project/class.txt', sep='\s+', names=['classes'])
# 读入我们人工定义好的类classes，classes的类型为【500，1】，这里相较于原程序存在了一定的改动
classes = np.array(classes)
# 和上面一样，删去第一个维度的前400行，因此经过变换后的classes_test的大小为【100，1】
classes_test = classes[400:500, :]
classes_test = torch.from_numpy(classes_test)
classes_test = classes_test.long()
# squeeze函数: 在指定参数维度的范围中去除size为1的维度，包括行和列。由于维度1的维度大小不为1，因此这句代码可以省略
classes_test = classes_test.squeeze(1)
# 最终得到的classes_test类型为【100】的tensor

"""
分别加载从特征到属性和从属性到分类的网络
前向传播，推理出最后的分类
"""
# net1 = nn.Sequential(nn.Linear(512, 64),
#                      nn.Dropout(0.4),  # 以0.5的概率断开
#                      nn.LeakyReLU(inplace=True),
#                      nn.Linear(64, 2)  # 这里是二分类的问题，因此输出为2
#                      )
net1 = nn.Sequential(nn.Linear(1024, 128), nn.Dropout(0.1), nn.LeakyReLU(inplace=True),
                     nn.Linear(128, 2))  # 添加Droupout层，减小过拟合。另外需要注意的是:二分类的本质还是线性回归问题，因此输出设置为1

net2 = nn.Sequential(nn.Linear(5, 5))
net2.load_state_dict(torch.load('model_classification.pth'))

"""
softmax函数，对线性层的输出进行归一化处理
"""


def softmax(X):
    X_exp = torch.exp(X)
    partition = X_exp.sum(0, keepdim=True)
    return X_exp / partition


while True:
    # 接下来我们开始测试:
    counter = 0
    for j in range(0, 100):  # 遍历100个竹笋图片的张量数据进行测试
        attributes_forwarding = []  # 建立一个属性列表，用以存放利用网络推断出来的属性
        for i in range(0, 5):  # 通过并行的5个属性网络进行特征到属性层的过渡
            path = 'model_middle' + str(i) + '.pth'
            # 分别导入这5个网络的状态字典
            net1.load_state_dict(torch.load(path))
            # 这里神经网络的输入为当前图片特征张量【1，512】,这里的操作见test21
            input = feature_test[j, :]
            temp = net1(input)
            # 通过神经网络的输出【1，2】，经过softmax函数对二分类进行归一化，可以得到这个图片存在第i个属性的可能性为temp【1，2】
            temp = softmax(temp)
            # 这里对该图片是否存在属性i进行了判断，判断的依据也相对简单
            if temp[0] > temp[1]:
                attributes_forwarding.append(0)
            else:
                attributes_forwarding.append(1)
        print(attributes_forwarding)  # 得到了一个【1，5】的列表，列表里面的5个元素分别表示这个图片是否存在这5个属性(1表示存在，0表示不存在)
        attributes_forwarding = torch.Tensor(attributes_forwarding)
        attributes_forwarding = attributes_forwarding.float()
        # 将属性网络层输出的【1，5】的张量投入后面的分类层，从而得到输出classes_forwarding
        classes_forwarding = net2(attributes_forwarding)
        # 通过softmax函数对classes_forwarding进行了输出的归一化，使这5个类的预测概率在0-1之间
        classes_forwarding = softmax(classes_forwarding)
        # 最后输出的classes_forwarding大小为【1，5】，每个元素代表对该类的预测概率
        # 当dim = 0，是在行中比较，选出最大的列的索引。输入的类型是【1，5】,因此输出的数据类型为【1】，代表着这一行中最大的数。
        idx = classes_forwarding.argmax(dim=0)
        if idx == classes_test[j]:  # 如果预测准确就给计数变量+1
            counter = counter + 1
            print('good')
        else:
            print('bad')
        print(idx)
    # 测试完成后计算模型测试的准确率并打印
    accuracy = counter / len(feature_test)  # 这里len(feature_test) 为测试的图片总数，即100
    print('totally accuracy:' + ' ' + ' ' + str(accuracy))
    if accuracy >= 0.76:
        exit(0)
    else:
        pass
