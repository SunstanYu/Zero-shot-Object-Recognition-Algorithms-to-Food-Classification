import pandas as pd
import numpy as np
import torch
from torch.utils import data
from torch import nn
import os
from torch.utils.tensorboard import SummaryWriter
import collections

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
writer = SummaryWriter('E:/桌面/Project/tensorboard')

if __name__ == "__main__":  # main方法的入口
    train_index = []
    test_index = []
    # 抽取一定范围内的图片进行训练(整体上每种食材的训练集样本:测试集样本 = 7:3)
    for i in range(0, 70):  # 抽取需要提取的训练图片，抽取方法是0-70，100-170，200-270，300-370，400-470抽350个训练图片样本
        train_index.append(i)
        train_index.append(i + 100)
        train_index.append(i + 200)
        train_index.append(i + 300)
        train_index.append(i + 400)

    for i in range(0, 30):  # 抽取需要提取的测试图片，抽取方法是70-100，170-200，270-300，370-400，470-500抽150个测试图片样本
        test_index.append(i + 70)
        test_index.append(i + 170)
        test_index.append(i + 270)
        test_index.append(i + 370)
        test_index.append(i + 470)
    # 按编号顺序对训练与测试两个列表中的元素进行排序，并将排序完的列表类型转化为ndarry类型的数据
    train_index = np.array(sorted(train_index))
    test_index = np.array(sorted(test_index))
    # 导入我们人工定义好的属性部分(一共5个属性)
    attributes = pd.read_csv('E:/桌面/Project/attributes.txt', sep='\s+',
                             names=['1', '2', '3', '4', '5'])
    # 用pandas中的read_csv读取文件时，返回值类型为DataFrame，将其转换为numpy类型
    attributes = np.array(attributes)
    # 通过相应的文件，我们能够知道attributes的数据格式是【500，5】,标题不算一行，行数代表每个图片的目标属性。1表示有这个属性，0表示没有这个属性
    # 将其转换为tensor类型，并且float32
    attributes = torch.from_numpy(attributes)
    attributes = attributes.float()
    # 读取目标的分类文件
    classes = pd.read_csv('E:/桌面/Project/class.txt', sep='\s+', names=['classes'])
    classes = np.array(classes)
    classes = torch.from_numpy(classes)
    # 通过文件的类型我们知道classes的类型是【500，1】
    classes = classes.long()
    # 划分属性的训练集与测试集的文件，attributes_train大小为【350，5】,attributes_test大小为【150，5】
    attributes_train = attributes[train_index, :]
    attributes_test = attributes[test_index, :]
    # 划分与训练和测试属性对应的目标类的文件，classes_train大小为【350，1】,classes_test大小为【150，1】
    classes_train = classes[train_index, :]
    classes_test = classes[test_index, :]
    # 通过squeeze函数，压缩掉维度大小为1的维度，但是后面的参数1是只在第一维度这么做。
    # 输出的classes_train大小为【350】,classes_test大小为【150】,相当于由二维的张量转变为一维的列表
    classes_train = classes_train.squeeze(1)
    classes_test = classes_test.squeeze(1)


    def load_array(data_arrays, batch_size, is_train=True):
        dataset = data.TensorDataset(*data_arrays)
        return data.DataLoader(dataset, batch_size, shuffle=is_train)


    batch_size = 20
    # 利用Dataloader载入训练和测试用的数据集
    train_iter = load_array((attributes_train, classes_train), batch_size)
    test_iter = load_array((attributes_test, classes_test), batch_size)

    """
    建立模型
    """
    net = nn.Sequential(nn.Linear(5, 5))

    """
    初始化模型参数
    """


    def init_weights(m):
        if type(m) == nn.Linear:
            nn.init.normal_(m.weight, std=0.01)


    net.apply(init_weights)

    """
    定义损失函数
    """
    loss = nn.CrossEntropyLoss()

    """
    定义优化算法
    """
    trainer = torch.optim.SGD(net.parameters(), lr=0.0003, momentum=0.9)
    # scheduler = torch.optim.lr_scheduler.StepLR(trainer, step_size=6, gamma=0.45, last_epoch=-1)

    """
    计算准确度的函数
    """


    def softmax(X):
        X_exp = torch.exp(X)
        partition = X_exp.sum(0, keepdim=True)
        return X_exp / partition


    def accuracy(y_hat, y):
        cmp = 0
        """计算预测正确的数量。"""
        y_hat = softmax(y_hat)  # y_hat是输入通过网络得到的输出，在这里应该是【350,5】; y是我们人工定义的类别,这里的类型是【350】
        if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
            # 当axis = 1，是在行中比较，选出最大的列索引，输入的类型是【350，5】,因此输出的数据类型为【350】，代表着每一行最大列的索引
            y_hat = y_hat.argmax(axis=1)
            # y的类型是我们定义人工的类别【350】
            # 接下来我们要把y_hat变成【350，1】的数据以便于我们后续的处理
            # y_hat = y_hat.reshape(-1, 1)  # (y_hat里面所有数据的取值范围0-4)
            # 得到的y_hat为【350，1】
            # 之后我们对y也进行相应的变化
            # y = y.reshape(-1, 1)
            # 因此，现在y_hat为【350，1】，y也为【350，1】
        for i in range(0, y_hat.shape[0]):  # 0-350
            if y_hat[i].type(y.dtype) == y[i]:  # 如果分类正确，则返回1，如果分类错误组返回0
                cmp += 1
        return cmp


    """
    训练模型
    """
    num_epochs = 2000
    # d2l.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)
    l = 0.0
    for epoch in range(num_epochs):
        # 记录测试的时候训练集与测试集样本的准确度
        ita_train = 0.0
        ita_test = 0.0
        for X, y in train_iter:  # X是训练集的属性张量【350，5】，y是目标类别【350】，net(X)得到了神经网络的输出，也就是【350，5】
            # X是训练集的属性张量【350，5】，y是目标类别【350,5】，net(X)得到了神经网络的输出，也就是【350，5】
            #  因为这个程序中的模型没有丢弃层，因此将模型转换成训练模式或者验证模式都是可以的
            l = loss(net(X), y)
            trainer.zero_grad()
            l.backward()
            trainer.step()
        # scheduler.step()  # 优化并更新学习率
        # 训练完模型后开始对模型进行测试
        l = loss(net(attributes_train), classes_train)
        #  len(classes_train)是350，len(classes_test)是150，相当于是训练/测试样本的总数
        ita_train = accuracy(net(attributes_train), classes_train) / len(classes_train)
        ita_test = accuracy(net(attributes_test), classes_test) / len(classes_test)

        writer.add_scalar('classification/train_loss', l, epoch)
        writer.add_scalar('classification/train_accuracy', ita_train, epoch)
        writer.add_scalar('classification/test_accuracy', ita_test, epoch)
        print(f'epoch {epoch + 1}, loss {l:f}')
        print(f'epoch {epoch + 1}, train_accuracy {ita_train:f}')
        print(f'epoch {epoch + 1}, test_accuracy {ita_test:f}')
    writer.close()
    # 保存模型的状态字典，也就是保存模型的参数信息
    torch.save(net.state_dict(), 'model_classification.pth', _use_new_zipfile_serialization=False)
    # 训练与测试的结束
    print('over!')
