import pandas as pd
import numpy as np
import torch
from torch.utils import data
from torch import nn
import os
from torch.utils.tensorboard import SummaryWriter

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # environ是一个字符串所对应环境的映像对象
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
writer = SummaryWriter('E:/桌面/Project/tensorboard')

if __name__ == "__main__":  # main方法的入口
    train_index = []
    test_index = []
    # 抽取一定范围内的图片进行训练(整体上每种食材的训练集样本:测试集样本 = 7:3)
    for i in range(0, 70):  # 抽取需要提取的训练图片，抽取方法是0-70，100-170，200-270，300-370抽280个训练图片样本
        train_index.append(i)
        train_index.append(i + 100)
        train_index.append(i + 200)
        train_index.append(i + 300)
        # train_index.append(i + 400)
    for i in range(0, 30):  # 抽取需要提取的测试图片，抽取方法是70-100，170-200，270-300，370-400抽120个测试图片样本
        test_index.append(i + 70)
        test_index.append(i + 170)
        test_index.append(i + 270)
        test_index.append(i + 370)
        # test_index.append(i + 470)
    # 按编号顺序对训练与测试两个列表中的元素进行排序，并将排序完的列表类型转化为ndarry类型的数据
    train_index = np.array(sorted(train_index))
    test_index = np.array(sorted(test_index))
    features = torch.load('feature1.npy')  # 加载之前提取的某一个图片特征数据,读取到的是图片的ndarry信息，类型是一个list，大小是【500,1,512】
    # 得到的为 list 类型的数据，将其转换为 numpy 并删除一个多余的维度后(原来的维度是【500，1，512】，最前面的那个1是最外边那个list的中括号"[]")，转换成 tensor
    # 删掉了中间的维度1，因此现在维度变成了【500，512】，其实应该是【x，512】x为提取的图片张数，只不过之前的代码表明x = 500
    features = np.array(features)[:, 0, :]
    # 将ndarry类型转换成tensor类型，以便pytorch框架的训练处理
    features = torch.from_numpy(features)
    # 得到训练集图片和测试集图片对应的 features
    # 这里的做法是将features【500*512】从第1个维度观看，抽取里面的不同的图片样本张量组成训练集与测试集的样本，具体做法请见test6-9
    # features_train = features[:, train_index]
    # features_test = features[:, test_index]
    """感觉这块有bug"""  # 这里起bug的原因是我们只传进了一张图片，如果一次传入的图片大于等于400就不会有事
    features_train = features[train_index, :]  # 现在features_train的维度变成了【280,512】,相当于抽取了280个图片张量作为我们的训练数据集
    features_test = features[test_index, :]  # 现在features_test的维度变成了【120,512】,相当于抽取了120个图片张量作为我们的测试数据集

    # 将训练集特征张量和测试集特征张量数据转化为float32类型的数据便于处理
    features_train = torch.as_tensor(features_train, dtype=torch.float32)
    features_test = torch.as_tensor(features_test, dtype=torch.float32)

    # 导入我们人工定义好的属性部分(一共5个属性)
    # 注意：正则表达式中\s匹配任何空白字符，包括空格、制表符、换页符等等, 等价于[\f\n\r\t\v]
    # 而“\s+”则表示匹配任意多个上面的字符。
    # neme,用于结果的列名列表，如果数据文件中没有列标题行，就需要执行header=None。默认列表中不能出现重复,也就是对分割数据的每一列加了一个标题
    attributes = pd.read_csv('E:/桌面/Project/attributes.txt', sep='\s+',
                             names=['1', '2', '3', '4', '5'])
    # 用 pandas 中的 read_csv 读取文件时，返回值类型为 DataFrame
    # 转化导入的attributes为tensor类型以便pytorch框架进行处理
    # 通过相应的文件，我们能够知道attributes的数据格式是【500，5】,标题不算一行，行数代表每个图片的目标属性。1表示有这个属性，0表示没有这个属性
    attributes = np.array(attributes)

    # 这里仍然是对500张图片的前400张图片进行随机抽取，280个属性张量作为训练集280个图片的对应目标，120个属性张量作为测试集280个图片的对应目标，和前面的做法一致
    attributes_train = attributes[train_index, :]  # 现在attributes_train的维度变成了【280,5】,相当于280张图片人工定义的属性
    attributes_test = attributes[test_index, :]  # 现在attributes_test的维度变成了【120,5】,相当于120张图片人工定义的属性
    attributes_train = torch.from_numpy(attributes_train)
    attributes_test = torch.from_numpy(attributes_test)
    attributes_train = torch.as_tensor(attributes_train, dtype=torch.long)
    attributes_test = torch.as_tensor(attributes_test, dtype=torch.long)

    test_accuracy_total = []
    for i in range(0, 5):  # 0-4 , 每个周期预测一个属性
        print(i)
        attributes_train1 = attributes_train[:, i]  # 训练类别，大小为【280,1】，代表当前需要训练的属性(5个之中的一个)
        attributes_test1 = attributes_test[:, i]  # 测试类别，大小为【120,1】，代表当前需要测试的属性
        batch_size = 20  # 定义训练使用的迷你批次的大小


        def load_array(data_arrays, batch_size, is_train=True):
            dataset = data.TensorDataset(*data_arrays)
            return data.DataLoader(dataset, batch_size, shuffle=is_train)


        #  data_iter为data.DataLoader类型的，为数据加载器
        data_iter = load_array((features_train, attributes_train1), batch_size)
        # 读取完数据后，现在开始搭建神经网络进行数据的训练
        # 1.建立网络模型(这是一个二分类模型，输出的结果是分别属于某一属性的概率，概率在0-1之间分布)  #nn.Dropout(0.05)
        net = nn.Sequential(nn.Linear(1024, 128), nn.Dropout(0.1), nn.LeakyReLU(inplace=True),
                            nn.Linear(128, 2))  # 添加Droupout层，减小过拟合。另外需要注意的是:二分类的本质还是线性回归问题，因此输出设置为1


        # 2.初始化模型参数
        def init_weights(m):
            if type(m) == nn.Linear:
                nn.init.normal_(m.weight, std=0.01)


        net.apply(init_weights)  # 将模型参数用到网络上
        # 3.定义损失函数
        loss = nn.CrossEntropyLoss()
        # 4.定义优化算法
        trainer = torch.optim.SGD(net.parameters(), lr=0.0003, momentum=0.9)  # 添加 weight_decay 正则化参数，减小过拟合

        scheduler = torch.optim.lr_scheduler.StepLR(trainer, step_size=6, gamma=0.45, last_epoch=-1)


        # 5.计算准确度的函数
        # 5.1 计算分到某一类的概率
        def softmax(X):
            X_exp = torch.exp(X)
            partition = X_exp.sum(0, keepdim=True)
            return X_exp / partition


        # 5.2 计算分到某一类的准确度
        def accuracy(y_hat, y):  # y_hat是输入通过网络得到的输出，在这里应该是【280,2】; y是我们人工定义的属性(1-5),这里的类型是【280,1】
            cmp = 0
            # y_hat = softmax(y_hat)  # 这里的操作实际上是保证输出的结果在每一个属性的概率在0-1之间
            if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:  # 第一个判据正常情况下是2，第二个判据我们这里让他大于1
                # 这里有关argmax的函数使用见test13
                """ axis = 1表示数组的变化是横向的，而体现出来的是列的增加或者减少。也就是说如果对于axis = 1，
                求平均的话，那么是从左到右横向求平均，而axis = 0的话就是纵向求平均，只是方向发生了改变而已。"""
                y_hat = y_hat.argmax(axis=1)
            for i in range(0, y_hat.shape[0]):  # y_hat.shape[0]是训练和测试的图片张数，分别为280和120.此处是对每一张图片进行了遍历
                # y_hat[i]等于每一张图片的网络输出得到的预测值
                if y_hat[i].type(y.dtype) == y[i]:  # 如果分类正确，给计数器加1
                    cmp += 1
            return cmp  # 输出在一次训练/测试中输出属性正确的图片数目(0-280 or 0-120)


        # 6.开始训练模型
        num_epochs = 150  # 设置训练的迭代次数为1000，也就是一个训练周期迭代1000次
        ita_test = 0.0
        ita_train = 0.0
        for epoch in range(num_epochs):  # 相当于每个属性迭代训练并测试1000次，总共应该运行了5000次
            for X, y in data_iter:  # X是训练集的图片张量(280*512)，y是目标属性【280，1】，net(X)得到了神经网络的输出，也就是【280，1】
                net.train()  # 将网络转化为训练模式
                l = loss(net(X), y)  # 计算训练的损失函数值
                trainer.zero_grad()  # 每次循环的时候先把之前的梯度清零
                l.backward()
                trainer.step()  # 执行一步的优化过程，这里面包含分析梯度是否达到了最小

            scheduler.step()  # 优化并更新学习率
            net.eval()  # 将网络转化为验证模式，注意在pytorch中训练模式与测试模式的唯一区别就是是否启用归一化层与drop_out层，这里eval模式将关闭drop_out层
            l = loss(net(features_train), attributes_train1)  # 这里的l和上面的l不一样,这里的l是关闭drop_out层所得到的损失函数的值
            #  len(attributes_train1)是280，len(attributes_test1)是120，相当于是训练/测试样本的总数
            ita_train = accuracy(net(features_train), attributes_train1) / len(attributes_train1)
            ita_test = accuracy(net(features_test), attributes_test1) / len(attributes_test1)

            writer.add_scalar('train/loss' + 'attributes' + ' ' + str(i), l, epoch)
            writer.add_scalar('train/attributes' + ' ' + str(i), ita_train, epoch)
            writer.add_scalar('test/attributes' + ' ' + str(i), ita_test, epoch)
            print(i)
            print(f'epoch {epoch + 1}, loss {l:f}')
            print(f'epoch {epoch + 1}, train_accuracy {ita_train:f}')
            print(f'epoch {epoch + 1}, test_accuracy {ita_test:f}')
        writer.close()
        test_accuracy_total.append(ita_test)
        path = 'model_middle' + str(i) + '.pth'
        torch.save(net.state_dict(), path, _use_new_zipfile_serialization=False)  # 保存模型的状态字典，也就是保存模型的参数信息
    print('over!')
# 对一个属性的模型训练与测试到这里结束
