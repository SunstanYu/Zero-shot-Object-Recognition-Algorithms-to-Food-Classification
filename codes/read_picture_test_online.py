import cv2
import torch
import torch.nn as nn
from torchvision import models
import numpy as np
from collections import OrderedDict
from PIL import Image
import imageio
from torch.autograd import Variable
import getFeature
import numpy
import pandas as pd
from torch import nn
import paramiko


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = models.googlenet(pretrained=True)  # 加载模型，这个模型的内容是squeezenet预训练网络加载模型，并设为预训练模式
return_layers = {'avgpool': 'feature'}  # 返回 GoogleNet 的 avgpool 层，大括号这块代表字典
backbone = getFeature.IntermediateLayerGetter(model, return_layers)  # 创建上述类的对象
backbone.eval()  # 切换模型为训练模式
backbone = backbone.to(device)  # 把模型挂在实现训练的设备上
cam = cv2.VideoCapture(1)
img_counter = 0
# 利用sftp协议远程将模型参数传输到pynq开发板上
transport = paramiko.Transport(('192.168.137.164', 22))
transport.connect(username='xilinx', password='xilinx')
# 建立一个客户端对象进行远程控制
sftp = paramiko.SFTPClient.from_transport(transport)  # 如果连接需要密钥，则要加上一个参数，hostkey="密钥"
# 利用ssh协议把家目录下的两个文件拷贝到jupyter上，使用sudo权限不会报错
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect("192.168.137.164", 22, "xilinx", "xilinx")


def modify_read_picture(read_path):
    dir_save = 'save_read_test_picture'  # 指定存储处理后的图片张量的路径
    path = read_path + '.png'  # 每张图片完整的绝对路径
    torch_save_path = 'save_read_test_torch'
    img_initial = Image.open(path)  # 打开图片，传入image对象
    # 接下来的操作是对输入图片的处理，最后的格式要求是224*224*3，而传进来的图片格式有可能不是这个类型
    img_resized = img_initial.resize((224, 224), Image.ANTIALIAS)  # Image.ANTIALIAS是高质量
    # 这里需要解释一下为什么要转化为RGB通道:
    # 如果不使用.convert('RGB')进行转换的话，读出来的图像是RGBA四通道的，A通道为透明通道
    # 该对深度学习模型训练来说暂时用不到，因此使用convert('RGB')进行通道转换,以保证图片的通道数为3
    img_resized = img_resized.convert("RGB")  # 转化为RGB通道
    img_resized.save(dir_save + '.jpg')  # 将调整后的图片暂时保存
    img = imageio.imread(dir_save + '.jpg')  # 用 imageio 读取图片，返回的值是一个ndarry类型的对象
    # img = np.array(img)  # array是一个方法，用于创建一个对象，而ndarray是该对象的类型。
    img = img.transpose(2, 0, 1)  # 将【224，224，3】转换为【3，224，224】，目的是将通道数提前
    img = torch.from_numpy(img)  # 将ndarry类型转换成tensor类型，以便pytorch框架的处理
    # 这里注意不需要开启求梯度的功能，因为我们这里只是在预训练，提取特征，还没有预测分类，因此没有相关的损失函数
    img = Variable(torch.unsqueeze(img, dim=0).float(), requires_grad=False)  # 【1，3，224，224】 符合网络输入层要求
    torch.save(img, torch_save_path + '.pt', _use_new_zipfile_serialization=False)  # 储存处理之后的图片张量数据


def get_feature():
    feature = []
    path = 'save_read_test_torch' + '.pt'
    img = torch.load(path)  # img这里为图片输入，为【1，3，224，224】的张量
    # y的类型为一个字典，字典的名称是self.return_layers[name]，也就是feature；字典的键值为一个张量，类型为【1，512，1，1】
    y = backbone(img)
    # 转化输出的类型为 【1*512】 的张量,第一个中括号表示键值的index，类似于int a[1],因此y['feature']就是键值，也就是【1，512，1，1】的张量
    # 之后在对这个张量进行处理，得到【1*512】的张量, 相当于torch.randn(512, requires_grad=True)
    # 这里的变化是这样的，通过[0,:,0,0],输出的张量类型变为【512】(维度为1的全部默认合并)，之后通过reshape函数，将张量类型变为【1，512】
    y = y['feature'][0, :, 0, 0].reshape(1, -1)
    out = y.detach().numpy()  # 将输出转化为ndarry类型的数据，detach是反向截断梯度传播，因为ndarry无梯度，所以得用这个
    feature.append(out)  # 给之前定义的feature空列表中添加输出
    torch.save(feature, 'read_test_feature.npy',
               _use_new_zipfile_serialization=False)  # 保存得到的输出特征张量(格式是1*512的list),路径这里使用的是绝对路径


"""
softmax函数，对线性层的输出进行归一化处理
"""


def softmax(X):
    X_exp = torch.exp(X)
    partition = X_exp.sum(0, keepdim=True)
    return X_exp / partition


def read_picture_test():
    """
    读入测试集图片数据和对应的分类
    """
    feature_test = torch.load('read_test_feature.npy')
    # 删掉了中间的维度1，因此现在维度变成了【500，512】，其实应该是【x，512】x为提取的图片张数，只不过之前的代码表明x = 500
    feature_test = np.array(feature_test)[:, 0, :]
    feature_test = torch.from_numpy(feature_test)
    feature_test = torch.as_tensor(feature_test, dtype=torch.float32)

    """
    分别加载从特征到属性和从属性到分类的网络
    前向传播，推理出最后的分类
    """
    net1 = nn.Sequential(nn.Linear(1024, 128),
                         nn.Dropout(0.1),  # 以0.5的概率断开
                         nn.LeakyReLU(inplace=True),
                         nn.Linear(128, 2)  # 这里是二分类的问题，因此输出为2
                         )

    net2 = nn.Sequential(nn.Linear(5, 5))
    net2.load_state_dict(torch.load('model_classification.pth'))

    """
    softmax函数，对线性层的输出进行归一化处理
    """

    # 接下来我们开始测试:
    counter = 0
    attributes_forwarding = []  # 建立一个属性列表，用以存放利用网络推断出来的属性
    for i in range(0, 5):  # 通过并行的5个属性网络进行特征到属性层的过渡
        path = 'model_middle' + str(i) + '.pth'
        # 分别导入这5个网络的状态字典
        net1.load_state_dict(torch.load(path))
        # 这里神经网络的输入为当前图片特征张量【1，512】,这里的操作见test21
        temp = net1(feature_test[0, :])
        # 通过神经网络的输出【1，2】，经过softmax函数对二分类进行归一化，可以得到这个图片存在第i个属性的可能性为temp【1，2】
        temp = softmax(temp)
        # print(temp.shape)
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
    if idx == 4:  # 如果预测准确就给计数变量+1
        counter = counter + 1
        print('This is bamboo ,good!')
    else:
        print('This is not a bamboo, bad!')
    print(idx)


if __name__ == "__main__":  # main方法的入口
    while cam.isOpened():
        ret, frame = cam.read()
        cv2.imshow("test", frame)  # 利用opencv获取并展示图像
        if not ret:
            break
        key = cv2.waitKey(0)

        if key == 27:
            # press ESC to escape (ESC ASCII value: 27),直接退出循环
            print("Escape hit, closing...")
            transport.close()  # 关闭sftp连接
            client.close()  # 关闭ssh连接
            break
        elif key == 8:  # 对应backspace键
            img_counter += 1
            # press Space to capture image (Space ASCII value: 32)，执行下一循环并打印输出
            img_name = "read_test_picture"
            cv2.imwrite(img_name + ".png", frame)
            modify_read_picture(img_name)
            get_feature()
            # 之后将模型参数通过sftp协议传输到pynq上并由pynq完成后面的测试流程
            # 因为sftp协议有权限进不去jupyter，因此这里考虑与ssh协议相结合
            # sftp.put('save_read_test_torch.pt', '/home/xilinx/save_read_test_torch.pt')
            sftp.put('read_test_feature.npy', '/home/xilinx/read_test_feature.npy')
            stdin, stdout, stderr = client.exec_command(
                'sudo mv /home/xilinx/read_test_feature.npy ''jupyter_notebooks/Project/codes'
                '/read_test_feature' + str(img_counter) + '.npy')
            print(stderr.read().decode("utf-8"))
            # read_picture_test()
            print("{} written!".format(img_counter))
        else:
            pass
    cam.release()
    cv2.destroyAllWindows()
