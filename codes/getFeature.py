import torch
import torch.nn as nn
from torchvision import models
import numpy as np
from collections import OrderedDict
from PIL import Image
import imageio
from torch.autograd import Variable


class IntermediateLayerGetter(nn.ModuleDict):  # 这个子类是一个字典，里面的对象应该和父类nn.ModuleDict一致
    """ get the output of certain layers """

    def __init__(self, model, return_layers):
        # 判断传入的 return_layers 是否存在于 model 中
        if not set(return_layers).issubset([name for name, _ in model.named_children()]):
            # model.named_children(),返回包含子模块的迭代器，同时产生模块的名称以及模块本身。
            raise ValueError("return_layers are not present in model")  # return中的名字不在传入的模型中
        orig_return_layers = return_layers
        return_layers = {k: v for k, v in return_layers.items()}  # 对传进来的return_layer,构造一个dict
        layers = OrderedDict()  # 定义一个OrderedDict对象layer，根据放入元素的顺序进行排序
        for name, module in model.named_children():
            layers[name] = module
            # 如果传进来的model里面定义的子对象在传进来的return_layers也有定义，则删去return_layers中的这一索引指代的引用
            if name in return_layers:
                del return_layers[name]  # 注意del删除的是变量，而不是数据。
            # 相当于if return_layers is None，也就是这一层是空的话就跳出循环，也就是上面的删完了传入的return_layers层
            # 对于我们的这个demo，也就是说layers的最后一个字典元素应该就是我们的avg pool层
            if not return_layers:
                break
        super(IntermediateLayerGetter, self).__init__(layers)  # 调用父类的构造方法，并传入这个层(layers)里面的所有结构，这个结构将代表我们这个模型实例的所有结构
        self.return_layers = orig_return_layers  # 定义一个这个类的一个属性，是最初传进来的return_layers，注意其值没有发生改变

    def forward(self, x):  # 定义前向传播方法
        out = OrderedDict()  # 再次定义一个OrderedDict对象layer，根据放入元素的顺序进行排序
        for name, module in self.named_children():  # 用该类中定义的所有模型对象对x进行前向传播计算
            x = module(x)  # 通过模型对x进行计算，中间可能经过很多层
            if name in self.return_layers:  # 如果进行前向推算来到了我们传进来的那一层，则这一层将作为我们前向传播的最后一层，直接可以输出
                out_name = self.return_layers[name]
                out[out_name] = x
        return out  # 得到特定层的输出，输出的out的数据类型是一个字典，名字是out_name，其对应的值为一个张量


if __name__ == "__main__":  # main方法的入口
    # 1.定义训练设备CPU或者GPU
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('train_device:{}'.format(device.type))
    # 2.模型定义，这里的模型直接是拿torchvision里面自带的models使用了,利用squeezenet1_0方法进行特征提取
    model = models.googlenet(pretrained=True)  # 加载模型，这个模型的内容是squeezenet预训练网络加载模型，并设为预训练模式
    return_layers = {'avgpool': 'feature'}  # 返回 GoogleNet 的 avgpool 层，大括号这块代表字典
    backbone = IntermediateLayerGetter(model, return_layers)  # 创建上述类的对象
    backbone.eval()  # 切换模型为训练模式
    backbone = backbone.to(device)  # 把模型挂在实现训练的设备上
    # 3.输入数据的格式调整(总共有四类食材的训练数据) 注意: png比jpg格式多了一个透明度的通道
    feature = []
    # 3.1 黄瓜数据的格式调整
    dir_path = 'E:/桌面/Project/pictures/'  # 定义加载或保存图片数据的路径
    dir_save = 'E:/桌面/Project/pictures_tensor/'  # 指定存储处理后的图片张量的路径
    for i in range(0, 100):
        path = dir_path + '1.cucumber/' + 'cucumber (' + str(i + 1) + ').png'  # 每张图片完整的绝对路径
        img_initial = Image.open(path)  # 打开图片，传入image对象
        # 接下来的操作是对输入图片的处理，最后的格式要求是224*224*3，而传进来的图片格式有可能不是这个类型
        img_resized = img_initial.resize((224, 224), Image.ANTIALIAS)  # Image.ANTIALIAS是高质量
        # 这里需要解释一下为什么要转化为RGB通道:
        # 如果不使用.convert('RGB')进行转换的话，读出来的图像是RGBA四通道的，A通道为透明通道
        # 该对深度学习模型训练来说暂时用不到，因此使用convert('RGB')进行通道转换,以保证图片的通道数为3
        img_resized = img_resized.convert("RGB")  # 转化为RGB通道
        img_resized.save(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 将调整后的图片暂时保存
        img = imageio.imread(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 用 imageio 读取图片，返回的值是一个ndarry类型的对象
        # img = np.array(img)  # array是一个方法，用于创建一个对象，而ndarray是该对象的类型。
        img = img.transpose(2, 0, 1)  # 将【224，224，3】转换为【3，224，224】，目的是将通道数提前
        img = torch.from_numpy(img)  # 将ndarry类型转换成tensor类型，以便pytorch框架的处理
        # 这里注意不需要开启求梯度的功能，因为我们这里只是在预训练，提取特征，还没有预测分类，因此没有相关的损失函数
        img = Variable(torch.unsqueeze(img, dim=0).float(), requires_grad=False)  # 【1，3，224，224】 符合网络输入层要求
        torch.save(img, dir_save + str(i + 1) + '.pt')  # 储存处理之后的图片张量数据

    # 3.2 土豆数据的格式调整
    for i in range(0, 100):
        path = dir_path + '2.potato/' + 'potato (' + str(i + 1) + ').png'  # 每张图片完整的绝对路径
        img_initial = Image.open(path)  # 打开图片，传入image对象
        # 接下来的操作是对输入图片的处理，最后的格式要求是224*224*3，而传进来的图片格式有可能不是这个类型
        img_resized = img_initial.resize((224, 224), Image.ANTIALIAS)  # Image.ANTIALIAS是高质量
        # 这里需要解释一下为什么要转化为RGB通道:
        # 如果不使用.convert('RGB')进行转换的话，读出来的图像是RGBA四通道的，A通道为透明通道
        # 该对深度学习模型训练来说暂时用不到，因此使用convert('RGB')进行通道转换,以保证图片的通道数为3
        img_resized = img_resized.convert("RGB")  # 转化为RGB通道
        img_resized.save(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 将调整后的图片暂时保存
        img = imageio.imread(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 用 imageio 读取图片，返回的值是一个ndarry类型的对象
        # img = np.array(img)  # array是一个方法，用于创建一个对象，而ndarray是该对象的类型。
        img = img.transpose(2, 0, 1)  # 将【224，224，3】转换为【3，224，224】，目的是将通道数提前
        img = torch.from_numpy(img)  # 将ndarry类型转换成tensor类型，以便pytorch框架的处理
        # 这里注意不需要开启求梯度的功能，因为我们这里只是在预训练，提取特征，还没有预测分类，因此没有相关的损失函数
        img = Variable(torch.unsqueeze(img, dim=0).float(), requires_grad=False)  # 【1，3，224，224】 符合网络输入层要求
        torch.save(img, dir_save + str(i + 101) + '.pt')  # 储存处理之后的图片张量数据

    # 3.3 西红柿数据的格式调整
    for i in range(0, 100):
        path = dir_path + '3.tomato/' + 'tomato (' + str(i + 1) + ').png'  # 每张图片完整的绝对路径
        img_initial = Image.open(path)  # 打开图片，传入image对象
        # 接下来的操作是对输入图片的处理，最后的格式要求是224*224*3，而传进来的图片格式有可能不是这个类型
        img_resized = img_initial.resize((224, 224), Image.ANTIALIAS)  # Image.ANTIALIAS是高质量
        # 这里需要解释一下为什么要转化为RGB通道:
        # 如果不使用.convert('RGB')进行转换的话，读出来的图像是RGBA四通道的，A通道为透明通道
        # 该对深度学习模型训练来说暂时用不到，因此使用convert('RGB')进行通道转换,以保证图片的通道数为3
        img_resized = img_resized.convert("RGB")  # 转化为RGB通道
        img_resized.save(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 将调整后的图片暂时保存
        img = imageio.imread(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 用 imageio 读取图片，返回的值是一个ndarry类型的对象
        # img = np.array(img)  # array是一个方法，用于创建一个对象，而ndarray是该对象的类型。
        img = img.transpose(2, 0, 1)  # 将【224，224，3】转换为【3，224，224】，目的是将通道数提前
        img = torch.from_numpy(img)  # 将ndarry类型转换成tensor类型，以便pytorch框架的处理
        # 这里注意不需要开启求梯度的功能，因为我们这里只是在预训练，提取特征，还没有预测分类，因此没有相关的损失函数
        img = Variable(torch.unsqueeze(img, dim=0).float(), requires_grad=False)  # 【1，3，224，224】 符合网络输入层要求
        torch.save(img, dir_save + str(i + 201) + '.pt')  # 储存处理之后的图片张量数据

    # 3.4 茄子数据的格式调整
    for i in range(0, 100):
        path = dir_path + '4.eggplant/' + 'eggplant (' + str(i + 1) + ').png'  # 每张图片完整的绝对路径
        img_initial = Image.open(path)  # 打开图片，传入image对象
        # 接下来的操作是对输入图片的处理，最后的格式要求是224*224*3，而传进来的图片格式有可能不是这个类型
        img_resized = img_initial.resize((224, 224), Image.ANTIALIAS)  # Image.ANTIALIAS是高质量
        # 这里需要解释一下为什么要转化为RGB通道:
        # 如果不使用.convert('RGB')进行转换的话，读出来的图像是RGBA四通道的，A通道为透明通道
        # 该对深度学习模型训练来说暂时用不到，因此使用convert('RGB')进行通道转换,以保证图片的通道数为3
        img_resized = img_resized.convert("RGB")  # 转化为RGB通道
        img_resized.save(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 将调整后的图片暂时保存
        img = imageio.imread(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 用 imageio 读取图片，返回的值是一个ndarry类型的对象
        # img = np.array(img)  # array是一个方法，用于创建一个对象，而ndarray是该对象的类型。
        img = img.transpose(2, 0, 1)  # 将【224，224，3】转换为【3，224，224】，目的是将通道数提前
        img = torch.from_numpy(img)  # 将ndarry类型转换成tensor类型，以便pytorch框架的处理
        # 这里注意不需要开启求梯度的功能，因为我们这里只是在预训练，提取特征，还没有预测分类，因此没有相关的损失函数
        img = Variable(torch.unsqueeze(img, dim=0).float(), requires_grad=False)  # 【1，3，224，224】 符合网络输入层要求
        torch.save(img, dir_save + str(i + 301) + '.pt')  # 储存处理之后的图片张量数据

    # 3.5 竹笋数据的格式调整(测试集)
    for i in range(0, 100):
        path = dir_path + '5.bamboo/' + 'bamboo (' + str(i + 1) + ').png'  # 每张图片完整的绝对路径
        img_initial = Image.open(path)  # 打开图片，传入image对象
        # 接下来的操作是对输入图片的处理，最后的格式要求是224*224*3，而传进来的图片格式有可能不是这个类型
        img_resized = img_initial.resize((224, 224), Image.ANTIALIAS)  # Image.ANTIALIAS是高质量
        # 这里需要解释一下为什么要转化为RGB通道:
        # 如果不使用.convert('RGB')进行转换的话，读出来的图像是RGBA四通道的，A通道为透明通道
        # 该对深度学习模型训练来说暂时用不到，因此使用convert('RGB')进行通道转换,以保证图片的通道数为3
        img_resized = img_resized.convert("RGB")  # 转化为RGB通道
        img_resized.save(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 将调整后的图片暂时保存
        img = imageio.imread(dir_path + 'tmp(' + str(i + 1) + ').jpg')  # 用 imageio 读取图片，返回的值是一个ndarry类型的对象
        # img = np.array(img)  # array是一个方法，用于创建一个对象，而ndarray是该对象的类型。
        img = img.transpose(2, 0, 1)  # 将【224，224，3】转换为【3，224，224】，目的是将通道数提前
        img = torch.from_numpy(img)  # 将ndarry类型转换成tensor类型，以便pytorch框架的处理
        # 这里注意不需要开启求梯度的功能，因为我们这里只是在预训练，提取特征，还没有预测分类，因此没有相关的损失函数
        img = Variable(torch.unsqueeze(img, dim=0).float(), requires_grad=False)  # 【1，3，224，224】 符合网络输入层要求
        torch.save(img, dir_save + str(i + 401) + '.pt')  # 储存处理之后的图片张量数据，.pt是pytorch模型文件

    for i in range(0, 500):  # 导入一张图片的张量数据到之前定义的模型里面进行特征提取(这里i只能等于0，只进行一次循环)
        path = dir_save + str(i + 1) + '.pt'
        img = torch.load(path)  # img这里为图片输入，为【1，3，224，224】的张量
        # y的类型为一个字典，字典的名称是self.return_layers[name]，也就是feature；字典的键值为一个张量，类型为【1，512，1，1】
        y = backbone(img)
        # 转化输出的类型为 【1*512】 的张量,第一个中括号表示键值的index，类似于int a[1],因此y['feature']就是键值，也就是【1，512，1，1】的张量
        # 之后在对这个张量进行处理，得到【1*512】的张量, 相当于torch.randn(512, requires_grad=True)
        # 这里的变化是这样的，通过[0,:,0,0],输出的张量类型变为【512】(维度为1的全部默认合并)，之后通过reshape函数，将张量类型变为【1，512】
        y = y['feature'][0, :, 0, 0].reshape(1, -1)
        out = y.detach().numpy()  # 将输出转化为ndarry类型的数据，detach是反向截断梯度传播，因为ndarry无梯度，所以得用这个
        feature.append(out)  # 给之前定义的feature空列表中添加输出
        print(i)
    torch.save(feature, 'feature1.npy', _use_new_zipfile_serialization=False)  # 保存得到的输出特征张量(格式是1*512的list),路径这里使用的是绝对路径
