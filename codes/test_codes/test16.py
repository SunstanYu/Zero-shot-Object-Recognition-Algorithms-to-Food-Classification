import pandas as pd
import numpy as np
import torch
from torch.utils import data
from torch import nn
import os
from torch.utils.tensorboard import SummaryWriter
import collections

attributes = pd.read_csv('C:/Users/Administrator/Desktop/Project/attributes1.txt', sep='\s+',
                         names=['1', '2', '3', '4', '5'])
# 用pandas中的read_csv读取文件时，返回值类型为DataFrame，将其转换为numpy类型
attributes = np.array(attributes)
# 通过相应的文件，我们能够知道attributes的数据格式是【500，5】,标题不算一行，行数代表每个图片的目标属性。1表示有这个属性，0表示没有这个属性
# 将其转换为tensor类型，并且float32
attributes = torch.from_numpy(attributes)
attributes = attributes.float()
print(attributes.shape)
