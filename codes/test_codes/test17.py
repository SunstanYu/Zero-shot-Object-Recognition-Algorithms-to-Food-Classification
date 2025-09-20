import pandas as pd
import numpy as np
import torch
from torch.utils import data
from torch import nn
import os
from torch.utils.tensorboard import SummaryWriter
import collections

if __name__ == "__main__":  # main方法的入口
    # 读取目标的分类文件
    classes = pd.read_csv('C:/Users/Administrator/Desktop/Project/class.txt', sep='\s+', names=['classes'])
    classes = np.array(classes)
    classes = torch.from_numpy(classes)
    # 通过文件的类型我们知道classes的类型是【500，1】
    classes = classes.long()
    print(classes.shape)
