import pandas as pd
import numpy as np
import torch
from torch.utils import data
from torch import nn
import os
from torch.utils.tensorboard import SummaryWriter
import collections


a = torch.ones(350, 5)
b = torch.ones(350)
print((a+b))