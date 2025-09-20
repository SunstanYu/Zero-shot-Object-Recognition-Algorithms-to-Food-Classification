import pandas as pd
import numpy as np
import torch
from torch.utils import data
from torch import nn
import os

a = torch.randn(350)
print(a.shape)
b = a.reshape(-1,1)
print(b.shape)


