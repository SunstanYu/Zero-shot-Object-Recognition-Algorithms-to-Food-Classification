import numpy

a = {'s': 1, 'e': 2}
b = a
a = {'z': 2, 'w': 3}
print(b)   # b没有受到a的值的改变而发生变化
