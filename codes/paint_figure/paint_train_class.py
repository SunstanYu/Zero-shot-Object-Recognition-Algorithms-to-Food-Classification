import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.pyplot import MultipleLocator

net1 = pd.read_csv('C:/Users/Administrator/Desktop/fig_data/class_train.csv', usecols=['Step', 'Value'])
plt.plot(net1.Step, net1.Value, lw=1.5, label='class_train', color='red')
plt.legend(loc=0)
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
y1_major_locator = MultipleLocator(0.006)
ax1 = plt.gca()
ax1.yaxis.set_major_locator(y1_major_locator)
plt.ylim(0.95, 0.984)
plt.show()

