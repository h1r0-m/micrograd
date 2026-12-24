from sklearn.datasets import make_moons
import matplotlib.pyplot as plt
from nn import MLP
from engine import Value
import numpy as np

plt.close()

X_train, y_train = make_moons(n_samples = 100, noise = 0.1)
X_test, y_test = make_moons(n_samples = 100, noise = 0.1)

X_train_list = X_train.tolist()
y_train = y_train*2-1

X_test_list = X_test.tolist()
y_test = y_test * 2-1

net = MLP(2, [16,16,1])

n_test = 50
loss_array = []

def accuracy(net, X, y):
    score = 0
    for j in range(len(X)):
        out = net(X[j])
        if (out.data * y[j] > 0):
            score += 1
    return score

for i in range(n_test):
    loss = 0
    for j in range(len(X_train_list)):
        out = net(X_train_list[j])
        loss += (out - y_train[j]) ** 2 
    print(f"i = {i+1}, loss = {loss.data}")
    loss_array.append(loss.data)
    for p in net.parameters():
        p.grad = 0
    loss.backward()
    for p in net.parameters():
        p.data -= 0.005 * p.grad

plt.figure(figsize = (10,6))
plt.plot(range(1, n_test + 1), loss_array)
plt.xlabel("# of training cycles")
plt.ylabel("loss")

xs = np.linspace(-2, 3, 50)          # 50 values across the x₁ range of the data
ys = np.linspace(-1.5, 2, 50)        # 50 values across the x₂ range
XX, YY = np.meshgrid(xs, ys)         # two 50×50 arrays: the x₁ and x₂ of every grid point

ZZ = np.zeros(XX.shape)

for i in range(len(XX)):
    for j in range(len(XX[0,:])):
        data = net([float(XX[i,j]), float(YY[i,j])])
        ZZ[i,j] = data.data

plt.figure(figsize = (10,6))
plt.contourf(XX, YY, ZZ, levels=[-1, 0, 1], cmap="coolwarm", alpha=0.6)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm", edgecolors="k")

plt.show()