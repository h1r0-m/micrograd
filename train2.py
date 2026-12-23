from sklearn.datasets import make_moons
import matplotlib.pyplot as plt
from nn import MLP
from engine import Value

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

# plt.figure(figsize = (10,6))
# plt.scatter(X_train[:,0], X_train[:,1], c = y_train)

plt.figure(figsize = (10,6))
plt.plot(range(1, n_test + 1), loss_array)

score_train = accuracy(net, X_train_list, y_train)
score_test = accuracy(net, X_test_list, y_test)

print(f"score: train --> {score_train}, test --> {score_test}")

plt.show()