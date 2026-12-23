from nn import MLP
import matplotlib.pyplot as plt

xs = [[2.0, 3.0, -1.0],
      [3.0, -1.0, 0.5],
      [0.5, 1.0, 1.0],
      [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0] 

net = MLP(3, [4,4,1])

n_test = 50
loss_array = []

for i in range(n_test):
    loss = 0
    for j in range(len(xs)):
        out = net(xs[j])
        loss += (out - ys[j]) ** 2
    print(f"i = {i}, loss = {loss}")
    loss_array.append(loss.data)
    for p in net.parameters():
        p.grad = 0
    loss.backward()
    for p in net.parameters():
        p.data -= 0.05 * p.grad

print(f"{net(xs[0])}, {net(xs[1])}, {net(xs[2])}, {net(xs[3])}")

plt.figure(figsize = [10,6])

plt.plot(range(1,n_test + 1), loss_array)
plt.show()