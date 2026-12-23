from engine import Value
import math
import random

class Neuron:
    def __init__(self, n):
        self.w = []
        for i in range(n):
            self.w.append(Value(random.uniform(-1,1)))
        self.b = Value(random.uniform(-1,1))

    def __call__(self, x):
        total = sum(wi * xi for wi, xi in zip(self.w, x))
        total += self.b
        return total.tanh()

if __name__ == "__main__":
    n = Neuron(2)
    out = n([2.0, 3.0])

    out.backward()
    print(f"grad: w1 --> {n.w[0].grad}, w2 --> {n.w[1].grad}, b --> {n.b.grad}")
    print(f"{(1-out.data ** 2) * 2}, {(1-out.data ** 2) * 3}, {(1-out.data ** 2)}")
