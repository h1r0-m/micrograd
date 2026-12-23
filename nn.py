from engine import Value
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

    def parameters(self):
        return [*self.w, self.b]

class Layer:
    def __init__(self, nin, nout):
        self.layer = [Neuron(nin) for n in range(nout)]

    def __call__(self, x):
        out = []
        for n in self.layer:
            out.append(n(x))
        return out

    def parameters(self):
        pars = []
        for n in self.layer:
            n_par = n.parameters()
            pars.extend(n_par)
        return pars

class MLP:
    def __init__(self, nin, layers):
        self.net = []
        lis = [nin, *layers]
        pairs = []
        for i in (range(len(lis) - 1)):
            pairs.append([lis[i], lis[i+1]])
        for p in pairs:
            l = Layer(p[0], p[1])
            self.net.append(l)

    def __call__(self, x):
        inp = x
        for layers in self.net:
            output = layers(inp)
            inp = output
        if (len(output) == 1):
            return output[0]
        return output

    def parameters(self):
        pars = []
        for layer in self.net:
            layer_par = layer.parameters()
            pars.extend(layer_par)
        return pars

if __name__ == "__main__":
    # n = Neuron(2)
    # out = n([2.0, 3.0])

    # out.backward()
    # print(f"grad: w1 --> {n.w[0].grad}, w2 --> {n.w[1].grad}, b --> {n.b.grad}")
    # print(f"{(1-out.data ** 2) * 2}, {(1-out.data ** 2) * 3}, {(1-out.data ** 2)}")

    net = MLP(2,[4,4,1])
    out = net([2.0, 3.0])
    print(f"output = {out}")
    print(f"length of pars = {len(net.parameters())}")
    net([2.0, 3.0])
    print(f"length of pars = {len(net.parameters())}")