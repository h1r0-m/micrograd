import math

class Value:
    def __init__(self, data, parents = (), op = ""):
        self.data = data
        self.parents = parents
        self.op = op
        self.grad = 0

    def __repr__(self):
        return f"Value(data = {self.data}, grad = {self.grad})"

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        return Value(self.data + other.data, (self, other), "+")

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        return Value(self.data * other.data, (self, other), "*")

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -(self-other)

    def __pow__(self, other):
        return Value(self.data ** other, (self, Value(other)), "**")

    def exp(self):
        return Value(math.exp(self.data), (self,), "exp")

    def tanh(self):
        return Value(math.tanh(self.data), (self,), "tanh") 

    def back_step(self):
        match self.op:
            case "+":
                self.parents[0].grad += self.grad
                self.parents[1].grad += self.grad
            case "*":
                self.parents[0].grad += self.grad * self.parents[1].data
                self.parents[1].grad += self.grad * self.parents[0].data
            case "**":
                self.parents[0].grad += self.grad * (self.parents[1].data * (self.parents[0].data ** (self.parents[1].data - 1)))
            case "exp":
                self.parents[0].grad += self.grad * self.data
            case "tanh":
                self.parents[0].grad += self.grad * (1-self.data ** 2)

    def backward(self):
        self.grad = 1
        topo = []
        visited = set()

        def helper(self):
            if self in visited:
                return
            else:
                visited.add(self)
                for p in self.parents:
                    helper(p)
                topo.append(self)
            
        helper(self)

        for nodes in reversed(topo):
            nodes.back_step()

if __name__ == "__main__":     
    a = Value(2)
    b = Value(-3)
    c = Value(10)
    f = Value(-2)
    e = a * b
    d = e + c
    L = d*f
    L.backward()

    print(f"grads: a = {a.grad}, b = {b.grad}, c = {c.grad}, f = {f.grad}")

    x = Value(3)
    y = x*x
    y.backward()

    print(f"x grad = {x.grad}")