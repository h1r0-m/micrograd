class Value:
    def __init__(self, data, parents = (), op = ""):
        self.data = data
        self.parents = parents
        self.op = op
        self.grad = 0

    def __repr__(self):
        return f"Value(data = {self.data}, grad = {self.grad})"

    def __add__(self, other):
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        return Value(self.data * other.data, (self, other), "*")

    def back_step(self):
        match self.op:
            case "+":
                self.parents[0].grad += self.grad
                self.parents[1].grad += self.grad
            case "*":
                self.parents[0].grad += self.grad * self.parents[1].data
                self.parents[1].grad += self.grad * self.parents[0].data

a = Value(2)
b = Value(-3)
c = Value(10)
f = Value(-2)
e = a * b
d = e + c
L = d*f
L.grad = 1
L.back_step()
d.back_step()
e.back_step()

print(f"grads: a = {a.grad}, b = {b.grad}, c = {c.grad}, f = {f.grad}")

x = Value(3)
y = x*x
y.grad = 1
y.back_step()

print(f"x grad = {x.grad}")