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

a = Value(2)
b = Value(-3)
c = Value(10)
f = Value(-2)
e = a * b
d = e + c
L = d*f

print(f"L = {L}")
print(f"L's parents = {L.parents[0]} and {L.parents[1]}")
