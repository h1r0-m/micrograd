class Value:
    def __init__(self, data, parents = (), op = ""):
        self.data = data
        self.parents = parents
        self.op = op
        self.grad = 0

a = Value(2)
b = Value(-3)
c = Value(10)
f = Value(-2)
e = Value(-6, (a,b), "*")
d = Value(4, (e,c), "+")
L = Value(-8, (d,f), "*")

print(L.parents)
print(L.parents[0].parents)
print(L.parents[1].parents)
