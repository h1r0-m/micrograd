from engine import Value
import math

def check(f, x0):
    h = 1e-5
    obj1 = Value(x0)
    obj2 = f(obj1)
    obj2.backward()
    grad_obj = obj1.grad

    grad_func = (f(Value(x0+h)).data - f(Value(x0-h)).data) / (2*h)

    err = abs((grad_obj - grad_func) / grad_obj)

    assert err < 1e-6, f"rel error is {err}"

    print(f"grad: obj --> {grad_obj}, diff --> {grad_func}, err --> {err}")

check(lambda x: x.exp(), 2)
print(f"{math.e ** 2}")

for i in [0, 0.5, 3]:
    check(lambda x: x.tanh(), i)
