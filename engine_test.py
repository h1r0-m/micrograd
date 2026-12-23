from engine import Value

def check(f, x0):
    h = 1e-5
    obj1 = Value(x0)
    obj2 = f(obj1)
    obj2.backward()
    grad_obj = obj1.grad

    grad_func = (f(x0+h) - f(x0-h)) / (2*h)

    err = abs((grad_obj - grad_func) / grad_obj)

    assert err < 1e-6, f"rel error is {err}"

    print(f"grad: obj --> {grad_obj}, diff --> {grad_func}, err --> {err}")

check(lambda x: -x, 2)
check(lambda x: x - 3, 2)
check(lambda x: 3 - x, 2)
check(lambda x: x ** 3, 2)