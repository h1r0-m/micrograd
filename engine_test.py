from engine import Value

def L_func(a):
    c = a*a
    d = c + 1
    L = c * d
    return L

def a_grad(a,h):
    grad = (L_func(a+h) - L_func(a-h))/(2*h)
    return grad

def L_obj(a_val):
    a = Value(a_val)
    one = Value(1)
    c = a * a
    d = c + one
    L = c * d
    return a,c,d,L

for h in [1e-2, 1e-5, 1e-10]:
    a_val = 3
    a_grad_func = a_grad(a_val, h)

    a,c,d,L = L_obj(a_val)

    L.backward()

    print(f"gradients: using backward --> {a.grad}, using finite differences (h = {h}) --> {a_grad_func}, abs err --> {abs((a.grad - a_grad_func)/a.grad)}")
