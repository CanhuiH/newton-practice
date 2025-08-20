# import newton

import numpy as np

def optimize(start, fun, tol=1e-6, max_iter=100):
    def derivative(f, x, h=1e-5):
        return (f(x + h) - f(x - h)) / (2 * h)
    
    def second_derivative(f, x, h=1e-5):
        return (f(x + h) - 2 * f(x) + f(x - h)) / (h ** 2)
    
    x = start
    for i in range(max_iter):
        f1 = derivative(fun, x)
        f2 = second_derivative(fun, x)
        
        if abs(f1) < tol:
            break
        if f2 == 0:
            raise ValueError("Second derivative is zero; Newton's method fails.")
        
        x = x - f1 / f2
    
    return x, fun(x), i+1


newton.optimize(start, fun)   ## Assuming your function is called `optimize`.
newton.optimize(2.5, np.cos)  ## Minimizing cos(x) from close-ish to one minimum.