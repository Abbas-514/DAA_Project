import numpy as np

# --- Benchmark Functions (All are maximization) ---

# Note: Some domain adjustments have been made in main.py for certain functions
# to match known standard domains if different from original references.

# F1: Five-Uneven-Peak Trap (1D)
def f1(x):
    x = np.atleast_1d(x)
    X = x[0]
    if 0 <= X < 2.5:
        return 80 * (2.5 - X)
    elif 2.5 <= X < 5.0:
        return 64 * (X - 2.5)
    elif 5.0 <= X < 7.5:
        return 64 * (7.5 - X)
    elif 7.5 <= X < 12.5:
        return 28 * (X - 7.5)
    elif 12.5 <= X < 17.5:
        return 28 * (17.5 - X)
    elif 17.5 <= X < 22.5:
        return 32 * (X - 17.5)
    elif 22.5 <= X < 27.5:
        return 32 * (27.5 - X)
    elif 27.5 <= X <= 30.0:
        return 80 * (X - 27.5)
    else:
        return 0.0

# F2: Equal Maxima (1D)
def f2(x):
    x = np.atleast_1d(x)
    return float(np.sin(5 * np.pi * x[0]) ** 6)

# F3: Uneven Decreasing Maxima (1D)
def f3(x):
    x = np.atleast_1d(x)
    X = x[0]
    return float(
        np.exp(-2 * np.log(2) * ((X - 0.08)/0.854) ** 2)
        * (np.sin(5 * np.pi * (X**0.75 - 0.05))**6)
    )

# F4: Himmelblau (2D)
def f4(x):
    x = np.atleast_1d(x)
    return 200 - ( (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2 )

# F5: Six-Hump Camel Back (2D)
def f5(x):
    x = np.atleast_1d(x)
    # Inverted version of six-hump camel back
    return -4 * (
        (4 - 2.1 * x[0]**2 + (x[0]**4)/3.0) * x[0]**2
        + x[0]*x[1]
        + (4*x[1]**2 - 4)*x[1]**2
    )

# F6: Shubert (2D)
def f6(x):
    x = np.atleast_1d(x)
    D = len(x)
    # Inverted Shubert
    # Shubert: sum_{j=1}^{5} j*cos((j+1)*x + j)
    # For each dimension
    def shubert_dim(xi):
        return np.sum([(j+1)*np.cos((j+2)*xi + (j+1)) for j in range(5)])
    val = 1
    for d in range(D):
        val *= shubert_dim(x[d])
    return -val

# F7: Vincent (2D)
def f7(x):
    x = np.atleast_1d(x)
    return 0.5*(np.sin(10*np.log(x[0])) + np.sin(10*np.log(x[1])))

# F8: Modified Rastrigin (2D)
def f8(x):
    x = np.atleast_1d(x)
    return -( (10 + 9*np.cos(2*np.pi*x[0])) + (10 + 9*np.cos(2*np.pi*x[1])) )

# Composition and helper functions
def sphere(x):
    return np.sum(x**2)

def griewank(x):
    D = len(x)
    return np.sum(x**2)/4000.0 - np.prod(np.cos(x/np.sqrt(np.arange(1,D+1)))) + 1

def rastrigin(x):
    D = len(x)
    return np.sum(x**2 - 10*np.cos(2*np.pi*x) + 10)

def weierstrass(x, a=0.5, b=3, k_max=20):
    D = len(x)
    val = 0
    for i in range(D):
        for k in range(k_max):
            val += (a**k)*np.cos(2*np.pi*(b**k)*(x[i]+0.5))
    c = 0
    for k in range(k_max):
        c += (a**k)*np.cos(np.pi*(b**k))
    return val - D*c

def f9(x):
    x = np.atleast_1d(x)
    # A simple combination: 0.3*sphere + 0.3*griewank + 0.4*weierstrass
    return float(0.3*sphere(x) + 0.3*griewank(x) + 0.4*weierstrass(x))

def f10(x):
    x = np.atleast_1d(x)
    # 4 equal weights: rastrigin, griewank, sphere, weierstrass
    return float(0.25*(rastrigin(x)+griewank(x)+sphere(x)+weierstrass(x)))

def f11(x):
    x = np.atleast_1d(x)
    # Shifted mixture: griewank(x-[-2,1]), rastrigin(x-[1,-1]), weierstrass(x-[0,0])
    shifts = [np.array([-2,1]), np.array([1,-1]), np.array([0,0])]
    comps = [griewank, rastrigin, weierstrass]
    # If dim>2, just consider first two coords for shift
    # For generalization, pad shifts or truncate:
    ss_x = []
    for shift in shifts:
        shift_vec = shift
        if len(shift) < len(x):
            # pad shift with zeros
            shift_vec = np.concatenate([shift, np.zeros(len(x)-len(shift))])
        ss_x.append(x - shift_vec)
    return float(comps[0](ss_x[0]) + comps[1](ss_x[1]) + comps[2](ss_x[2]))

def f12(x):
    x = np.atleast_1d(x)
    # sum rastrigin, sphere, griewank, weierstrass
    return float(rastrigin(x)+sphere(x)+griewank(x)+weierstrass(x))
