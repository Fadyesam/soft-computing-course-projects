# %% [markdown]
# # Section 6 (short student version) - Fuzzy propositions, rules, inference
# pip install numpy matplotlib

# %%
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## 1. Fuzzy connectives:  P = "Huda is efficient" (0.8),  Q = "Ahmed is efficient" (0.6)

# %%
def f_not(p):    return 1 - p
def f_and(p, q): return min(p, q)
def f_or(p, q):  return max(p, q)
def f_imp(p, q): return max(1 - p, q)
def f_eq(p, q):  return 1 - abs(p - q)

P, Q = 0.8, 0.6
print("not P  =", round(f_not(P), 2))        # 0.2
print("P and Q =", f_and(P, Q))              # 0.6
print("P or Q  =", f_or(P, Q))               # 0.8
print("P => Q  =", f_imp(P, Q))              # 0.6
print("P = Q   =", round(f_eq(P, Q), 2))     # 0.8

# %% [markdown]
# ## 2. Two-dimensional membership: "y is much greater than x"

# %%
def much_greater(x, y):
    return np.where(y > x, np.minimum((y - x) / 4, 1.0), 0.0)

X = np.array([3, 4, 5])
Y = np.array([3, 4, 5, 6, 7])
print(much_greater(X[:, None], Y[None, :]))   # Table 7.1

# %% [markdown]
# ## 3. A rule is a relation:  R(x,y) = impl( muA(x), muB(y) )

# %%
def mamdani(a, b):      return np.minimum(a, b)
def larsen(a, b):       return a * b
def zadeh_maxmin(a, b): return np.maximum(1 - a, np.minimum(a, b))
def goguen(a, b):
    safe = np.where(a == 0, 1.0, a)
    return np.where(a <= b, 1.0, b / safe)

def rule_relation(muA, muB, impl):
    return impl(np.asarray(muA, float)[:, None], np.asarray(muB, float)[None, :])

# Worked rule 1: THigh -> PLow  (T = 20..50, P = 1..4)
mu_THigh = [0.2, 0.4, 0.6, 0.6, 0.7, 0.8, 0.8]
mu_PLow = [0.8, 0.8, 0.6, 0.4]
print("Mamdani\n", rule_relation(mu_THigh, mu_PLow, mamdani))     # Table 10.1
print("Larsen\n", rule_relation(mu_THigh, mu_PLow, larsen))

# %% [markdown]
# ## 4. Worked rules 2 and 3:  Zadeh max-min  and  IF-THEN-ELSE

# %%
muA = np.array([0.0, 0.8, 0.6, 1.0])      # A on {a,b,c,d}
muB = np.array([0.2, 1.0, 0.8, 0.0])      # B on {1,2,3,4}
muC = np.array([0.0, 0.4, 1.0, 0.8])      # C on {1,2,3,4}

print("Zadeh max-min\n", rule_relation(muA, muB, zadeh_maxmin))

# R = (A x B) U (not A x C)
R_ite = np.maximum(np.minimum.outer(muA, muB), np.minimum.outer(1 - muA, muC))
print("IF-THEN-ELSE\n", R_ite)            # cell (a,1) is 0  (the lecture table prints 0.2 by mistake)

# %% [markdown]
# ## 5. Inference:  GMP  B' = A' o R      GMT  A' = B' o R

# %%
def gmp(muA_p, R):
    return np.max(np.minimum(np.asarray(muA_p, float)[:, None], R), axis=0)

def gmt(muB_p, R):
    return np.max(np.minimum(np.asarray(muB_p, float)[None, :], R), axis=1)

R = rule_relation(muA, muB, mamdani)
print("GMP:", gmp([0, 0.7, 0.5, 0.9], R))      # [0.2 0.9 0.8 0. ]
print("GMT:", gmt([0.1, 0.9, 0.7, 0], R))      # [0.  0.8 0.6 0.9]

# %% [markdown]
# ## 6. Application: IF temperature is Hot THEN fan is Fast, fact: temp = 35

# %%
def tri(x, a, b, c):
    x = np.asarray(x, float)
    return np.clip(np.minimum((x - a) / (b - a), (c - x) / (c - b)), 0, 1)

temp = np.linspace(0, 50, 101)
speed = np.linspace(0, 100, 101)
hot, fast = tri(temp, 25, 40, 50), tri(speed, 50, 80, 100)

firing = np.interp(35, temp, hot)            # firing strength = mu_Hot(35) = 0.667
print("firing strength =", round(float(firing), 3))

mamdani_out = np.minimum(firing, fast)       # Mamdani: clip
larsen_out = firing * fast                   # Larsen: scale

plt.plot(speed, fast, "k--", label="Fast")
plt.fill_between(speed, mamdani_out, alpha=0.5, label="Mamdani (clipped)")
plt.plot(speed, larsen_out, label="Larsen (scaled)")
plt.xlabel("fan speed"); plt.legend(); plt.grid(True); plt.show()
