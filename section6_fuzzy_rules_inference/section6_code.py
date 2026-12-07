# =====================================================================
# Section 6 — Fuzzy Relations, Rules & Inference
# Student code library (AI425 Soft Computing)
# =====================================================================
import numpy as np

# ---------------------------------------------------------------
# CELL 1 — Fuzzy connectives (scalar)
# ---------------------------------------------------------------
def f_not(a):          return 1 - a
def f_and(a, b):       return min(a, b)
def f_or(a, b):        return max(a, b)
def f_imp(a, b):       return max(1 - a, b)          # P => Q
def f_eq(a, b):        return 1 - abs(a - b)          # P = Q

print("=== Cell 1: connectives (Huda/Ahmed example) ===")
P, Q = 0.8, 0.6
print("NOT P  =", f_not(P))
print("P AND Q =", f_and(P, Q))
print("P OR Q  =", f_or(P, Q))
print("P => Q  =", f_imp(P, Q))
print("P = Q   =", f_eq(P, Q))


# ---------------------------------------------------------------
# CELL 2 — 2D membership function: "y is much greater than x"
# ---------------------------------------------------------------
def much_greater(x, y):
    """mu_R(x,y) = (y-x)/4 if y>x else 0, capped at 1."""
    diff = (y - x) / 4.0
    return np.where(y > x, np.minimum(diff, 1.0), 0.0)

print("\n=== Cell 2: y much greater than x ===")
X = np.array([3, 4, 5])
Y = np.array([3, 4, 5, 6, 7])
R = np.array([[much_greater(x, y) for y in Y] for x in X])
print("X =", X, " Y =", Y)
print(R)


# ---------------------------------------------------------------
# CELL 3 — T-norms (coupled interpretation) + implications (entailment)
# ---------------------------------------------------------------
def mamdani(a, b):      return np.minimum(a, b)                       # min
def larsen(a, b):       return a * b                                  # product
def bounded(a, b):      return np.maximum(0, a + b - 1)                # bounded product

def zadeh_arith(a, b):  return np.minimum(1, 1 - a + b)
def zadeh_maxmin(a, b): return np.maximum(1 - a, np.minimum(a, b))
def boolean_fz(a, b):   return np.maximum(1 - a, b)
def goguen(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    return np.where(a <= b, 1.0, np.divide(b, a, out=np.ones_like(b), where=a > 0))

def rule_relation(muA, muB, func):
    """Builds R from two membership vectors using the chosen T-norm/implication."""
    return func(np.array(muA)[:, None], np.array(muB)[None, :])

print("\n=== Cell 3: comparing rule-building functions ===")
a, b = 0.8, 0.6
print("Mamdani min   :", mamdani(a, b))
print("Larsen product:", larsen(a, b))
print("Zadeh arith   :", zadeh_arith(a, b))
print("Zadeh max-min :", zadeh_maxmin(a, b))
print("Goguen        :", goguen(a, b))


# ---------------------------------------------------------------
# CELL 4 — Worked example 13.1: Zadeh max-min rule  RMM = (A x B) U (Abar x Y)
# ---------------------------------------------------------------
print("\n=== Cell 4: Zadeh max-min rule (Table 13.1-13.3) ===")
muA = np.array([0.0, 0.8, 0.6, 1.0])          # a,b,c,d
muB = np.array([0.2, 1.0, 0.8, 0.0])          # 1,2,3,4

AxB = np.minimum.outer(muA, muB)
Abar_xY = np.minimum.outer(1 - muA, np.ones_like(muB))
R_MM = np.maximum(AxB, Abar_xY)

print("A x B =\n", AxB)
print("Abar x Y =\n", Abar_xY)
print("R_MM =\n", R_MM)


# ---------------------------------------------------------------
# CELL 5 — Worked example 13.2: IF-THEN-ELSE rule  R = (AxB) U (Abar x C)
# ---------------------------------------------------------------
print("\n=== Cell 5: IF-THEN-ELSE rule (Table 13.4-13.5) ===")
muC = np.array([0.0, 0.4, 1.0, 0.8])
R_ite = np.maximum(np.minimum.outer(muA, muB), np.minimum.outer(1 - muA, muC))
print("R (IF-THEN-ELSE) =\n", R_ite)
print("Note: lecture table prints (a,1)=0.2; correct value by the formula is 0.")


# ---------------------------------------------------------------
# CELL 6 — Fuzzy inference: GMP and GMT (max-min composition)
# ---------------------------------------------------------------
def gmp(muA_prime, R):
    """Generalized Modus Ponens: B' = A' o R   (compose along x, axis=0)"""
    muA_prime = np.array(muA_prime)
    return np.max(np.minimum(muA_prime[:, None], R), axis=0)

def gmt(muB_prime, R):
    """Generalized Modus Tollens: A' = B' o R   (compose along y, axis=1)"""
    muB_prime = np.array(muB_prime)
    return np.max(np.minimum(muB_prime[None, :], R), axis=1)

print("\n=== Cell 6: GMP / GMT demo on R_MM ===")
A_prime = np.array([0.0, 0.9, 0.7, 0.2])     # a slightly different fact about x
B_prime_out = gmp(A_prime, R_MM)
print("Fact A' =", A_prime)
print("GMP -> B' =", B_prime_out)

B_prime_fact = np.array([0.1, 0.9, 0.5, 0.0])
A_prime_out = gmt(B_prime_fact, R_MM)
print("Fact B' =", B_prime_fact)
print("GMT -> A' =", A_prime_out)
