# %% [markdown]
# # Section 6 - Fuzzy Propositions, IF-THEN Rules and Inference
# AI425 Soft Computing - 4th Year AI - Eng. Fady Esam
#
# Covers lecture parts 7-14:
#   7  Two-dimensional membership functions
#   8  Fuzzy propositions & connectives
#   9  Canonical form  P: v is F
#   10-12  Fuzzy rules and implication functions (T-norms / entailment)
#   13 Worked rules (Zadeh max-min, IF-THEN-ELSE)
#   14 Inference: Generalized Modus Ponens (GMP) / Tollens (GMT)
#
# Requirements: pip install numpy matplotlib   (no scikit-fuzzy needed)
# Run cell by cell (VS Code / Jupyter / Colab) or: python section6_fuzzy_rules_inference_code.py

# %%
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)


def show_relation(M, rows, cols, title, ax=None):
    """Heatmap of a relation matrix with the value written in every cell."""
    ax = ax or plt.gca()
    M = np.asarray(M, float)
    ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(cols)), [str(c) for c in cols])
    ax.set_yticks(range(len(rows)), [str(r) for r in rows])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}".rstrip("0").rstrip("."), ha="center", va="center",
                    color="white" if M[i, j] > 0.6 else "black", fontsize=9)
    ax.set_title(title, fontsize=10)


# %% [markdown]
# ## Part 1: Two-dimensional membership functions (lecture 7)
# A fuzzy relation is a fuzzy set on X x Y, so its membership function has TWO inputs.
# Example: "y is much greater than x":
#     mu(x, y) = (y - x) / 4   if y > x,   else 0

# %%
def much_greater(x, y):
    """mu_R(x,y) for 'y is much greater than x'.
    The lecture formula is (y-x)/4 for y > x. We clip at 1 so the grade always stays in [0,1]
    (without the clip, y - x = 8 would give 2.0). For the lecture table the max gap is 4,
    so the table is unchanged."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.where(y > x, np.minimum((y - x) / 4, 1.0), 0.0)


X = np.array([3, 4, 5])
Y = np.array([3, 4, 5, 6, 7])
T71 = much_greater(X[:, None], Y[None, :])          # broadcasting: rows = x, cols = y
print("Table 7.1  'y is much greater than x'")
print(T71)

expected_71 = np.array([[0, 0.25, 0.5, 0.75, 1.0],
                        [0, 0, 0.25, 0.5, 0.75],
                        [0, 0, 0, 0.25, 0.5]])
assert np.allclose(T71, expected_71)

# Worked example by hand: (x=3, y=6) -> (6-3)/4 = 0.75 ; (x=5, y=4) -> y <= x -> 0
print("mu(3,6) =", much_greater(3, 6), " mu(5,4) =", much_greater(5, 4), " mu(3,12) =", much_greater(3, 12), "(clipped)")

# %%
# 3-D surface: x-axis, y-axis, height = membership grade
xs = np.linspace(0, 10, 60)
ys = np.linspace(0, 10, 60)
XX, YY = np.meshgrid(xs, ys, indexing="ij")
ZZ = much_greater(XX, YY)

fig = plt.figure(figsize=(11, 4.5))
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.plot_surface(XX, YY, ZZ, cmap="viridis")
ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("mu(x,y)")
ax1.set_title('3-D view: "y is much greater than x"')

ax2 = fig.add_subplot(1, 2, 2)
show_relation(T71, X, Y, "Table 7.1 as a heatmap", ax2)
ax2.set_xlabel("y"); ax2.set_ylabel("x")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Part 2: Fuzzy propositions and multivalued logic (lecture 8)
# Classical logic: truth values {0,1}. Three-valued: {0,0.5,1}. Fuzzy: any value in [0,1].

# %%
# --- Fuzzy connectives -----------------------------------------------------------
def f_not(p):     return 1 - p
def f_and(p, q):  return np.minimum(p, q)
def f_or(p, q):   return np.maximum(p, q)
def f_imp(p, q):  return np.maximum(1 - p, q)         # T(P => Q) = max{1 - T(P), T(Q)}
def f_eq(p, q):   return 1 - np.abs(p - q)            # one of the two common definitions


def f_eq_minimp(p, q):
    """The other common definition of equality: min of both implications."""
    return np.minimum(f_imp(p, q), f_imp(q, p))


# Lecture example 8.4: P = "Huda is efficient" (0.8), Q = "Ahmed is efficient" (0.6)
P, Q = 0.8, 0.6
print("T(not P)    =", round(float(f_not(P)), 2))
print("T(P and Q)  =", float(f_and(P, Q)))
print("T(P or Q)   =", float(f_or(P, Q)))
print("T(P => Q)   =", float(f_imp(P, Q)))
print("T(P = Q)    =", round(float(f_eq(P, Q)), 2), "   (min of both implications gives",
      float(f_eq_minimp(P, Q)), ")")

assert np.isclose(f_not(P), 0.2) and np.isclose(f_and(P, Q), 0.6) and np.isclose(f_or(P, Q), 0.8)
assert np.isclose(f_imp(P, Q), 0.6) and np.isclose(f_eq(P, Q), 0.8)

# %%
# Fuzzy logic EXTENDS Boolean logic: on {0,1} the connectives give the classical truth table.
vals = [0, 1]
print(" P  Q | not P  P and Q  P or Q  P => Q  P = Q")
for p in vals:
    for q in vals:
        print(f" {p}  {q} |   {int(f_not(p))}      {int(f_and(p, q))}       {int(f_or(p, q))}      "
              f"{int(f_imp(p, q))}      {int(f_eq(p, q))}")

# Same functions on a 3-valued grid {0, 0.5, 1}: the "indeterminate" value 0.5 appears
grid = np.array([0, 0.5, 1])
print("\nP => Q on {0, 0.5, 1}   (rows = P, cols = Q)")
print(f_imp(grid[:, None], grid[None, :]))

# %%
# Table 8.3: interpretation of truth values for P = "Ahmed is honest"
words = {0.0: "Absolutely false", 0.2: "Partially false", 0.4: "Possibly false or not false",
         0.6: "Possibly true or not true", 0.8: "Partially true", 1.0: "Absolutely true"}
for t, w in words.items():
    print(f"T(P) = {t:.1f}  ->  {w}")

# %% [markdown]
# ## Part 3: Canonical form  P: v is F   (lecture 9)
#     T(P) = mu_F(v)
# The truth value of a fuzzy proposition is the membership grade of v in the fuzzy set F.

# %%
persons = ["x1", "x2", "x3", "x4", "x5"]
intelligent = dict(zip(persons, [0.3, 0.4, 0.1, 0.6, 0.9]))      # fuzzy set F = Intelligent


def truth(fuzzy_set, v):
    """T(P) for the proposition 'v is F'."""
    return fuzzy_set[v]


print("P: 'x is intelligent'")
print("x = x1 ->  T(P) =", truth(intelligent, "x1"))
print("x = x4 ->  T(P) =", truth(intelligent, "x4"))

# Graphical interpretation: the membership graph IS the truth-value graph
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(persons, list(intelligent.values()), color="#0B7A75")
for i, v in enumerate(intelligent.values()):
    ax.text(i, v + 0.02, str(v), ha="center")
ax.set_ylim(0, 1.05); ax.set_ylabel("T(P) = mu_Intelligent(x)")
ax.set_title("Height of the bar = truth of 'x is intelligent'")
plt.tight_layout(); plt.show()

# Same idea with a continuous membership function: "Tall" and the proposition "Ahmed is tall"
height = np.linspace(140, 200, 301)
tall = np.clip((height - 160) / 20, 0, 1)                    # ramp: 0 at 160 cm, 1 at 180 cm
v0 = 172
print(f"\nP: 'Ahmed is tall', Ahmed = {v0} cm  ->  T(P) = {np.interp(v0, height, tall):.2f}")

# %% [markdown]
# ## Part 4: Fuzzy IF-THEN rules (lecture 10)
#     If x is A, then y is B       ->  R : A -> B  is a fuzzy relation on X x Y
# A rule becomes a MATRIX. WHICH matrix depends on the implication model. State the model first.

# %%
def rule_relation(muA, muB, impl):
    """Build R(x,y) = impl(muA(x), muB(y)) for every pair (matrix len(A) x len(B))."""
    muA, muB = np.asarray(muA, float), np.asarray(muB, float)
    return impl(muA[:, None], muB[None, :])


# --- Coupled interpretation: T-norms (lecture 11) ---------------------------------
def mamdani(a, b):          return np.minimum(a, b)                 # T_min
def larsen(a, b):           return a * b                            # T_ap (algebraic product)
def bounded_product(a, b):  return np.maximum(0, a + b - 1)         # T_bp


def drastic_product(a, b):
    """a if b = 1;  b if a = 1;  0 otherwise."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b == 1, a, np.where(a == 1, b, 0.0))


# --- Entailment interpretation: implication functions (lecture 12) -------------------
def zadeh_arith(a, b):      return np.minimum(1, 1 - a + b)         # f_ZA (bounded sum of not-a and b)
def zadeh_maxmin(a, b):     return np.maximum(1 - a, np.minimum(a, b))   # f_MM
def boolean_fuzzy(a, b):    return np.maximum(1 - a, b)             # f_BF


def goguen(a, b, a_zero_value=1.0):
    """1 if a <= b ; b/a if a > b. For a = 0 we have a <= b so the value is 1 (convention).
    `a_zero_value` is kept as a parameter to show that a = 0 depends on the convention."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    safe_a = np.where(a == 0, 1.0, a)                                # avoid division by zero
    out = np.where(a <= b, 1.0, b / safe_a)
    return np.where(a == 0, a_zero_value, out)


MODELS = {
    "Mamdani (min)": mamdani,
    "Larsen (product)": larsen,
    "Bounded product": bounded_product,
    "Drastic product": drastic_product,
    "Zadeh arithmetic": zadeh_arith,
    "Zadeh max-min": zadeh_maxmin,
    "Boolean fuzzy": boolean_fuzzy,
    "Goguen": goguen,
}

# %%
# Slides 8-9: same inputs a = 0.8, b = 0.6, different models -> different strengths
a, b = 0.8, 0.6
print(f"a = {a}, b = {b}")
for name, f in MODELS.items():
    print(f"  {name:18s} -> {float(f(a, b)):.2f}")

assert np.isclose(mamdani(a, b), 0.6) and np.isclose(larsen(a, b), 0.48)
assert np.isclose(bounded_product(a, b), 0.4) and np.isclose(drastic_product(a, b), 0.0)
assert np.isclose(zadeh_arith(a, b), 0.8) and np.isclose(zadeh_maxmin(a, b), 0.6)
assert np.isclose(boolean_fuzzy(a, b), 0.6) and np.isclose(goguen(a, b), 0.75)

# %% [markdown]
# ### Worked example 1 (lecture 10.3): THigh -> PLow, Mamdani
#     mu_R(T, P) = min( mu_THigh(T), mu_PLow(P) )
# Hand check: (T=40, P=3) -> min(0.7, 0.6) = 0.6 ;  (T=45, P=4) -> min(0.8, 0.4) = 0.4

# %%
T_universe = np.array([10, 15, 20, 25, 30, 35, 40, 45, 50])
P_universe = np.array([1, 2, 3, 4])

THigh = dict([(20, 0.2), (25, 0.4), (30, 0.6), (35, 0.6), (40, 0.7), (45, 0.8), (50, 0.8)])
PLow = dict([(1, 0.8), (2, 0.8), (3, 0.6), (4, 0.4)])

mu_THigh = np.array([THigh.get(t, 0.0) for t in T_universe])     # T = 10, 15 are not in the set -> 0
mu_PLow = np.array([PLow[p] for p in P_universe])

R_T_P = rule_relation(mu_THigh, mu_PLow, mamdani)
print("R = THigh -> PLow  (Mamdani)")
print("T\\P   ", P_universe)
for t, row in zip(T_universe, R_T_P):
    print(f"{t:3d}   ", row)

table_10_1 = np.array([[0.2, 0.2, 0.2, 0.2],
                       [0.4, 0.4, 0.4, 0.4],
                       [0.6, 0.6, 0.6, 0.4],
                       [0.6, 0.6, 0.6, 0.4],
                       [0.7, 0.7, 0.6, 0.4],
                       [0.8, 0.8, 0.6, 0.4],
                       [0.8, 0.8, 0.6, 0.4]])
assert np.allclose(R_T_P[2:], table_10_1)       # rows 20..50 match lecture Table 10.1
assert np.allclose(R_T_P[:2], 0)                # rows 10 and 15 are all zeros (not printed in the lecture)

# %%
# Same rule, Larsen instead of Mamdani: min "clips", product "scales"
R_larsen = rule_relation(mu_THigh, mu_PLow, larsen)
print("Larsen (product)")
print(R_larsen[2:])
print("\nDifference  Mamdani - Larsen (rows 20..50)")
print(R_T_P[2:] - R_larsen[2:])

fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
show_relation(R_T_P[2:], T_universe[2:], P_universe, "Mamdani", axs[0])
show_relation(R_larsen[2:], T_universe[2:], P_universe, "Larsen", axs[1])
for ax in axs:
    ax.set_xlabel("pressure"); ax.set_ylabel("temperature")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Worked example 2 (lecture 13.1): Zadeh max-min rule
#     R_MM = (A x B)  U  (not A x Y)

# %%
Xs = ["a", "b", "c", "d"]
Ys = [1, 2, 3, 4]
muA = np.array([0.0, 0.8, 0.6, 1.0])
muB = np.array([0.2, 1.0, 0.8, 0.0])

AxB = np.minimum.outer(muA, muB)                        # Table 13.1
notA_x_Y = np.outer(1 - muA, np.ones(len(Ys)))          # Table 13.2  (mu_Y = 1 everywhere)
R_MM = np.maximum(AxB, notA_x_Y)                        # Table 13.3

print("A x B (13.1):\n", AxB)
print("not A x Y (13.2):\n", notA_x_Y)
print("R_MM (13.3):\n", R_MM)

assert np.allclose(AxB, [[0, 0, 0, 0], [.2, .8, .8, 0], [.2, .6, .6, 0], [.2, 1, .8, 0]])
assert np.allclose(notA_x_Y, [[1, 1, 1, 1], [.2, .2, .2, .2], [.4, .4, .4, .4], [0, 0, 0, 0]])
assert np.allclose(R_MM, [[1, 1, 1, 1], [.2, .8, .8, .2], [.4, .6, .6, .4], [.2, 1, .8, 0]])
# Same result from the one-line implication function:
assert np.allclose(R_MM, rule_relation(muA, muB, zadeh_maxmin))

# Why is row 'a' all ones?  mu_A(a) = 0, the antecedent is false -> entailment rules say "true".

# %% [markdown]
# ### Worked example 3 (lecture 13.2): IF x is A THEN y is B ELSE y is C
#     R = (A x B)  U  (not A x C)
# Hand check of entry (a, 1):  max{ min(0, 0.2), min(1, 0) } = max{0, 0} = 0

# %%
muC = np.array([0.0, 0.4, 1.0, 0.8])

notA_x_C = np.minimum.outer(1 - muA, muC)               # Table 13.4
R_ITE = np.maximum(AxB, notA_x_C)                       # Table 13.5 (corrected)

print("not A x C (13.4):\n", notA_x_C)
print("IF-THEN-ELSE relation (13.5):\n", R_ITE)

assert np.allclose(notA_x_C, [[0, .4, 1, .8], [0, .2, .2, .2], [0, .4, .4, .4], [0, 0, 0, 0]])

# NOTE FOR THE INSTRUCTOR: lecture Table 13.5 prints 0.2 in the cell (a, 1).
# The correct value is 0 because  max(min(0.0, 0.2), min(1.0, 0.0)) = 0.
# Every other cell of the printed table is correct.
assert R_ITE[0, 0] == 0.0
printed_13_5 = np.array([[0.2, .4, 1, .8], [.2, .8, .8, .2], [.2, .6, .6, .4], [.2, 1, .8, 0]])
diff = np.argwhere(~np.isclose(R_ITE, printed_13_5))
print("\nCells where the printed Table 13.5 differs from the computed one:", [(Xs[i], Ys[j]) for i, j in diff])

# %%
# Compare ALL implication models on the same rule (A, B from 13.1)
fig, axs = plt.subplots(2, 4, figsize=(15, 6.8))
for ax, (name, f) in zip(axs.ravel(), MODELS.items()):
    show_relation(rule_relation(muA, muB, f), Xs, Ys, name, ax)
plt.suptitle("IF x is A THEN y is B  -  same A, B, eight different models")
plt.tight_layout(); plt.show()

# Row 'a' (antecedent = 0): coupled models give ~0, entailment models give high values.
print("Row a  (mu_A(a) = 0)")
for name, f in MODELS.items():
    print(f"  {name:18s}", rule_relation(muA, muB, f)[0])

# %%
# Goguen by hand for the same A, B, then verify
# row b (a=0.8): b=.2 -> .2/.8 = 0.25 ; b=1 -> 1 ; b=.8 -> 1 (a<=b) ; b=0 -> 0
# row c (a=0.6): b=.2 -> .2/.6 = 0.33 ; 1 ; 1 ; 0
# row d (a=1.0): b=.2 -> 0.2 ; 1 ; 0.8 ; 0
R_G = rule_relation(muA, muB, goguen)
print("Goguen relation:\n", R_G)
assert np.allclose(R_G[1], [0.25, 1, 1, 0])
assert np.allclose(R_G[2], [0.2 / 0.6, 1, 1, 0])
assert np.allclose(R_G[3], [0.2, 1, 0.8, 0])
print("Row a depends on the a = 0 convention: goguen(0, b) =", goguen(0.0, 0.2),
      "(with a convention of 0 it would be", goguen(0.0, 0.2, a_zero_value=0.0), ")")

# %% [markdown]
# ## Part 5: Fuzzy inference (lecture 14)
# Classical patterns: Modus Ponens (P, P=>Q |- Q), Modus Tollens (P=>Q, not Q |- not P).
# Fuzzy version: the fact may be only SIMILAR to the premise, so we compose the fact with R.
#     GMP:  B' = A' o R        mu_B'(y) = max_x min[ mu_A'(x), R(x,y) ]
#     GMT:  A' = B' o R        mu_A'(x) = max_y min[ mu_B'(y), R(x,y) ]

# %%
def gmp(muA_prime, R):
    """Generalized Modus Ponens: from fact A' and rule R get B'."""
    return np.max(np.minimum(np.asarray(muA_prime, float)[:, None], R), axis=0)


def gmt(muB_prime, R):
    """Generalized Modus Tollens: from fact B' and rule R get A'. (composition with R transpose)"""
    return np.max(np.minimum(np.asarray(muB_prime, float)[None, :], R), axis=1)


R_rule = rule_relation(muA, muB, mamdani)       # rule: IF x is A THEN y is B (Mamdani) = A x B
print("R (Mamdani):\n", R_rule)

# GMP worked example (slide 15): A' = (0, 0.7, 0.5, 0.9)
A_prime = np.array([0.0, 0.7, 0.5, 0.9])
B_prime = gmp(A_prime, R_rule)
print("\nGMP:  B' =", B_prime)
# Hand check for y = 2: max{min(0,0), min(.7,.8), min(.5,.6), min(.9,1)} = max{0,.7,.5,.9} = 0.9
assert np.allclose(B_prime, [0.2, 0.9, 0.8, 0.0])

# A weaker fact gives a weaker conclusion; the exact fact A' = A gives back B (here max A = 1)
print("GMP with A' = A:", gmp(muA, R_rule), " (B is", muB, ")")
assert np.allclose(gmp(muA, R_rule), muB)

# GMT worked example (slide 16): B' = (0.1, 0.9, 0.7, 0)
B_prime2 = np.array([0.1, 0.9, 0.7, 0.0])
A_prime2 = gmt(B_prime2, R_rule)
print("\nGMT:  A' =", A_prime2)
# Hand check for x = d: max{min(.1,.2), min(.9,1), min(.7,.8), min(0,0)} = 0.9
assert np.allclose(A_prime2, [0.0, 0.8, 0.6, 0.9])

# %%
# GMP is a max-min composition: same as treating A' as a 1 x n relation
from_matrix = np.max(np.minimum(A_prime[:, None], R_rule), axis=0)
assert np.allclose(from_matrix, B_prime)

# Does the model matter for inference?  Same fact, different rule models
print("GMP with A' = (0, 0.7, 0.5, 0.9) for different models")
for name, f in MODELS.items():
    print(f"  {name:18s} B' =", gmp(A_prime, rule_relation(muA, muB, f)))

# %% [markdown]
# ### Application: temperature -> fan speed (Mamdani rule, crisp fact)
#     Rule: IF temperature is Hot THEN fan speed is Fast      Fact: temperature = 35

# %%
def tri(x, a, b, c):
    """Triangular membership function (a <= b <= c); a = b or b = c gives a shoulder."""
    x = np.asarray(x, float)
    left = np.ones_like(x) if b == a else (x - a) / (b - a)
    right = np.ones_like(x) if c == b else (c - x) / (c - b)
    return np.clip(np.minimum(left, right), 0, 1)


def singleton(universe, value):
    """Crisp fact 'x = value' as a fuzzy set: 1 at the value, 0 elsewhere."""
    s = np.zeros_like(universe, dtype=float)
    s[np.argmin(np.abs(universe - value))] = 1.0
    return s


temp = np.linspace(0, 50, 101)         # 0.5 degree step
speed = np.linspace(0, 100, 101)
hot = tri(temp, 25, 40, 50)             # A : Hot
fast = tri(speed, 50, 80, 100)          # B : Fast


def infer_fan(t, impl=mamdani):
    """GMP with a crisp temperature. Returns (firing strength, B')."""
    R = rule_relation(hot, fast, impl)
    B_p = gmp(singleton(temp, t), R)
    return float(np.interp(t, temp, hot)), B_p


fs35, B35 = infer_fan(35)
print("firing strength at 35 C =", round(fs35, 3))                 # 0.667
assert np.isclose(fs35, 2 / 3, atol=1e-3)
# For a crisp fact and the Mamdani rule: B' = min(firing strength, Fast)  ->  the Fast triangle is CLIPPED
assert np.allclose(B35, np.minimum(fs35, fast), atol=1e-2)

_, B35_larsen = infer_fan(35, larsen)                              # Larsen: B' = firing strength * Fast -> SCALED
assert np.allclose(B35_larsen, fs35 * fast, atol=1e-2)

fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
axs[0].plot(temp, hot); axs[0].axvline(35, ls="--", c="r"); axs[0].axhline(fs35, ls=":", c="gray")
axs[0].set_title(f"A: Hot - at 35 C mu = {fs35:.2f}"); axs[0].set_xlabel("temperature")
axs[1].plot(speed, fast); axs[1].set_title("B: Fast"); axs[1].set_xlabel("fan speed")
axs[2].plot(speed, fast, "--", label="Fast"); axs[2].fill_between(speed, B35, alpha=0.5, label="B' (Mamdani)")
axs[2].set_title("Mamdani: clipped"); axs[2].legend(); axs[2].set_xlabel("fan speed")
axs[3].plot(speed, fast, "--", label="Fast"); axs[3].fill_between(speed, B35_larsen, alpha=0.5, color="C1", label="B' (Larsen)")
axs[3].set_title("Larsen: scaled"); axs[3].legend(); axs[3].set_xlabel("fan speed")
for ax in axs:
    ax.grid(True)
plt.tight_layout(); plt.show()

# %%
# Try different facts: temp = 28 and temp = 45 (and 20, which is below the Hot range)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(speed, fast, "k--", label="Fast")
for t in (20, 28, 35, 45):
    fs, Bp = infer_fan(t)
    ax.plot(speed, Bp, label=f"temp = {t}  (firing {fs:.2f})")
    print(f"temp = {t:2d} C  ->  firing strength = {fs:.3f},  max(B') = {Bp.max():.3f}")
ax.set_xlabel("fan speed"); ax.set_ylabel("membership"); ax.grid(True); ax.legend()
ax.set_title("The hotter it is, the higher the Fast curve is allowed to reach")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Take-home task: smart fan controller (same task as the last slide)
# Rule: IF temperature is Hot THEN fan speed is Fast
#   Hot  = {(20,0.2), (25,0.5), (30,0.8), (35,1)}
#   Fast = {(30,0.3), (60,0.7), (90,1)}
# 1. Build the rule relation by hand with Mamdani, Larsen and Zadeh max-min; verify with NumPy.
# 2. Fact A' = (0.1, 0.4, 0.7, 0.9): use GMP with Mamdani to compute B'.
# 3. Fact B' = (0.2, 0.6, 0.8): use GMT with Mamdani to compute A'.
# 4. At 30 C T(Hot) = 0.8 and for 60 % speed T(Fast) = 0.7: compute not P, P and Q, P or Q, P => Q, P = Q.
# 5. Explain why Mamdani and Zadeh max-min differ in the row T = 20.

# %%
# ----------------------------- INSTRUCTOR SOLUTIONS -----------------------------
hot_t = np.array([0.2, 0.5, 0.8, 1.0])
fast_s = np.array([0.3, 0.7, 1.0])

R_mam = rule_relation(hot_t, fast_s, mamdani)
R_lar = rule_relation(hot_t, fast_s, larsen)
R_zmm = rule_relation(hot_t, fast_s, zadeh_maxmin)
print("1) Mamdani:\n", R_mam, "\n   Larsen:\n", R_lar, "\n   Zadeh max-min:\n", R_zmm)

print("2) GMP  B' =", gmp([0.1, 0.4, 0.7, 0.9], R_mam))     # [0.3 0.7 0.9]
print("3) GMT  A' =", gmt([0.2, 0.6, 0.8], R_mam))          # [0.2 0.5 0.8 0.8]

p, q = 0.8, 0.7
print("4) not P =", round(float(f_not(p)), 2), " P and Q =", float(f_and(p, q)), " P or Q =", float(f_or(p, q)),
      " P => Q =", float(f_imp(p, q)), " P = Q =", round(float(f_eq(p, q)), 2))

# 5. Row T = 20 has Hot(20) = 0.2 (antecedent almost false).
#    Mamdani (coupled): min(0.2, b) -> small values (0.2, 0.2, 0.2): the rule barely fires.
#    Zadeh max-min (entailment): max(1 - 0.2, min(0.2, b)) = 0.8: a false antecedent makes the rule "true".
print("5) row T=20  Mamdani:", R_mam[0], " Zadeh max-min:", R_zmm[0])
assert np.allclose(R_mam[0], 0.2) and np.allclose(R_zmm[0], 0.8)
