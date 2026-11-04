# %% [markdown]
# # Section 5 - Fuzzy Relations
# AI425 Soft Computing - 4th Year AI
# Requirements: pip install numpy matplotlib   (no scikit-fuzzy needed here)

# %%
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## Part 1: Crisp relations (Cartesian product, union, intersection, complement)

# %%
A = [1, 2, 3, 4]
B = [3, 5, 7]

# Cartesian product A x B  (|A| * |B| = 12 pairs)
product = [(a, b) for a in A for b in B]
print("|A x B| =", len(product))

# Relation R: b = a + 1  -> a subset of A x B
R_pairs = [(a, b) for (a, b) in product if b == a + 1]
print("R =", R_pairs)

# Boolean matrix of R
R_crisp = np.array([[1 if (a, b) in R_pairs else 0 for b in B] for a in A])
print(R_crisp)

# %%
# Entrywise operations on two crisp relations over the same universes
R1 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
S1 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

print("Union (max):\n", np.maximum(R1, S1))
print("Intersection (min):\n", np.minimum(R1, S1))
print("Complement of R:\n", 1 - R1)

# %% [markdown]
# ## Part 2: Max-min composition (crisp and fuzzy)

# %%
def max_min(R, S):
    """mu_RoS(x,z) = max_y min( mu_R(x,y), mu_S(y,z) )"""
    R, S = np.asarray(R, float), np.asarray(S, float)
    assert R.shape[1] == S.shape[0], "Inner dimensions must match (the middle universe Y)"
    T = np.zeros((R.shape[0], S.shape[1]))
    for i in range(R.shape[0]):
        for j in range(S.shape[1]):
            T[i, j] = max(min(R[i, k], S[k, j]) for k in range(R.shape[1]))
    return T


def max_min_vectorized(R, S):
    """Same result, NumPy broadcasting (fast version)."""
    R, S = np.asarray(R, float), np.asarray(S, float)
    return np.max(np.minimum(R[:, :, None], S[None, :, :]), axis=1)


# Crisp example from the lecture: X = Y = {1,3,5}, R: y = x+2, S: x < y
Rc = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
Sc = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
print("Crisp R o S:\n", max_min(Rc, Sc).astype(int))   # only (1,5) = 1

# %%
# Fuzzy example (lecture 6.3)
R = np.array([[0.5, 0.1], [0.2, 0.9], [0.8, 0.6]])
S = np.array([[0.6, 0.4, 0.7], [0.5, 0.8, 0.9]])
T = max_min(R, S)
print(T)
assert np.allclose(T, max_min_vectorized(R, S))
assert np.allclose(T, [[0.5, 0.4, 0.5], [0.5, 0.8, 0.9], [0.6, 0.6, 0.7]])

# %%
# Application: plants -> diseases -> symptoms (lecture 6.4)
R_pd = np.array([[0.6, 0.6, 0.9, 0.8],
                 [0.1, 0.2, 0.9, 0.8],
                 [0.9, 0.3, 0.4, 0.8],
                 [0.9, 0.8, 0.4, 0.2]])
S_ds = np.array([[0.1, 0.2, 0.7, 0.9],
                 [1.0, 1.0, 0.4, 0.6],
                 [0.0, 0.0, 0.5, 0.9],
                 [0.9, 1.0, 0.8, 0.2]])
print(max_min(R_pd, S_ds))   # matches Table 6.8

# %%
# Heatmap helper to visualise relation matrices
def show_relation(M, rows, cols, title, ax=None):
    ax = ax or plt.gca()
    im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] > 0.6 else "black")
    ax.set_title(title)
    return im


fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
show_relation(R, ["x1", "x2", "x3"], ["y1", "y2"], "R (X to Y)", axs[0])
show_relation(S, ["y1", "y2"], ["z1", "z2", "z3"], "S (Y to Z)", axs[1])
show_relation(T, ["x1", "x2", "x3"], ["z1", "z2", "z3"], "R o S (X to Z)", axs[2])
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Part 3: Fuzzy relation from two fuzzy sets (fuzzy Cartesian product)

# %%
muA = np.array([0.2, 0.7, 0.4])     # a1, a2, a3
muB = np.array([0.5, 0.6])          # b1, b2

AxB = np.minimum.outer(muA, muB)    # mu(a,b) = min(muA(a), muB(b))
print(AxB)                          # [[.2 .2] [.5 .6] [.4 .4]]


