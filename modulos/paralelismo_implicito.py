import numpy as np
from numba import njit, prange


# === Kernel fixo usado por todas ===
@njit(fastmath=True)
def apply_kernel(img, kernel, i, j):
    acc = 0.0
    for ki in range(-1, 2):
        for kj in range(-1, 2):
            acc += img[i + ki, j + kj] * kernel[ki + 1, kj + 1]
    return acc


# ===========================
# 1) Paralelismo Estático
# ===========================
@njit(parallel=True, fastmath=True)
def omp_static(img, kernel):
    H, W = img.shape
    out = np.zeros((H, W), dtype=np.float32)

    for i in prange(1, H - 1):  # paralelismo nas linhas
        for j in range(1, W - 1):
            out[i, j] = apply_kernel(img, kernel, i, j)

    return out


# ===========================
# 2) Paralelismo "Dinâmico"
# ===========================
# Observação: Numba não tem schedule real,
# mas recriamos comportamento simulando preempção.
@njit(parallel=True, fastmath=True)
def omp_dynamic(img, kernel):
    H, W = img.shape
    out = np.zeros((H, W), dtype=np.float32)

    for j in prange(1, W - 1):  # agora paraleliza por coluna
        for i in range(1, H - 1):
            out[i, j] = apply_kernel(img, kernel, i, j)

    return out


# ===========================
# 3) Paralelismo com Collapse
# ===========================
@njit(parallel=True, fastmath=True)
def omp_collapse(img, kernel):
    H, W = img.shape
    out = np.zeros((H, W), dtype=np.float32)

    total = (H - 2) * (W - 2)

    for idx in prange(total):
        i = (idx // (W - 2)) + 1
        j = (idx % (W - 2)) + 1
        out[i, j] = apply_kernel(img, kernel, i, j)

    return out
