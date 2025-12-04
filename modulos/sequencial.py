import numpy as np

def sequencial(img, kernel):
    h, w = img.shape
    out = np.zeros_like(img, dtype=np.float32)

    for i in range(1, h-1):
        for j in range(1, w-1):
            acc = 0.0
            for ki in range(-1, 2):
                for kj in range(-1, 2):
                    acc += img[i + ki, j + kj] * kernel[ki + 1, kj + 1]
            out[i, j] = acc
    return out