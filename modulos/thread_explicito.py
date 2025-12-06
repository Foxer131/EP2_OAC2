import threading
import numpy as np

def apply_kernel(img, kernel, comeco, fim, out):
    w = img.shape[1]
    for i in range(comeco, fim):
        for j in range(1, w-1):
            acc = 0.0
            for ki in range(-1, 2):
                for kj in range(-1, 2):
                    acc += img[i + ki, j + kj] * kernel[ki + 1, kj + 1]
            out[i, j] = acc
    return acc

def thread_explicito(img, kernel, num_threads=4):
    threads = []
    out = np.zeros_like(img, dtype=np.float32)
    h, w = img.shape
    por_thread = (h - 2) // num_threads

    for i in range(num_threads):
        comeco = 1 + i * por_thread
        fim = comeco + por_thread if i != num_threads - 1 else h - 1
        t = threading.Thread(target=apply_kernel, args=(img, kernel, comeco, fim,  out))
        t.start()
        threads.append(t)

    for thread in threads:
        thread.join()
        
    return out
