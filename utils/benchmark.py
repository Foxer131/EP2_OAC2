import time
import numpy as np

def benchmark(func, *args, repeat=10):
    warmup = func(*args)

    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        func(*args)
        end = time.perf_counter()
        times.append(end - start)

    return {
        "execucoes": times,
        "tempo_total": float(np.sum(times)),
        "media": float(np.mean(times)),
        "desvio_padrao": float(np.std(times)),
    }
