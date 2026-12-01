import gc
import numpy as np

def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) // 1024

x = np.random.default_rng(0).random(1_000_000)  # float64, 7.6 MiB
start = rss_mb()
for _ in range(50):
    np.unique(x)
    gc.collect()
print(f"numpy {np.__version__}: RSS grew {rss_mb() - start} MiB after 50 calls of np.unique on a 7.6 MiB float64 array")
