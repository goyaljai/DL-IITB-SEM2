import os

# transformers>=5 otherwise downloads optional "hub kernels" at run time (rate-limited, untrusted)
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
