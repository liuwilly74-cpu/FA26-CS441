"""Choose the inference and training device and numeric precision."""
DEVICES = ("auto", "cuda", "mps", "cpu")
PRECISIONS = ("auto", "float32", "bfloat16")


def resolve(device=None, precision=None):
    """Return (device, precision).

    bfloat16 is only chosen automatically on AVX512 CPUs. On other CPUs it is
    emulated and runs several times slower, and MPS results in bfloat16 are not
    used for reported numbers.
    """
    import torch
    device = device or "auto"
    precision = precision or "auto"
    if device not in DEVICES or precision not in PRECISIONS:
        raise ValueError(f"Unknown device {device!r} or precision {precision!r}")
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    if precision == "auto":
        avx512 = torch.backends.cpu.get_cpu_capability() == "AVX512"
        precision = "bfloat16" if device == "cpu" and avx512 else "float32"
    return device, precision


def add_arguments(parser):
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--precision", choices=PRECISIONS, default="auto")
