def sci(x):
    """Format LaTeX : 10^k, ou m × 10^k (à utiliser entre des $)."""
    m, k = f"{x:e}".split("e")
    m, k = float(m), int(k)
    if m == 1:
        return rf"10^{{{k}}}"
    return rf"{m:g}\times 10^{{{k}}}"