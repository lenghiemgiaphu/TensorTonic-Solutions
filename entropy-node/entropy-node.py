import numpy as np
import math

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    y = np.asarray(y)
    _, counts = np.unique(y, return_counts=True)
    probs = counts / y.size

    entropy = -np.sum(probs * np.log2(probs))
    return float(entropy)

    pass