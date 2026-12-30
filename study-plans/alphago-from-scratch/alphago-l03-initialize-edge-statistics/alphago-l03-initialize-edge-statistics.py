import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    """
    Returns: N as an int64 array; W, Q, and P as float64 arrays in a dictionary.
    """
    policy_logits = np.asarray(policy_logits, dtype = np.float64)
    legal_mask = np.asarray(legal_mask, dtype = bool)
    actions = policy_logits.shape[0]
    P = np.zeros(actions, dtype = np.float64)
    if np.any(legal_mask):
        legal_logits = policy_logits[legal_mask]
        m = np.max(legal_logits)
        exp_logits = np.exp(legal_logits - m)
        P[legal_mask] = exp_logits / np.sum(exp_logits)

    return {
        "N": np.zeros(actions, dtype=np.int64),
        "W": np.zeros(actions, dtype=np.float64),
        "Q": np.zeros(actions, dtype=np.float64),
        "P": P,
    }
    pass
