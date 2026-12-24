import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    # Your code here
    ma = np.max(scores)
    scores = np.exp(scores - ma)
    scores = scores/np.sum(scores)
    scores = np.log(scores)
    return scores