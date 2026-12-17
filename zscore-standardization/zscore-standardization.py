import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    # Write code here
    X = np.asarray(X)
    u = np.mean(X , axis = axis , keepdims = True) 
    u = np.where(u == 0 ,eps , u)
    sigma = np.std(X , axis = axis , keepdims = True) 
    sigma = np.where(sigma == 0 ,eps , sigma)
    return (X - u)/sigma 
    pass