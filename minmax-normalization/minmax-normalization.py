import numpy as np

def minmax_scale(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns a floating-point NumPy array matching the shape of X.
    """
    # Write code here
    X = np.array(X) 
    Xmin = np.min(X , axis = axis , keepdims = True) 
    Xmax = np.max(X , axis = axis , keepdims = True) 

    den = Xmax - Xmin 
    num = X-Xmin
    den = np.where(den == 0 , eps , den)
    np.where(num == 0 , eps , den)

    return num/den    
    
    pass