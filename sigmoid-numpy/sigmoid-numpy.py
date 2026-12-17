import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    if isinstance(x,list): 
        x = np.asarray(x , dtype = float)
        return np.asarray([1/(1 + np.exp(-i)) for i in x] , dtype = float)
    else : 
        return np.asarray([1/(1+ np.exp(-x))] , dtype = float)
    pass