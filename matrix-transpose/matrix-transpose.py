import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    i , j = len(A) , len(A[0])
    m = np.full((j , i) , 0)
    for row in range(i): 
        for col in range(j) : 
            m[col][row] = A[row][col]
    return m 
    pass
