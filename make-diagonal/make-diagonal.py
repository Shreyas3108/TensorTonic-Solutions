import numpy as np

def make_diagonal(v):
    size = len(v)
    matrix = []
    for i in range(size):
        row = []
        for j in range(size):
            if i == j:
                row.append(v[i])
            else:
                row.append(0)
        matrix.append(row)
    return np.array(matrix)
