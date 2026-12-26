import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    A is variable
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    A = np.asarray(A) #A là mảng numpy
    N, M = A.shape # đặt N là hàng, M là cột
    result = np.zeros((M, N), dtype = A.dtype)
    for i in range(N): #swap
        for j in range(M):
            result[j, i] = A[i, j]
    return result
