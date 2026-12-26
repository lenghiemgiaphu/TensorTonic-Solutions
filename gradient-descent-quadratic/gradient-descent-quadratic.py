def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Write code here
    #the derivative is 2ax + b => gradient  = 2ax + b
    x = float(x0)
    for _ in range(steps):
        gradient = 2 * a *  x + b
        x = x - lr * gradient #learning rate
    return float(x)
    pass