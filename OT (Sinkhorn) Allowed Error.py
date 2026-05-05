import numpy as np
import matplotlib.pyplot as plt


# NEED TO CALCULATE C_i,j = ||x_i-y_j||^2
def cost_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x2 = np.sum(x ** 2, axis=0)
    y2 = np.sum(y ** 2, axis=0)
    return x2[:, None] + y2[None, :] - 2 * x.T @ y


def sinkhorn(a: np.ndarray, b: np.ndarray, C: np.ndarray, epsilon: float, allowed_error: float) -> np.ndarray:
    n = a.shape[0]
    m = b.shape[0]
    u = np.ones(n, dtype=float)
    v = np.ones(m, dtype=float)
    K = np.exp(-C / epsilon)
    max_error = np.inf

    while max_error > allowed_error:
        u = a / (np.matmul(K, v))
        v = b / (np.matmul(K.T, u))

        u_temp = u[:, None]
        v_temp = v[None, :]
        P = (u_temp * K) * v_temp

        error_a = np.linalg.norm(P.sum(axis=1) - a, 1)
        error_b = np.linalg.norm(P.sum(axis=0) - b, 1)
        max_error = max(error_a, error_b)

    u = u[:, None]
    v = v[None, :]
    P = (u * K) * v
    return P


def _H(P: np.ndarray) -> np.ndarray:
    H = -np.sum(P * np.log(P + 1e-10))
    return H


def plot(X: np.ndarray, Y: np.ndarray, a: np.ndarray, b: np.ndarray, P: None | np.ndarray) -> None:
    # plt.figure(figsize=(10, 10))
    plt.scatter(X[0], X[1], c='blue', label='Cloud 1', edgecolors='black', s=a * len(a) * 200)
    plt.scatter(Y[0], Y[1], c='red', label='Cloud 2', edgecolors='black', s=b * len(b) * 200)
    plt.axis("off")

    if P is not None:
        for i in range(len(a)):
            for j in range(len(b)):
                if P[i, j] != 0:
                    plt.plot([X[0, i], Y[0, j]], [X[1, i], Y[1, j]], c='black', alpha=P[i, j] / np.max(P))
        plt.savefig("high_resolution_plot.png", dpi=1200, bbox_inches='tight')

    plt.show()


def main() -> None:
    n = 40
    m = 55
    epsilon = 0.05  # should be negative

    X = np.random.normal(loc=0.0, scale=1.0, size=(2, n)) * 1.5
    Y = np.random.normal(loc=0.0, scale=1.0, size=(2, m)) * 0.5

    normalize = lambda a: a / np.sum(a)
    a = normalize(np.random.rand(n))
    b = normalize(np.random.rand(m))

    C = cost_matrix(X, Y)
    P = sinkhorn(a, b, C, epsilon, allowed_error=0.005)
    H = _H(P)

    cost = np.sum(P * C) - epsilon * H
    print("Total cost:", round(cost, 4))

    plot(X, Y, a, b, None)
    plot(X, Y, a, b, P)


if __name__ == "__main__":
    main()