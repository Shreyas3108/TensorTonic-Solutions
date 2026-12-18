import numpy as np

def stratified_split(X: list, y: list,
                     test_size: float = 0.2,
                     seed: int = 42) -> dict:

    rng = np.random.default_rng(seed)

    X = np.asarray(X)
    y = np.asarray(y)

    train_idx = []
    test_idx = []

    for label in np.unique(y):

        idx = np.where(y == label)[0]
        rng.shuffle(idx)

        n_length = round(len(idx) * test_size)

        if len(idx) > 1:
            n_length = min(n_length, len(idx) - 1)

        test_idx.extend(idx[:n_length])
        train_idx.extend(idx[n_length:])

    train_idx.sort()
    test_idx.sort()

    return {
        "X_train": X[train_idx],
        "X_test": X[test_idx],
        "y_train": y[train_idx],
        "y_test": y[test_idx]
    }