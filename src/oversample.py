
import numpy as np
import pandas as pd
from collections import Counter


def manual_oversample(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Randomly duplicates minority class samples until classes are balanced.

    Returns:
        X_resampled (np.ndarray), y_resampled (np.ndarray)
    """
    print("Before Oversampling:", Counter(y))

    minority_class = True
    X_minority = X[y == minority_class]

    n_to_add = int(sum(y == False) - sum(y == True))

    idx = np.random.choice(len(X_minority), n_to_add, replace=True)
    X_resampled = np.vstack([X.values, X_minority.iloc[idx].values])
    y_resampled = np.hstack([y.values, np.ones(n_to_add)])

    print("After Oversampling:", Counter(y_resampled))
    return X_resampled, y_resampled
