

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2


def get_top_features(X: pd.DataFrame, y: pd.Series, n: int = 20) -> list:
    """
    Returns the top N features using Random Forest importance scores.
    """
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    rf.fit(X, y)

    feat_imp = pd.Series(rf.feature_importances_, index=X.columns)
    top_feats = feat_imp.nlargest(n).index.tolist()
    return top_feats


def chi2_scores(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Returns Chi2 scores for all features.
    """
    selector = SelectKBest(score_func=chi2, k='all')
    selector.fit(X, y)
    scores = pd.DataFrame({
        'Feature': X.columns,
        'Chi2 Score': selector.scores_
    }).sort_values('Chi2 Score', ascending=False)
    return scores
