
import argparse
import os
from sklearn.model_selection import train_test_split

from src.preprocess import preprocess
from src.features import get_top_features
from src.oversample import manual_oversample
from src.model import train, evaluate, save_model


def main(data_path: str):
    print("=" * 50)
    print("Loading & Preprocessing data...")
    X, y = preprocess(data_path)

    print("\nSelecting top 20 features...")
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    top_feats = get_top_features(X_train_full, y_train_full, n=20)
    X_train = X_train_full[top_feats]
    X_test = X_test[top_feats]

    print(f"\n  Handling class imbalance...")
    X_resampled, y_resampled = manual_oversample(X_train, y_train_full)

    print("\n Training LightGBM model...")
    model = train(X_resampled, y_resampled)

    print("\n Evaluating model...")
    evaluate(model, X_test, y_test)

    os.makedirs("models", exist_ok=True)
    save_model(model, "models/lgbm_model.pkl")
    print("\n Pipeline complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/adult.csv", help="Path to dataset CSV")
    args = parser.parse_args()
    main(args.data)
