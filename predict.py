

import pandas as pd
from src.model import load_model


LABEL_MAP = {0: "<=50K", 1: ">50K"}


def predict_single(model, sample: dict) -> dict:
    df = pd.DataFrame([sample])
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0]
    return {
        "Predicted Class": LABEL_MAP[int(pred)],
        "P(<=50K)": f"{proba[0]*100:.2f}%",
        "P(>50K)": f"{proba[1]*100:.2f}%",
    }


def what_if_analysis(model, base: dict, scenarios: list[dict]) -> pd.DataFrame:
    results = []
    for i, overrides in enumerate(scenarios):
        sample = {**base, **overrides}
        result = predict_single(model, sample)
        result["Scenario"] = i
        result["Changes"] = str(overrides) if overrides else "Base"
        results.append(result)
    return pd.DataFrame(results)


if __name__ == "__main__":
    model = load_model("models/lgbm_model.pkl")

    base = {
        'fnlwgt': 120000,
        'age': 35,
        'marital.status_Married-civ-spouse': 1,
        'education.num': 13,
        'hours.per.week': 40,
        'marital.status_Never-married': 0,
        'relationship_Own-child': 0,
        'occupation_Exec-managerial': 1,
        'relationship_Not-in-family': 0,
        'occupation_Other-service': 0,
        'workclass_Self-emp-inc': 0,
        'relationship_Unmarried': 0,
        'sex': 1,
        'relationship_Wife': 0,
        'occupation_Prof-specialty': 0,
        'occupation_Handlers-cleaners': 0,
        'relationship_Other-relative': 0,
        'marital.status_Separated': 0,
        'occupation_Machine-op-inspct': 0,
        'marital.status_Widowed': 0
    }

    scenarios = [
        {},                                                                                 # Base case
        {'hours.per.week': 60},                                                             # More hours
        {'education.num': 16},                                                              # Higher education
        {'occupation_Exec-managerial': 0, 'occupation_Prof-specialty': 1},                 # Different occupation
        {'hours.per.week': 50, 'education.num': 16,                                        # Combined changes
         'occupation_Exec-managerial': 0, 'occupation_Prof-specialty': 1},
    ]

    df_results = what_if_analysis(model, base, scenarios)
    print("\n🔮 What-If Analysis Results:")
    print(df_results.to_string(index=False))
