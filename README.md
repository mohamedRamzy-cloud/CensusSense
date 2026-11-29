
# 💰 Adult Income Prediction — ML Web App

A production-style machine learning project that predicts whether an individual's annual income exceeds **$50K/year** using the U.S. Census Income dataset (1994).

This project includes:

* End-to-end ML pipeline
* Feature engineering & imbalance handling
* Model training using LightGBM
* **Interactive Streamlit web app**
* What-if scenario analysis
* Model evaluation dashboard

---

## 🚀 Live Features

### 🧠 1. Income Prediction

* Predicts whether income is `<=50K` or `>50K`
* Shows prediction confidence
* Probability visualization (Gauge + Bar charts)

---

### 📊 2. Model Evaluation Dashboard

* ROC-AUC Score
* Confusion Matrix
* Classification Report
* ROC Curve visualization
* Accuracy & F1-score metrics

---

### 🔄 3. What-If Analysis (Advanced Feature)

Simulates how changes affect income prediction:

Examples:

* Increasing working hours
* Changing education level
* Switching occupation
* Changing marital status
* Self-employment scenarios

---

## 🖥️ App Preview

Run locally using Streamlit:

```bash id="app1"
streamlit run app.py
```

---

## 📁 Project Structure

```id="app2"
adult-income-ml/
├── data/               # Dataset (adult.csv)
├── models/             # Trained LightGBM model
├── outputs/            # Plots & evaluation results
├── src/
│   ├── preprocess.py   # Data cleaning & preprocessing
│   ├── features.py     # Feature selection
│   ├── oversample.py   # Class imbalance handling
│   └── model.py        # Training & evaluation logic
├── train.py            # Training pipeline
├── predict.py          # CLI inference + what-if analysis
├── app.py              # 🚀 Streamlit Web App
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation & Setup

### 1. Clone repository

```bash id="app3"
git clone https://github.com/mohamed-ramzyHenash/adult-income-ml.git
cd adult-income-ml
```

---

### 2. Create virtual environment

```bash id="app4"
python -m venv .venv
```

Activate:

**Windows**

```bash id="app5"
.venv\Scripts\activate
```

**Mac/Linux**

```bash id="app6"
source .venv/bin/activate
```

---

### 3. Install dependencies

```bash id="app7"
pip install -r requirements.txt
```

---

### 4. Add dataset

Download from Kaggle:

[https://www.kaggle.com/datasets/mosapabdelghany/adult-income-prediction-dataset](https://www.kaggle.com/datasets/mosapabdelghany/adult-income-prediction-dataset)

Place it here:

```id="app8"
data/adult.csv
```

---

## 🚀 Run the Project

### 🔥 Train model

```bash id="app9"
python train.py --data data/adult.csv
```

---

### 🔮 Run CLI prediction

```bash id="app10"
python predict.py
```

---

### 🌐 Run Streamlit Web App

```bash id="app11"
streamlit run app.py
```

---

## 🧠 Machine Learning Pipeline

| Step                | Description                         |
| ------------------- | ----------------------------------- |
| Data Cleaning       | Handle missing values (`?` → NaN)   |
| Feature Engineering | Encoding categorical variables      |
| Outlier Handling    | IQR-based capping                   |
| Encoding            | Label + One-Hot Encoding            |
| Feature Selection   | Random Forest importance            |
| Class Imbalance     | Oversampling strategy               |
| Model               | LightGBM Classifier                 |
| Evaluation          | ROC-AUC, F1-score, Confusion Matrix |

---

## 📊 Model Performance

| Metric          | Score      |
| --------------- | ---------- |
| ROC-AUC         | **0.8897** |
| Accuracy        | ~0.79      |
| F1 Score (>50K) | ~0.66      |
| Recall (>50K)   | ~0.84      |

---

## 📈 Key Insights

* Higher working hours → higher income probability
* Education level strongly affects predictions
* Occupation type is a major driver of income
* Model performs well on ranking (high ROC-AUC)
* Minor class imbalance still affects precision

---

## 🔮 What-If Analysis Examples

| Scenario             | Effect               |
| -------------------- | -------------------- |
| 60–80 hours/week     | ↑ Income probability |
| Higher education     | Slight increase      |
| Exec-managerial role | Strong increase      |
| Self-employed        | Moderate effect      |

---

## 📓 Kaggle Notebook (Experimentation)

Full experimental notebook:

🔗 [https://www.kaggle.com/code/m0hamedramzy/adult-income-ml-project](https://www.kaggle.com/code/m0hamedramzy/adult-income-ml-project)

Includes:

* EDA
* Feature engineering experiments
* Model training iterations
* Visualization
* What-if analysis

---

## 🛠 Tech Stack

* Python 3.10+
* pandas, numpy
* scikit-learn
* LightGBM
* Streamlit
* Plotly
* matplotlib, seaborn

---

## 🚀 Future Improvements

* SMOTE instead of manual oversampling
* Hyperparameter tuning (Optuna)
* Model explainability (SHAP values)
* Deploy on Render / Railway
* Add Docker support
* Add login system + user history

---

## ⭐ Project Highlights

✔ End-to-end ML pipeline
✔ Production-style architecture
✔ Interactive Streamlit web app
✔ Real-time prediction + simulation
✔ Data science + engineering combined

---

## 👨‍💻 Author

Mohamed Ramzy
AI Engineering Student — Faculty of Computers & Information

---

## ⭐ If you like this project

Give it a ⭐ on GitHub to support!



---

