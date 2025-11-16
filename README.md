# Spaceship Titanic – Machine Learning Pipeline

This repository contains the Python scripts I used to train and generate predictions for the Kaggle **Spaceship Titanic** competition.
The goal is to predict whether a passenger was *Transported* or not based on demographic, spending, and travel details.

The project uses a complete ML workflow involving preprocessing, dimensionality reduction, hyperparameter tuning, and gradient-boosted decision trees.

---

## 📂 Project Structure

```
.
│── main.py        # Training the model using a full preprocessing + PCA + XGBoost pipeline
│── test.py        # Loading the trained model and generating submission.csv
│── README.md
│── spaceship_titanic
│── submission.csv         #submission for kaggles
│── data/         # datasets
│    ├── train.csv
│    └── test.csv
```

---

## ⚙️ Overview of the Approach

The Spaceship Titanic dataset contains a mix of:

* Numerical features (Age, Spa spending, VRDeck spending, etc.)
* Categorical features (HomePlanet, Destination, CryoSleep, VIP)
* Irrelevant or inconsistent features (PassengerId, Cabin, Name)

To handle this properly, the following techniques were used:

1. **ColumnTransformer** for applying different preprocessing steps to numerical and categorical features
2. **Pipeline** to chain preprocessing → PCA → XGBoost into one unified model
3. **GridSearchCV** to find the best preprocessing and model parameters
4. **XGBoost Classifier** for final prediction
5. **Boolean output formatting** to match Kaggle’s required True/False labels

---

### Preprocessing of data

 Manually dropped:

* `PassengerId` — purely an identifier
* `Cabin` — too irregular for extraction in this implementation
* `Name` — not useful without NLP processing

Categorical features were one-hot encoded.
Numerical features were imputed using median or mean and scaled using StandardScaler.

---

## What are the components used?

### **ColumnTransformer**

ColumnTransformer allows you to apply **different preprocessing pipelines to different column groups** in a single step.
It prevents mixing numeric/categorical transformations and ensures consistent preprocessing during training and testing.
This creates a clean, unified design where numeric scaling and categorical encoding happen seamlessly.

### **Pipeline**

Pipeline chains multiple processing steps—imputation, scaling, PCA, and modeling—into **one executable object**.
It guarantees that every transformation is applied in the correct order for both training and prediction.
It also integrates perfectly with GridSearchCV, allowing hyperparameter tuning across the *entire* ML workflow.

### **XGBoost Classifier**

XGBoost is a powerful gradient-boosted decision tree model optimized for speed and accuracy.
It builds many small decision trees, each fixing the errors of the previous ones, leading to highly expressive models.
It performs exceptionally well on tabular datasets like Spaceship Titanic due to its ability to capture nonlinear relationships.

---

## Model Training (main.py)

In the training script:

* Columns are cleaned
* A preprocessing pipeline is built for both feature types
* PCA is applied to reduce dimensionality
* XGBoost is used as the final classifier
* GridSearchCV searches for best PCA components and depth of XGBoost trees
* The trained model is saved using joblib

The best parameters found:

```
model__max_depth = 3
pca__n_components = 0.9
preprocessor__numeric__imputer__strategy = 'median'
```

---

## Generating Predictions (test.py)

The test script:

1. Loads the test dataset
2. Applies the **exact same** preprocessing used during training (via the saved model)
3. Predicts the Transported column
4. Converts the output to True/False booleans
5. Saves `submission.csv` in the correct Kaggle format

This ensures consistent, reproducible predictions.

---

## Results:

This pipeline typically scored 0.78279 on the Kaggle public leaderboard.
Further tuning, feature engineering, or removal of PCA can push this even higher.

---

This project was a great exercise in:

* End-to-end ML workflows
* Proper preprocessing of mixed-type datasets
* Using Pipelines and ColumnTransformers effectively
* Understanding how gradient boosting performs on tabular data