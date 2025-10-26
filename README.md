#  Ames Housing Price Prediction

### Predicting home prices with advanced regression & feature engineering

This project explores the **Ames Housing dataset**, a classic benchmark for regression modeling.  
The goal: predict home sale prices using a mix of **feature engineering**, **regularized regression**, and **boosting**, while keeping the workflow clean and interpretable.

---

##  Project Overview

The notebook walks through the entire end-to-end ML workflow:

1. **Data Understanding & Cleaning**  
   - Handling missing values  
   - Encoding categorical variables  
   - Fixing skewed numeric features  

2. **Feature Engineering**  
   Created new, meaningful features such as:
   - `Total SF` = `1st Flr SF` + `Total Bsmt SF`  
   - `Qual Liv Area` = `Overall Qual` × `Gr Liv Area`  
   - `Deck_Porch` = `Wood Deck SF` + `Open Porch SF`  
   - Composite “quality × condition” features like `Qual_ExterCond`, `Qual_BsmtCond`, `Qual_GarageCond`

3. **Modeling**  
   Trained and tuned multiple models with **GridSearchCV**:
   - Ridge Regression  
   - Lasso Regression  
   - Polynomial Features + Lasso  
   - Support Vector Regression (SVM)  
   - Random Forest  
   - XGBoost  

4. **Model Comparison**  
   Evaluated all models using **5-fold cross-validation RMSE**.  

5. **Model Ensembling (Stacking)**  
   Combined strong base models (Ridge, SVM, and XGBoost) for additional predictive lift.  

6. **Interpretation**  
   Examined feature importances, correlations, and intuitive relationships.  

7. **Final Evaluation**  
   Tested the final model on a held-out test set to assess real-world performance.

---

## Model Performance

| Model | CV RMSE |
|:--|:--|
| Ridge (α=7.74) | 0.1324 |
| Lasso (α=0.0010) | 0.1327 |
| Polynomial (degree=2, α=0.0036) | 0.1312 |
| SVM (C=0.1, linear) | 0.1328 |
| Random Forest | 0.1384 |
| **XGBoost** | **0.1265** |
| **Stacked (Ridge + SVM + XGB)** | **0.1272** |

 **Final Test RMSE:** \$23,751  
 **Final R² Score:** 0.9231  

> The model’s performance sits roughly within the **top 10–15%** of Kaggle leaderboard results for the Ames dataset — indicating strong generalization without overfitting.

---

## Key Learnings

- Feature engineering can rival model tuning in importance.  
- Regularized linear models perform well when features are well-designed.  
- **XGBoost** remains a robust and efficient choice for structured/tabular data.  
- Stacking models yields small but consistent improvements.  
- Reliable cross-validation and clean pipelines are more valuable than constant hyper-parameter tweaking.

---

##Saving the Model

The final model (XGBoost) was saved for deployment or reuse.

```python
import joblib
joblib.dump(final_model, "final_xgb_model.pkl")

# Reload later for inference
model = joblib.load("final_xgb_model.pkl")
preds = np.expm1(model.predict(X_test))
