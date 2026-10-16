---
name: Daily Revision Practice
description: Tracks daily 10-question revision sessions covering all ML concepts from concepts.md
type: project
originSessionId: 9b03c8b5-fe5b-4f11-a2fa-c02ea4dabc72
---
## Revision Format
- 10 questions per day, mixed across all topics
- Cover all sections of concepts.md each week (not one topic per day)
- User answers first, then feedback + interview-ready answer

## Session 1 — 2026-04-18
**Questions covered (12 total — extra first session):**
1. Median vs Mean imputation — why median for skewed data ✅
2. What if 40% of column is missing — median still right? ✅ (learned: drop column, missing indicator, model-based imputation)
3. Label Encoding vs One Hot Encoding — which for loan_grade vs home_ownership ✅
4. Why drop_first=True in One Hot Encoding — multicollinearity ✅
5. Why LR needs scaling but RF doesn't — weighted sum vs threshold splits ✅
6. class_weight='balanced' — what it does internally, the weight formula ✅
7. Why accuracy isn't enough — recall matters more in credit risk ✅
8. Precision dropped — is that a problem? — cost asymmetry (lost opportunity vs lost money) ✅
9. Confusion matrix — which box is most dangerous (FN) ✅
10. Four boxes of confusion matrix in plain English ✅
11. Why save and reuse the same scaler ✅
12. Logistic Regression vs Linear Regression — sigmoid wrapper ✅

**Stopped at:** Bagging vs Boosting (Q12 unanswered — start next session here)

**Topics not yet covered:** Bagging/Boosting, XGBoost, Cross Validation, GridSearchCV, Pipelines, Ridge/Lasso, Overfitting/Underfitting, Bias-Variance, SVM, Naive Bayes, Outliers, Feature Engineering, Regression metrics (MAE/RMSE/R²)
