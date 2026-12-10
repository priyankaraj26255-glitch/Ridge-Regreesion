Regularized Regression Using Ridge Regression
Introduction

In this project, I used Ridge Regression to predict disease progression using the Diabetes dataset from Scikit-learn. The main goal is to understand how regularization works and how the alpha value affects model performance.

I also compared Ridge Regression with Linear Regression to see which model performs better.

Dataset Details
Dataset: Diabetes (Scikit-learn)
Total samples: 442
Features: 10
Problem type: Regression
Target: Disease progression
Project Steps
Load Dataset: Loaded the Diabetes dataset and split it into 80% training data and 20% testing data.
Train Ridge Model: Tested 13 different alpha values using Ridge Regression.
Hyperparameter Tuning: Used GridSearchCV with 5-fold cross-validation to find the best alpha.
Model Comparison: Compared Ridge Regression and Linear Regression using R², RMSE, and MAE.
Save Results: Saved the graphs, result files, and final trained model in the outputs folder.
Results
Model	R² Score	RMSE	MAE
Linear Regression	0.4526	53.85	42.79
Ridge Regression	0.4599	53.49	42.95

Best alpha value: 31.62

Conclusion

From this project, I found that Ridge Regression performed slightly better than Linear Regression in terms of R² score and RMSE. However, its MAE was slightly higher.

This project helped me understand the importance of regularization, feature scaling, and hyperparameter tuning in machine learning. Overall, Ridge Regression gave a small improvement in model performance on this dataset.
