
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
import pickle

"""### 1.Data Loading"""

df=pd.read_csv('https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/refs/heads/master/insurance.csv')
print(df.shape)
df.head(10)

"""### 2.Data preprocessing & 3. Pipeline"""

print(df.describe().T)
print(df.isna().sum())

X=df.drop('charges',axis=1)
y=df['charges']

X['bmi_category'] = pd.cut(
    X['bmi'],
    bins=[0, 18.5, 24.9, 29.9, float('inf')],
    labels= ['Underweight', 'Normal', 'Overweight', 'Obese']
)

num_features = ['age', 'bmi', 'children']
cat_features = ['sex', 'smoker', 'region','bmi_category']
num_transformer=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='mean')),
    ('scaler',StandardScaler())
])
cat_transformer=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, num_features),
    ('cat', cat_transformer, cat_features)
])

"""### 4.Primary model selection & 5. Model Training

### Selected xgboost because


*   it  excels on structured data.
*   its robust can hanlde null value and categorical features
"""

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)

xg_model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    subsample=1.0,
    colsample_bytree=1.0,
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1

)

xg_pipeline=Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('model',xg_model)
])

xg_pipeline.fit(X_train,y_train)
y_pred=xg_pipeline.predict(X_test)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
mae=mean_absolute_error(y_test,y_pred)
print(f"MAE:{mae}")
print(f"MSE: {mse}")
print(f"R2 Score: {r2}")
print(f"RMSE: {np.sqrt(mse)}")

"""### 6.Cross validation"""

cv_scores = cross_val_score( xg_pipeline,X_train,y_train,cv=5, scoring='neg_mean_squared_error' )
cv_rmse = np.sqrt(-cv_scores)

print(f"cv rmse: {cv_rmse}")
print(f"Mean cv rmse: {cv_rmse.mean()}")
print(f"Std cv rmse: {cv_rmse.std()}")

"""### 7.Hyperparameter tuning"""

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 5],
    "model__learning_rate": [0.05, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0]
}
xg_pipeline = Pipeline(
    [
        ('preprocessor',preprocessor),
        ('model', XGBRegressor(
    objective="reg:squarederror",
    n_jobs=-1,
    random_state=42,
))
    ]
  )
grid = GridSearchCV(
    estimator=xg_pipeline,
    param_grid=param_grid,
    scoring="neg_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=1
)
grid.fit(X_train, y_train)
print(f"Best parameters: {grid.best_params_}")

"""### 8.Best Model selection"""

xg_model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    subsample=1.0,
    colsample_bytree=.8,
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1
)

xg_pipeline=Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('model',xg_model)
])

xg_pipeline.fit(X_train,y_train)
y_pred=xg_pipeline.predict(X_test)

"""### 9.Model performance evaluation

"""

mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
mae=mean_absolute_error(y_test,y_pred)
print(f"MAE:{mae}")
print(f"MSE: {mse}")
print(f"R2 Score: {r2}")
print(f"RMSE: {np.sqrt(mse)}")

with open("insurance_xg.pkl", "wb") as f:
    pickle.dump(xg_pipeline, f)

print("saved as insurance_xg.pkl")