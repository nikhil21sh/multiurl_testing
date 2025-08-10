import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load your dataset
df = pd.read_csv("merged_ads_data.csv")

# Calculate CVR safely: conversions / clicks
df['cvr'] = np.where(df['metrics.clicks'] > 0,
                     df['metrics.conversions'] / df['metrics.clicks'],
                     0)

# Drop rows with missing conversions or clicks
df = df.dropna(subset=['metrics.conversions', 'metrics.clicks'])

# Define columns to exclude from features
exclude_cols = ['campaign.id', 'ad_group.id', 'segments.date', 'search_term_view.search_term',
                'ad_group_criterion.keyword.text', 'segments.device', 'cvr']

# Select numeric features only
feature_cols = [col for col in df.columns if col not in exclude_cols and
                pd.api.types.is_numeric_dtype(df[col])]

X = df[feature_cols].fillna(0)
y = df['cvr']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train XGBoost regressor
model = XGBRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    objective='reg:squarederror',
    random_state=42
)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print(f"Model performance on test set:")
print(f"  R² Score   : {r2:.4f}")
print(f"  MAE        : {mae:.6f}")
print(f"  RMSE       : {rmse:.6f}")


# Calculate actual CVR in test set
X_test = X_test.reset_index(drop=True)  # make sure indexes align
y_test = y_test.reset_index(drop=True)

# Assuming your test data has 'metrics.conversions' and 'metrics.clicks' columns
# If not, calculate CVR before splitting data
df_test = X_test.copy()
df_test['metrics.conversions'] = y_test  # or keep original conversions column if you have it
# If you don't have conversions and clicks in X_test, make sure to keep them before splitting

# Calculate actual CVR, handle division by zero
df_test['actual_cvr'] = df_test['metrics.conversions'] / df_test['metrics.clicks']
df_test['actual_cvr'] = df_test['actual_cvr'].fillna(0)

# Add predicted CVR
df_test['predicted_cvr'] = y_pred

# Show comparison summary

df_test.to_csv("test_results_with_cvr.csv", index=False)
print("Saved test results with actual and predicted CVR to 'test_results_with_cvr.csv'")
