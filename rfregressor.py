import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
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

# Train RandomForest regressor
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"Random Forest Model performance on test set:")
print(f"  R² Score   : {r2:.4f}")
print(f"  MAE        : {mae:.6f}")
print(f"  RMSE       : {rmse:.6f}")

# Prepare test results DataFrame to compare actual vs predicted CVR
X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

df_test = X_test.copy()
df_test['actual_cvr'] = y_test
df_test['predicted_cvr'] = y_pred

df_test.to_csv("rf_test_results_with_cvr.csv", index=False)
print("Saved Random Forest test results with actual and predicted CVR to 'rf_test_results_with_cvr.csv'")
