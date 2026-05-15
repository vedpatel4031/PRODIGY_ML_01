# ================================================================
#  TASK-01: House Price Prediction using Linear Regression
#  Dataset : Kaggle - House Prices Advanced Regression Techniques
#  Features: Square Footage, Bedrooms, Bathrooms
#  Author  : Intern
# ================================================================

# --- Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 62)
print("   TASK-01: House Price Prediction - Linear Regression")
print("=" * 62)

# ----------------------------------------------------------------
# STEP 1: Load the Dataset
# ----------------------------------------------------------------
# train.csv  -> 1460 houses with features + actual price
# test.csv   -> 1459 houses with features only (no price)
# sample_submission.csv -> format Kaggle expects for submission

train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")
sub   = pd.read_csv("sample_submission.csv")

print(f"\n STEP 1: Dataset Loaded")
print(f"   train.csv         -> {train.shape[0]} rows, {train.shape[1]} columns")
print(f"   test.csv          -> {test.shape[0]} rows, {test.shape[1]} columns")
print(f"   sample_submission -> {sub.shape[0]} rows, {sub.shape[1]} columns")

# ----------------------------------------------------------------
# STEP 2: Select Features and Target
# ----------------------------------------------------------------
# As per Task-01:
#   Features (inputs) = Square Footage, Bedrooms, Bathrooms
#   Target   (output) = House Sale Price
#
# In this Kaggle dataset:
#   GrLivArea    = Above ground living area (Square Footage)
#   BedroomAbvGr = Number of Bedrooms
#   FullBath     = Number of full Bathrooms
#   SalePrice    = Final sale price (what we predict)

FEATURES = ["GrLivArea", "BedroomAbvGr", "FullBath"]
TARGET   = "SalePrice"

X = train[FEATURES]   # Input features
y = train[TARGET]     # Output / target

print(f"\n STEP 2: Features and Target Selected")
print(f"   GrLivArea    = Square Footage  (e.g. 1710 sqft)")
print(f"   BedroomAbvGr = Bedrooms        (e.g. 3)")
print(f"   FullBath     = Bathrooms       (e.g. 2)")
print(f"   SalePrice    = Target Price    (e.g. $208,500)")
print(f"\n   Sample Data (first 5 rows):")
print(train[FEATURES + [TARGET]].head().to_string(index=False))

# ----------------------------------------------------------------
# STEP 3: Split Data - Train (80%) and Test (20%)
# ----------------------------------------------------------------
# We split train.csv into:
#   80% -> model learns patterns from this
#   20% -> we check how accurate the model is

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 20% for testing
    random_state=42      # Fixed seed for reproducibility
)

print(f"\n STEP 3: Train/Test Split Done")
print(f"   Training samples   : {len(X_train)} houses (80%)")
print(f"   Testing  samples   : {len(X_test)} houses (20%)")

# ----------------------------------------------------------------
# STEP 4: Train the Linear Regression Model
# ----------------------------------------------------------------
# Linear Regression finds a formula like:
#   Price = (a x sqft) + (b x bedrooms) + (c x bathrooms) + d
# It learns the best values of a, b, c, d from training data.

model = LinearRegression()
model.fit(X_train, y_train)

print(f"\n STEP 4: Model Trained Successfully!")
print(f"\n   Model Formula Learned:")
print(f"   Price = ({model.coef_[0]:.2f} x sqft)")
print(f"         + ({model.coef_[1]:.2f} x bedrooms)")
print(f"         + ({model.coef_[2]:.2f} x bathrooms)")
print(f"         + ({model.intercept_:.2f})")

# ----------------------------------------------------------------
# STEP 5: Make Predictions on Test Split
# ----------------------------------------------------------------
y_pred = model.predict(X_test)

print(f"\n STEP 5: Predictions Made on {len(y_pred)} houses")

# ----------------------------------------------------------------
# STEP 6: Evaluate the Model
# ----------------------------------------------------------------
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"\n STEP 6: Model Evaluation")
print(f"   {'Metric':<30} {'Value':>12}")
print(f"   {'-'*44}")
print(f"   {'Mean Absolute Error (MAE)':<30} ${mae:>10,.0f}")
print(f"   {'Root Mean Sq Error (RMSE)':<30} ${rmse:>10,.0f}")
print(f"   {'R2 Score (Accuracy)':<30} {r2:>11.4f}")
print()

if r2 >= 0.7:
    print("   Result: Model is performing well!")
else:
    print("   Result: Model needs improvement (add more features)")

# ----------------------------------------------------------------
# STEP 7: Actual vs Predicted Comparison Table
# ----------------------------------------------------------------
print(f"\n STEP 7: Actual vs Predicted (first 10 houses)")
print(f"   {'#':<4} {'Actual Price':>14} {'Predicted Price':>16} {'Difference':>12}")
print(f"   {'-'*50}")
for i, (actual, predicted) in enumerate(zip(y_test[:10], y_pred[:10])):
    diff = abs(actual - predicted)
    print(f"   {i+1:<4} ${actual:>12,.0f}   ${predicted:>12,.0f}   ${diff:>10,.0f}")

# ----------------------------------------------------------------
# STEP 8: Custom Prediction (Example from Task)
# ----------------------------------------------------------------
print(f"\n{'=' * 62}")
print(f"   CUSTOM PREDICTION EXAMPLE")
print(f"{'=' * 62}")

# Example house
example = pd.DataFrame({
    "GrLivArea":    [1500],   # 1500 sqft
    "BedroomAbvGr": [3],      # 3 bedrooms
    "FullBath":     [2],      # 2 bathrooms
})

price = model.predict(example)[0]
print(f"\n   House Details:")
print(f"     Square Footage : 1500 sqft")
print(f"     Bedrooms       : 3")
print(f"     Bathrooms      : 2")
print(f"\n   Predicted Price  : ${price:,.0f}")

# ----------------------------------------------------------------
# STEP 9: Generate submission.csv for Kaggle
# ----------------------------------------------------------------
# Retrain on FULL training data before predicting for Kaggle
model_final = LinearRegression()
model_final.fit(X, y)   # all 1460 rows

X_kaggle = test[FEATURES]
kaggle_preds = model_final.predict(X_kaggle)

submission = pd.DataFrame({
    "Id":        test["Id"],
    "SalePrice": kaggle_preds
})
submission.to_csv("submission.csv", index=False)

print(f"\n{'=' * 62}")
print(f"   KAGGLE SUBMISSION FILE CREATED")
print(f"{'=' * 62}")
print(f"\n   File: submission.csv")
print(f"   Rows: {len(submission)}")
print(f"\n   Preview:")
print(submission.head(5).to_string(index=False))

# ----------------------------------------------------------------
# STEP 10: Visualization - Actual vs Predicted
# ----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Task-01: House Price Prediction — Linear Regression",
             fontsize=14, fontweight="bold", y=1.01)

# --- Plot 1: Actual vs Predicted Scatter ---
ax1 = axes[0]
ax1.scatter(y_test, y_pred, alpha=0.4, color="#2563EB",
            edgecolors="white", s=50, label="Houses")
mn = min(y_test.min(), y_pred.min())
mx = max(y_test.max(), y_pred.max())
ax1.plot([mn, mx], [mn, mx], color="#EF4444",
         linewidth=2, linestyle="--", label="Perfect Prediction")
ax1.set_xlabel("Actual Sale Price ($)", fontsize=11)
ax1.set_ylabel("Predicted Sale Price ($)", fontsize=11)
ax1.set_title("Actual vs Predicted Prices", fontsize=12, fontweight="bold")
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Plot 2: Feature Importance (Coefficients) ---
ax2 = axes[1]
feature_names = ["Sq. Footage\n(GrLivArea)",
                 "Bedrooms\n(BedroomAbvGr)",
                 "Bathrooms\n(FullBath)"]
coefficients = model.coef_
colors = ["#2563EB" if c > 0 else "#EF4444" for c in coefficients]
bars = ax2.bar(feature_names, coefficients, color=colors,
               edgecolor="white", width=0.5)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_ylabel("Coefficient Value", fontsize=11)
ax2.set_title("Feature Importance\n(Model Coefficients)", fontsize=12, fontweight="bold")
ax2.grid(True, alpha=0.3, axis="y")
for bar, val in zip(bars, coefficients):
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + (500 if val >= 0 else -3000),
             f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig("results.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"\n   Graph saved as: results.png")
print(f"\n{'=' * 62}")
print(f"   ALL DONE! Your Task-01 is complete.")
print(f"   Upload submission.csv to Kaggle to see your score!")
print(f"{'=' * 62}\n")
