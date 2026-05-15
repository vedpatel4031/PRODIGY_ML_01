# Task-01: House Price Prediction using Linear Regression

## Objective
Predict house sale prices based on:
- **Square Footage** (GrLivArea)
- **Number of Bedrooms** (BedroomAbvGr)
- **Number of Bathrooms** (FullBath)

## Dataset
Kaggle - House Prices: Advanced Regression Techniques  
https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data

| File | Description |
|------|-------------|
| `train.csv` | 1460 houses with features + SalePrice |
| `test.csv` | 1459 houses with features only |
| `sample_submission.csv` | Kaggle submission format |

## Project Structure
```
InternshipTask01/
├── train.csv
├── test.csv
├── sample_submission.csv
├── main.py            ← Run this
├── submission.csv     ← Auto-generated (upload to Kaggle)
├── results.png        ← Auto-generated (graphs)
└── README.md
```

## Tools & Libraries
| Library | Purpose |
|---------|---------|
| Python 3.x | Programming language |
| pandas | Load and manage CSV data |
| numpy | Numerical calculations |
| scikit-learn | Linear Regression model |
| matplotlib | Graphs and visualization |

## How to Run

```bash
# Step 1: Install libraries
pip install pandas numpy scikit-learn matplotlib

# Step 2: Go to project folder
cd InternshipTask01

# Step 3: Run the code
python main.py
```

## Model Results
| Metric | Value |
|--------|-------|
| Mean Absolute Error (MAE) | ~$35,788 |
| R² Score | 0.6341 |

## Model Formula Learned
```
SalePrice = (104.03 × sqft)
           + (-26655 × bedrooms)
           + (30014 × bathrooms)
           + 52261
```

## Example Prediction
Input: 1500 sqft | 3 Bedrooms | 2 Bathrooms  
Output: **$188,364**

## Future Improvements
1. Add more features (OverallQual, GarageArea, YearBuilt)
2. Try Ridge or Lasso Regression
3. Handle outliers in SalePrice
4. Use feature scaling (StandardScaler)
5. Try ensemble models (Random Forest, XGBoost)
 
