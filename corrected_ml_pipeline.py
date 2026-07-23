# ==========================================================
# COMPLETE ML PIPELINE - AMAZON PRODUCT SALES PREDICTION
# ALL ERRORS FIXED AND OPTIMIZED
# ==========================================================

# IMPORT LIBRARIES
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from pandas.api.types import (
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
    is_bool_dtype
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================
# LOAD DATASET
# ==========================================================

DATA_PATH = "My project.csv"

print("="*80)
print("Loading Dataset...")
print("="*80)

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded Successfully.")

# ==========================================================
# BASIC INFORMATION
# ==========================================================

print("\n" + "="*80)
print("DATASET SHAPE")
print("="*80)

print(df.shape)

print("\nRows :", df.shape[0])
print("Columns :", df.shape[1])

# ==========================================================
# COLUMN NAMES
# ==========================================================

print("\n" + "="*80)
print("COLUMN NAMES")
print("="*80)

for i, col in enumerate(df.columns, start=1):
    print(f"{i}. {col}")

# ==========================================================
# CLEAN COLUMN NAMES
# ==========================================================

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
)

print("\nCleaned Columns")
print(df.columns.tolist())

# ==========================================================
# DATA TYPES
# ==========================================================

print("\n" + "="*80)
print("DATA TYPES")
print("="*80)

print(df.dtypes)

# ==========================================================
# DATASET INFORMATION
# ==========================================================

print("\n" + "="*80)
print("DATASET INFO")
print("="*80)

df.info()

# ==========================================================
# FIRST FIVE ROWS
# ==========================================================

print("\n" + "="*80)
print("FIRST FIVE ROWS")
print("="*80)

print(df.head())

# ==========================================================
# RANDOM SAMPLE
# ==========================================================

print("\n" + "="*80)
print("RANDOM SAMPLE")
print("="*80)

print(df.sample(5, random_state=42))

# ==========================================================
# MISSING VALUES
# ==========================================================

print("\n" + "="*80)
print("MISSING VALUES")
print("="*80)

missing = df.isnull().sum()
missing = missing.sort_values(ascending=False)
print(missing)

print("\nTotal Missing Values :", missing.sum())

# MISSING VALUE PERCENTAGE
missing_percent = (df.isnull().sum() / len(df)) * 100
print("\nMissing Percentage")
print(missing_percent.sort_values(ascending=False))

# ==========================================================
# DUPLICATE VALUES
# ==========================================================

print("\n" + "="*80)
print("DUPLICATE VALUES")
print("="*80)

duplicates = df.duplicated().sum()
print("Duplicate Rows :", duplicates)

if duplicates > 0:
    print("\nRemoving Duplicate Rows...")
    df.drop_duplicates(inplace=True)
    print("Duplicate Rows Removed Successfully")

print("\nNew Shape")
print(df.shape)

# ==========================================================
# NUMERICAL STATISTICS
# ==========================================================

print("\n" + "="*80)
print("NUMERICAL STATISTICS")
print("="*80)

print(df.describe())

# ==========================================================
# CATEGORICAL STATISTICS
# ==========================================================

print("\n" + "="*80)
print("CATEGORICAL STATISTICS")
print("="*80)

print(df.describe(include=["object","string"]))

# ==========================================================
# UNIQUE VALUES
# ==========================================================

print("\n" + "="*80)
print("UNIQUE VALUES")
print("="*80)

for col in df.columns:
    print(f"{col} : {df[col].nunique()}")

# ==========================================================
# TARGET COLUMN CHECK
# ==========================================================

TARGET = "units_sold"

print("\n" + "="*80)
print("TARGET COLUMN")
print("="*80)

if TARGET not in df.columns:
    raise ValueError(f"{TARGET} not found.")

print("Target Found Successfully")
print("\nTarget Statistics")
print(df[TARGET].describe())
print("\nMissing Values")
print(df[TARGET].isnull().sum())

# REMOVE TARGET NULL VALUES
df = df.dropna(subset=[TARGET])
print("\nRows After Removing Target Null Values")
print(df.shape)

# ==========================================================
# DATA CLEANING & PREPROCESSING
# ==========================================================

print("\n" + "="*80)
print("DATA CLEANING")
print("="*80)

# Remove leading/trailing spaces from object columns
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].astype(str).str.strip()

# Handle Missing Values - FIRST PASS
for col in df.columns:
    if is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        mode = df[col].mode(dropna=True)
        if len(mode) > 0:
            df[col] = df[col].fillna(mode.iloc[0])
        else:
            df[col] = df[col].fillna("Unknown")

print("\nMissing Values After First Cleaning")
print(df.isnull().sum())

# ==========================================================
# CLEAN NUMERIC COLUMNS
# ==========================================================

numeric_columns = [
    "rating",
    "review_count",
    "units_sold",
    "sale_price",
    "list_price",
    "discount_pct"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("₹", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.replace("$", "", regex=False)
            .str.strip()
        )
        
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

print("\nNumeric Columns Cleaned.")

# ==========================================================
# BOOLEAN COLUMN CONVERSION - FIXED
# ==========================================================

boolean_columns = [
    "is_best_seller_flag",
    "has_coupon_flag",
    "is_sponsored",
    "is_available"
]

# FIX: Better mapping that handles all cases properly
mapping = {
    "true": 1,
    "false": 0,
    "yes": 1,
    "no": 0,
    "1": 1,
    "0": 0,
    "1.0": 1,
    "0.0": 0,
}

for col in boolean_columns:
    if col in df.columns:
        # Convert to string first, then lowercase
        df[col] = df[col].astype(str).str.lower().str.strip()
        
        # Map values
        df[col] = df[col].map(mapping)
        
        # Handle any unmapped values (NaN after mapping)
        df[col] = df[col].fillna(0)
        df[col] = df[col].astype(int)

print("\nBoolean Columns Converted.")

# ==========================================================
# DATE COLUMN CONVERSION
# ==========================================================

date_columns = [
    "delivery_date",
    "collected_at"
]

for col in date_columns:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

print("\nDate Columns Converted.")

# ==========================================================
# DATE FEATURE EXTRACTION
# ==========================================================

if "delivery_date" in df.columns:
    df["delivery_day"] = df["delivery_date"].dt.day
    df["delivery_month"] = df["delivery_date"].dt.month
    df["delivery_weekday"] = df["delivery_date"].dt.weekday
    
    # Fill NaN for date features
    df["delivery_day"] = df["delivery_day"].fillna(df["delivery_day"].median())
    df["delivery_month"] = df["delivery_month"].fillna(df["delivery_month"].median())
    df["delivery_weekday"] = df["delivery_weekday"].fillna(df["delivery_weekday"].median())

if "collected_at" in df.columns:
    df["collection_year"] = df["collected_at"].dt.year
    df["collection_month"] = df["collected_at"].dt.month
    
    # Fill NaN for date features
    df["collection_year"] = df["collection_year"].fillna(df["collection_year"].median())
    df["collection_month"] = df["collection_month"].fillna(df["collection_month"].median())

# DROP ORIGINAL DATE COLUMNS
df.drop(columns=date_columns, inplace=True, errors="ignore")

print("\nDate Features Created.")

# ==========================================================
# REMOVE OUTLIERS FROM TARGET
# ==========================================================

Q1 = df["units_sold"].quantile(0.25)
Q3 = df["units_sold"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

rows_before = len(df)
df = df[(df["units_sold"] >= lower) & (df["units_sold"] <= upper)]
rows_after = len(df)

print("\nRows Removed :", rows_before - rows_after)
print("Remaining Rows :", rows_after)

# ==========================================================
# FINAL DATA TYPES
# ==========================================================

print("\nFinal Data Types")
print(df.dtypes)

# ==========================================================
# SAVE CLEAN DATASET
# ==========================================================

df.to_csv("cleaned_dataset.csv", index=False)
print("\nCleaned Dataset Saved Successfully.")

# ==========================================================
# PART 2 : EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================================

print("\n" + "="*80)
print("EXPLORATORY DATA ANALYSIS")
print("="*80)

sns.set_style("whitegrid")

# TARGET DISTRIBUTION
plt.figure(figsize=(8,5))
sns.histplot(df["units_sold"], bins=30, kde=True, color="royalblue")
plt.title("Distribution of Units Sold")
plt.xlabel("Units Sold")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("target_distribution.png", dpi=150)
plt.show()

# TARGET BOXPLOT
plt.figure(figsize=(8,4))
sns.boxplot(x=df["units_sold"], color="orange")
plt.title("Units Sold Boxplot")
plt.tight_layout()
plt.savefig("target_boxplot.png", dpi=150)
plt.show()

# RATING DISTRIBUTION
if "rating" in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df["rating"], bins=20, kde=True, color="green")
    plt.title("Rating Distribution")
    plt.tight_layout()
    plt.savefig("rating_distribution.png", dpi=150)
    plt.show()

# REVIEW COUNT DISTRIBUTION
if "review_count" in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df["review_count"], bins=30, color="purple")
    plt.title("Review Count Distribution")
    plt.tight_layout()
    plt.savefig("review_count_distribution.png", dpi=150)
    plt.show()

# SALE PRICE DISTRIBUTION
if "sale_price" in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df["sale_price"], bins=30, color="red")
    plt.title("Sale Price Distribution")
    plt.tight_layout()
    plt.savefig("sale_price_distribution.png", dpi=150)
    plt.show()

# DISCOUNT DISTRIBUTION
if "discount_pct" in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df["discount_pct"], bins=25, color="teal")
    plt.title("Discount Percentage Distribution")
    plt.tight_layout()
    plt.savefig("discount_distribution.png", dpi=150)
    plt.show()

# SALE PRICE VS UNITS SOLD
if "sale_price" in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(data=df, x="sale_price", y="units_sold", alpha=0.6)
    plt.title("Sale Price vs Units Sold")
    plt.tight_layout()
    plt.savefig("sale_price_vs_units.png", dpi=150)
    plt.show()

# RATING VS UNITS SOLD
if "rating" in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(data=df, x="rating", y="units_sold", alpha=0.6)
    plt.title("Rating vs Units Sold")
    plt.tight_layout()
    plt.savefig("rating_vs_units.png", dpi=150)
    plt.show()

# DISCOUNT VS UNITS SOLD
if "discount_pct" in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(data=df, x="discount_pct", y="units_sold", alpha=0.6)
    plt.title("Discount vs Units Sold")
    plt.tight_layout()
    plt.savefig("discount_vs_units.png", dpi=150)
    plt.show()

# TOP 10 PRODUCT CATEGORIES
if "product_category" in df.columns:
    plt.figure(figsize=(12,6))
    top_categories = df["product_category"].value_counts().head(10)
    sns.barplot(x=top_categories.values, y=top_categories.index, palette="viridis")
    plt.title("Top 10 Product Categories")
    plt.xlabel("Count")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig("top_categories.png", dpi=150)
    plt.show()

# BEST SELLER COUNT
if "is_best_seller_flag" in df.columns:
    plt.figure(figsize=(6,5))
    sns.countplot(data=df, x="is_best_seller_flag", palette="Set2")
    plt.title("Best Seller Distribution")
    plt.tight_layout()
    plt.savefig("best_seller_dist.png", dpi=150)
    plt.show()

# COUPON COUNT
if "has_coupon_flag" in df.columns:
    plt.figure(figsize=(6,5))
    sns.countplot(data=df, x="has_coupon_flag", palette="Set1")
    plt.title("Coupon Distribution")
    plt.tight_layout()
    plt.savefig("coupon_dist.png", dpi=150)
    plt.show()

# SPONSORED PRODUCTS
if "is_sponsored" in df.columns:
    plt.figure(figsize=(6,5))
    sns.countplot(data=df, x="is_sponsored", palette="pastel")
    plt.title("Sponsored Products")
    plt.tight_layout()
    plt.savefig("sponsored_dist.png", dpi=150)
    plt.show()

# PRODUCT AVAILABILITY
if "is_available" in df.columns:
    plt.figure(figsize=(6,5))
    sns.countplot(data=df, x="is_available", palette="Dark2")
    plt.title("Availability")
    plt.tight_layout()
    plt.savefig("availability_dist.png", dpi=150)
    plt.show()

# CORRELATION HEATMAP
plt.figure(figsize=(12,8))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()

# PAIRPLOT
pairplot_columns = ["rating", "review_count", "sale_price", "discount_pct", "units_sold"]
available_columns = [col for col in pairplot_columns if col in df.columns]

if len(available_columns) > 1:
    pairplot = sns.pairplot(df[available_columns])
    pairplot.fig.suptitle("Pairplot of Key Features", y=1.02)
    plt.savefig("pairplot.png", dpi=150)
    plt.show()

print("\nEDA Completed Successfully.")

# ==========================================================
# PART 3 : FEATURE ENGINEERING
# ==========================================================

print("\n" + "="*80)
print("FEATURE ENGINEERING")
print("="*80)

# PRODUCT TITLE LENGTH
if "product_title" in df.columns:
    df["title_length"] = df["product_title"].astype(str).apply(len)
    df["title_word_count"] = df["product_title"].astype(str).apply(lambda x: len(x.split()))

# CATEGORY FREQUENCY ENCODING
if "product_category" in df.columns:
    category_frequency = df["product_category"].value_counts().to_dict()
    df["category_frequency"] = df["product_category"].map(category_frequency)

# BEST SELLER DETAIL
if "best_seller_detail" in df.columns:
    df["has_best_seller_detail"] = df["best_seller_detail"].notna().astype(int)

# COUPON DETAIL
if "coupon_detail" in df.columns:
    df["has_coupon_detail"] = df["coupon_detail"].notna().astype(int)

# SUSTAINABILITY
if "sustainability_detail" in df.columns:
    df["has_sustainability"] = df["sustainability_detail"].notna().astype(int)

# DROP UNUSED TEXT COLUMNS
drop_columns = [
    "product_title",
    "product_category",
    "best_seller_detail",
    "coupon_detail",
    "sustainability_detail"
]

df.drop(columns=drop_columns, inplace=True, errors="ignore")
print("\nText Columns Removed.")

# ==========================================================
# FINAL NaN CHECK BEFORE ENCODING
# ==========================================================

print("\nNaN Values Before Label Encoding:")
print(df.isnull().sum().sum())

# Fill any remaining NaN values
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("Unknown")

print("\nNaN Values After Final Fill:")
print(df.isnull().sum().sum())

# ==========================================================
# LABEL ENCODING
# ==========================================================

from sklearn.preprocessing import LabelEncoder

label_encoders = {}

for column in df.select_dtypes(include=["object"]).columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column].astype(str))
    label_encoders[column] = encoder

print("\nCategorical Columns Encoded.")

# ==========================================================
# FEATURES & TARGET
# ==========================================================

TARGET = "units_sold"

X = df.drop(TARGET, axis=1)
y = df[TARGET]

print("\nFeature Shape :", X.shape)
print("Target Shape :", y.shape)

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("\nTrain Shape")
print(X_train.shape)
print("\nTest Shape")
print(X_test.shape)

# ==========================================================
# FEATURE SCALING - FIXED: Now properly used
# ==========================================================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame to maintain column names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

print("\nScaling Completed.")

# ==========================================================
# SAVE SCALER AND ENCODERS
# ==========================================================

import joblib

joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

print("\nScaler Saved.")
print("Label Encoders Saved.")

# ==========================================================
# PART 4 : TRAIN MULTIPLE MODELS - FIXED: Using Scaled Data
# ==========================================================

print("\n" + "="*80)
print("MODEL TRAINING")
print("="*80)

# IMPORT MODELS
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

# CREATE MODELS
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

# TRAIN & EVALUATE - FIXED: Using scaled data
results = []
trained_models = {}

for model_name, model in models.items():
    print("\n" + "-"*60)
    print(f"Training : {model_name}")
    
    # FIX: Use scaled data for training
    model.fit(X_train_scaled, y_train)
    
    # FIX: Use scaled data for prediction
    prediction = model.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, prediction)
    mse = mean_squared_error(y_test, prediction)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, prediction)
    
    trained_models[model_name] = model
    
    results.append({
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2 Score": round(r2, 4)
    })
    
    print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")
    print("Completed.")

# ==========================================================
# MODEL COMPARISON
# ==========================================================

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="R2 Score", ascending=False)

print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)
print(results_df)

# ==========================================================
# BEST MODEL
# ==========================================================

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest Model :", best_model_name)
print("Best R2 Score :", results_df.iloc[0]["R2 Score"])

# ==========================================================
# SAVE RESULTS
# ==========================================================

results_df.to_csv("model_comparison.csv", index=False)
print("\nModel Comparison Saved.")

# ==========================================================
# FEATURE IMPORTANCE (BEST MODEL)
# ==========================================================

if hasattr(best_model, "feature_importances_"):
    importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": best_model.feature_importances_
    })
    
    importance = importance.sort_values(by="Importance", ascending=False)
    
    print("\nTop 15 Important Features")
    print(importance.head(15))
    
    plt.figure(figsize=(10,6))
    sns.barplot(data=importance.head(15), x="Importance", y="Feature", palette="viridis")
    plt.title(f"Feature Importance ({best_model_name})")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()

# ==========================================================
# ACTUAL VS PREDICTED (BEST MODEL)
# ==========================================================

prediction = best_model.predict(X_test_scaled)

plt.figure(figsize=(7,7))
plt.scatter(y_test, prediction, alpha=0.6, color="blue")
plt.xlabel("Actual Units Sold")
plt.ylabel("Predicted Units Sold")
plt.title("Actual vs Predicted (Best Model)")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red", linewidth=2
)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()

# ==========================================================
# PART 5 : HYPERPARAMETER TUNING & SAVE MODEL - FIXED
# ==========================================================

print("\n" + "="*80)
print("PART 5 : HYPERPARAMETER TUNING")
print("="*80)

from sklearn.model_selection import RandomizedSearchCV

# HYPERPARAMETER TUNING ON RANDOM FOREST - FIXED: Using scaled data
print("\nPerforming Hyperparameter Tuning on Random Forest...")

param_grid = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [None, 10, 20, 30, 40],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

rf = RandomForestRegressor(random_state=42)

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    scoring="r2",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# FIX: Use scaled data for hyperparameter tuning
random_search.fit(X_train_scaled, y_train)

best_rf = random_search.best_estimator_

print("\nBest Parameters")
print(random_search.best_params_)
print("\nBest Cross Validation Score")
print(random_search.best_score_)

# ==========================================================
# FINAL EVALUATION - FIXED: Using scaled data
# ==========================================================

prediction = best_rf.predict(X_test_scaled)

mae = mean_absolute_error(y_test, prediction)
rmse = np.sqrt(mean_squared_error(y_test, prediction))
r2 = r2_score(y_test, prediction)

print("\n" + "="*80)
print("FINAL MODEL PERFORMANCE")
print("="*80)
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# ==========================================================
# ACTUAL VS PREDICTED (TUNED MODEL)
# ==========================================================

plt.figure(figsize=(8,6))
plt.scatter(y_test, prediction, alpha=0.6, color="green")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red", linewidth=2
)
plt.xlabel("Actual Units Sold")
plt.ylabel("Predicted Units Sold")
plt.title("Actual vs Predicted (Tuned Model)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("actual_vs_predicted_tuned.png", dpi=150)
plt.show()

# ==========================================================
# RESIDUAL PLOT
# ==========================================================

residuals = y_test - prediction

plt.figure(figsize=(8,5))
sns.histplot(residuals, bins=30, kde=True, color="purple")
plt.title("Residual Distribution")
plt.xlabel("Residual")
plt.tight_layout()
plt.savefig("residual_distribution.png", dpi=150)
plt.show()

# ==========================================================
# FEATURE IMPORTANCE (TUNED MODEL)
# ==========================================================

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": best_rf.feature_importances_
})

importance = importance.sort_values(by="Importance", ascending=False)

print("\nTop 20 Important Features")
print(importance.head(20))

plt.figure(figsize=(10,7))
sns.barplot(data=importance.head(20), x="Importance", y="Feature", palette="viridis")
plt.title("Top 20 Important Features (Tuned Model)")
plt.tight_layout()
plt.savefig("feature_importance_tuned.png", dpi=150)
plt.show()

# ==========================================================
# SAVE MODEL
# ==========================================================

joblib.dump(best_rf, "best_model.pkl")
print("\nModel Saved Successfully.")

# ==========================================================
# SAVE FEATURE IMPORTANCE
# ==========================================================

importance.to_csv("feature_importance.csv", index=False)
print("Feature Importance Saved.")

# ==========================================================
# SAVE MODEL COMPARISON
# ==========================================================

results_df.to_csv("model_results.csv", index=False)
print("Model Comparison Saved.")

# ==========================================================
# SAMPLE PREDICTION
# ==========================================================

sample = X_test_scaled.iloc[[0]]
pred = best_rf.predict(sample)

print("\nSample Prediction")
print("Actual :", y_test.iloc[0])
print("Predicted :", round(pred[0], 2))

# ==========================================================
# PROJECT COMPLETED
# ==========================================================

print("\n" + "="*80)
print("PROJECT COMPLETED SUCCESSFULLY")
print("="*80)

print("\nFiles Generated:")
print("1. best_model.pkl - Trained Model")
print("2. scaler.pkl - Feature Scaler")
print("3. label_encoders.pkl - Label Encoders")
print("4. model_results.csv - Model Comparison")
print("5. feature_importance.csv - Feature Importance")
print("6. cleaned_dataset.csv - Cleaned Dataset")
print("\nAmazon Product Sales Prediction Model Ready.")
