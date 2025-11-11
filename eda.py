import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def run_eda(df, target_col='Fuel consumption'):
    print("\n Summary Statistics:")
    print(df.describe(include='all'))

    print("\n  Missing Values:")
    print(df.isnull().sum())

    print("\n Distribution Plots:")
    df.hist(figsize=(12, 8), bins=30)
    plt.tight_layout()
    plt.show()

    print("\n  Feature Correlation with Target:")
    corr = df.corr(numeric_only=True)
    if target_col in corr.columns:
        print(corr[target_col].sort_values(ascending=False))

    print("\n  Correlation Matrix:")
    sns.heatmap(corr, annot=True, cmap='coolwarm')
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.show()