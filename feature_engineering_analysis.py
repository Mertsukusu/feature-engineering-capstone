#!/usr/bin/env python3
"""
Feature Engineering Analysis - Data Science Capstone Project
===========================================================

This script demonstrates comprehensive feature engineering techniques
applied to employee data for predictive modeling.

Author: Data Science Capstone Project
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class FeatureEngineeringAnalysis:
    """
    Comprehensive feature engineering analysis class
    """
    
    def __init__(self):
        self.small_df = None
        self.large_df = None
        self.processed_df = None
        
    def load_data(self):
        """Load and examine the datasets"""
        print("=" * 60)
        print("LOADING AND EXAMINING DATASETS")
        print("=" * 60)
        
        # Load small dataset
        self.small_df = pd.read_csv('feature_engineering_dataset.csv')
        print(f"Small dataset shape: {self.small_df.shape}")
        print(f"Small dataset columns: {list(self.small_df.columns)}")
        
        # Load large dataset
        self.large_df = pd.read_csv('large_feature_engineering_dataset.csv')
        print(f"Large dataset shape: {self.large_df.shape}")
        print(f"Large dataset columns: {list(self.large_df.columns)}")
        
        return self.small_df, self.large_df
    
    def explore_data(self, df, dataset_name):
        """Comprehensive data exploration"""
        print(f"\n{'='*20} {dataset_name.upper()} DATASET EXPLORATION {'='*20}")
        
        # Basic info
        print(f"\nDataset Info:")
        print(f"Shape: {df.shape}")
        print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Data types
        print(f"\nData Types:")
        print(df.dtypes)
        
        # Missing values
        print(f"\nMissing Values:")
        missing_data = df.isnull().sum()
        missing_percent = (missing_data / len(df)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing_data,
            'Missing Percentage': missing_percent
        })
        print(missing_df[missing_df['Missing Count'] > 0])
        
        # Descriptive statistics
        print(f"\nDescriptive Statistics:")
        print(df.describe(include='all'))
        
        # Unique values for categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            print(f"\nCategorical Columns Analysis:")
            for col in categorical_cols:
                print(f"\n{col}:")
                print(f"Unique values: {df[col].nunique()}")
                print(f"Value counts:")
                print(df[col].value_counts().head())
        
        return df
    
    def detect_outliers(self, df, column):
        """Detect outliers using IQR method"""
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        return outliers, lower_bound, upper_bound
    
    def create_visualizations(self, df, dataset_name):
        """Create comprehensive visualizations"""
        print(f"\n{'='*20} CREATING VISUALIZATIONS FOR {dataset_name.upper()} {'='*20}")
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Feature Engineering Analysis - {dataset_name.title()} Dataset', fontsize=16)
        
        # 1. Age distribution
        axes[0, 0].hist(df['Age'].dropna(), bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Age Distribution')
        axes[0, 0].set_xlabel('Age')
        axes[0, 0].set_ylabel('Frequency')
        
        # 2. Salary distribution
        axes[0, 1].hist(df['Salary'].dropna(), bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[0, 1].set_title('Salary Distribution')
        axes[0, 1].set_xlabel('Salary')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. Experience vs Salary scatter
        axes[0, 2].scatter(df['Experience'], df['Salary'], alpha=0.6, color='orange')
        axes[0, 2].set_title('Experience vs Salary')
        axes[0, 2].set_xlabel('Experience (Years)')
        axes[0, 2].set_ylabel('Salary')
        
        # 4. Department distribution
        if 'Department' in df.columns:
            dept_counts = df['Department'].value_counts()
            axes[1, 0].bar(dept_counts.index, dept_counts.values, color='lightcoral')
            axes[1, 0].set_title('Department Distribution')
            axes[1, 0].set_xlabel('Department')
            axes[1, 0].set_ylabel('Count')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Education distribution
        if 'Education' in df.columns:
            edu_counts = df['Education'].value_counts()
            axes[1, 1].bar(edu_counts.index, edu_counts.values, color='lightblue')
            axes[1, 1].set_title('Education Distribution')
            axes[1, 1].set_xlabel('Education Level')
            axes[1, 1].set_ylabel('Count')
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 6. Correlation heatmap for numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            corr_matrix = df[numerical_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                       ax=axes[1, 2], square=True)
            axes[1, 2].set_title('Correlation Heatmap')
        
        plt.tight_layout()
        plt.savefig(f'{dataset_name}_exploratory_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Additional visualizations for large dataset
        if dataset_name == 'large' and 'City' in df.columns:
            self.create_advanced_visualizations(df)
    
    def create_advanced_visualizations(self, df):
        """Create advanced visualizations for the large dataset"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Advanced Feature Analysis - Large Dataset', fontsize=16)
        
        # 1. Salary by Department
        if 'Department' in df.columns:
            dept_salary = df.groupby('Department')['Salary'].mean().sort_values(ascending=False)
            axes[0, 0].bar(dept_salary.index, dept_salary.values, color='lightgreen')
            axes[0, 0].set_title('Average Salary by Department')
            axes[0, 0].set_xlabel('Department')
            axes[0, 0].set_ylabel('Average Salary')
            axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Salary by City
        if 'City' in df.columns:
            city_salary = df.groupby('City')['Salary'].mean().sort_values(ascending=False)
            axes[0, 1].bar(city_salary.index, city_salary.values, color='lightcoral')
            axes[0, 1].set_title('Average Salary by City')
            axes[0, 1].set_xlabel('City')
            axes[0, 1].set_ylabel('Average Salary')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Performance Rating Distribution
        if 'Performance_Rating' in df.columns:
            perf_counts = df['Performance_Rating'].value_counts().sort_index()
            axes[1, 0].bar(perf_counts.index, perf_counts.values, color='gold')
            axes[1, 0].set_title('Performance Rating Distribution')
            axes[1, 0].set_xlabel('Performance Rating')
            axes[1, 0].set_ylabel('Count')
        
        # 4. Remote Work vs Salary
        if 'Remote_Work' in df.columns:
            remote_salary = df.groupby('Remote_Work')['Salary'].mean()
            axes[1, 1].bar(['No Remote', 'Remote'], remote_salary.values, color='lightblue')
            axes[1, 1].set_title('Average Salary by Remote Work Status')
            axes[1, 1].set_xlabel('Remote Work')
            axes[1, 1].set_ylabel('Average Salary')
        
        plt.tight_layout()
        plt.savefig('large_dataset_advanced_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def perform_feature_engineering(self, df, dataset_name):
        """Perform comprehensive feature engineering"""
        print(f"\n{'='*20} FEATURE ENGINEERING FOR {dataset_name.upper()} {'='*20}")
        
        # Create a copy for feature engineering
        df_engineered = df.copy()
        
        # 1. Handle missing values
        print("\n1. Handling Missing Values...")
        
        # For numerical columns, use median imputation
        numerical_cols = df_engineered.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df_engineered[col].isnull().sum() > 0:
                median_val = df_engineered[col].median()
                df_engineered[col].fillna(median_val, inplace=True)
                print(f"   Filled missing values in {col} with median: {median_val:.2f}")
        
        # For categorical columns, use mode imputation
        categorical_cols = df_engineered.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_engineered[col].isnull().sum() > 0:
                mode_val = df_engineered[col].mode()[0]
                df_engineered[col].fillna(mode_val, inplace=True)
                print(f"   Filled missing values in {col} with mode: {mode_val}")
        
        # 2. Create new features
        print("\n2. Creating New Features...")
        
        # Age groups
        df_engineered['Age_Group'] = pd.cut(df_engineered['Age'], 
                                          bins=[0, 25, 35, 45, 55, 100], 
                                          labels=['Young', 'Early Career', 'Mid Career', 'Senior', 'Veteran'])
        print("   Created Age_Group feature")
        
        # Salary categories
        salary_quantiles = df_engineered['Salary'].quantile([0.33, 0.67])
        df_engineered['Salary_Category'] = pd.cut(df_engineered['Salary'], 
                                                bins=[0, salary_quantiles[0.33], salary_quantiles[0.67], float('inf')], 
                                                labels=['Low', 'Medium', 'High'])
        print("   Created Salary_Category feature")
        
        # Experience level
        if 'Experience' in df_engineered.columns:
            df_engineered['Experience_Level'] = pd.cut(df_engineered['Experience'], 
                                                     bins=[0, 5, 10, 20, float('inf')], 
                                                     labels=['Junior', 'Mid-Level', 'Senior', 'Expert'])
            print("   Created Experience_Level feature")
        
        # 3. Create interaction features
        print("\n3. Creating Interaction Features...")
        
        # Age-Experience interaction
        if 'Experience' in df_engineered.columns:
            df_engineered['Age_Experience_Ratio'] = df_engineered['Age'] / (df_engineered['Experience'] + 1)
            print("   Created Age_Experience_Ratio feature")
        
        # Salary per year of experience
        if 'Experience' in df_engineered.columns:
            df_engineered['Salary_Per_Year'] = df_engineered['Salary'] / (df_engineered['Experience'] + 1)
            print("   Created Salary_Per_Year feature")
        
        # 4. Create polynomial features for key numerical variables
        print("\n4. Creating Polynomial Features...")
        
        df_engineered['Age_Squared'] = df_engineered['Age'] ** 2
        df_engineered['Salary_Squared'] = df_engineered['Salary'] ** 2
        if 'Experience' in df_engineered.columns:
            df_engineered['Experience_Squared'] = df_engineered['Experience'] ** 2
        print("   Created polynomial features for Age, Salary, and Experience")
        
        # 5. Create domain-specific features for large dataset
        if dataset_name == 'large':
            print("\n5. Creating Domain-Specific Features...")
            
            # Bonus percentage
            if 'Bonus' in df_engineered.columns:
                df_engineered['Bonus_Percentage'] = (df_engineered['Bonus'] / df_engineered['Salary']) * 100
                print("   Created Bonus_Percentage feature")
            
            # Total compensation
            if 'Bonus' in df_engineered.columns:
                df_engineered['Total_Compensation'] = df_engineered['Salary'] + df_engineered['Bonus']
                print("   Created Total_Compensation feature")
            
            # Performance-Salary ratio
            if 'Performance_Rating' in df_engineered.columns:
                df_engineered['Performance_Salary_Ratio'] = df_engineered['Performance_Rating'] / (df_engineered['Salary'] / 10000)
                print("   Created Performance_Salary_Ratio feature")
        
        # 6. Encode categorical variables
        print("\n6. Encoding Categorical Variables...")
        
        # Label encoding for ordinal categories
        label_encoders = {}
        for col in ['Age_Group', 'Salary_Category', 'Experience_Level']:
            if col in df_engineered.columns:
                le = LabelEncoder()
                df_engineered[f'{col}_Encoded'] = le.fit_transform(df_engineered[col].astype(str))
                label_encoders[col] = le
                print(f"   Label encoded {col}")
        
        # One-hot encoding for nominal categories
        nominal_cols = ['Department', 'Education']
        if dataset_name == 'large':
            nominal_cols.extend(['City'])
        
        for col in nominal_cols:
            if col in df_engineered.columns:
                dummies = pd.get_dummies(df_engineered[col], prefix=col)
                df_engineered = pd.concat([df_engineered, dummies], axis=1)
                print(f"   One-hot encoded {col}")
        
        print(f"\nFeature engineering completed. New shape: {df_engineered.shape}")
        print(f"New features created: {len(df_engineered.columns) - len(df.columns)}")
        
        return df_engineered
    
    def build_predictive_model(self, df_engineered, target_col='Salary'):
        """Build and evaluate a predictive model"""
        print(f"\n{'='*20} BUILDING PREDICTIVE MODEL {'='*20}")
        
        # Select features for modeling
        exclude_cols = [target_col, 'Age_Group', 'Salary_Category', 'Experience_Level', 
                       'Department', 'Education']
        if 'City' in df_engineered.columns:
            exclude_cols.append('City')
        
        feature_cols = [col for col in df_engineered.columns if col not in exclude_cols]
        
        # Prepare data
        X = df_engineered[feature_cols].select_dtypes(include=[np.number])
        y = df_engineered[target_col]
        
        # Remove any remaining NaN values
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[mask]
        y = y[mask]
        
        print(f"Features used: {len(X.columns)}")
        print(f"Training samples: {len(X)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Create pipeline
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
        ])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = pipeline.predict(X_test)
        
        # Evaluate model
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nModel Performance:")
        print(f"RMSE: ${rmse:,.2f}")
        print(f"R² Score: {r2:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': pipeline.named_steps['regressor'].feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print(f"\nTop 10 Most Important Features:")
        print(feature_importance.head(10))
        
        # Cross-validation (with smaller dataset for large dataset to avoid memory issues)
        if len(X) > 50000:
            # Use smaller sample for cross-validation on large dataset
            sample_size = min(10000, len(X))
            indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X.iloc[indices]
            y_sample = y.iloc[indices]
            cv_scores = cross_val_score(pipeline, X_sample, y_sample, cv=3, scoring='r2')
        else:
            cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='r2')
        
        print(f"\nCross-validation R² scores: {cv_scores}")
        print(f"Mean CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return pipeline, feature_importance
    
    def generate_report(self, small_df, large_df, small_engineered, large_engineered):
        """Generate comprehensive analysis report"""
        print(f"\n{'='*60}")
        print("COMPREHENSIVE FEATURE ENGINEERING REPORT")
        print(f"{'='*60}")
        
        report = f"""
# Feature Engineering Analysis Report

## Executive Summary
This report presents a comprehensive feature engineering analysis performed on employee datasets
to improve predictive modeling capabilities for salary prediction and employee analytics.

## Dataset Overview

### Small Dataset
- **Records**: {len(small_df)}
- **Features**: {len(small_df.columns)}
- **Missing Values**: {small_df.isnull().sum().sum()}

### Large Dataset  
- **Records**: {len(large_df)}
- **Features**: {len(large_df.columns)}
- **Missing Values**: {large_df.isnull().sum().sum()}

## Feature Engineering Techniques Applied

### 1. Missing Value Imputation
- **Numerical Features**: Median imputation
- **Categorical Features**: Mode imputation

### 2. Feature Creation
- **Age Groups**: Young, Early Career, Mid Career, Senior, Veteran
- **Salary Categories**: Low, Medium, High (based on quantiles)
- **Experience Levels**: Junior, Mid-Level, Senior, Expert

### 3. Interaction Features
- Age-Experience Ratio
- Salary per Year of Experience
- Performance-Salary Ratio (large dataset)
- Bonus Percentage (large dataset)

### 4. Polynomial Features
- Squared terms for Age, Salary, and Experience

### 5. Categorical Encoding
- **Label Encoding**: Ordinal categories (Age Group, Salary Category, Experience Level)
- **One-Hot Encoding**: Nominal categories (Department, Education, City)

## Results Summary

### Small Dataset
- **Original Features**: {len(small_df.columns)}
- **Engineered Features**: {len(small_engineered.columns)}
- **New Features Created**: {len(small_engineered.columns) - len(small_df.columns)}

### Large Dataset
- **Original Features**: {len(large_df.columns)}
- **Engineered Features**: {len(large_engineered.columns)}
- **New Features Created**: {len(large_engineered.columns) - len(large_df.columns)}

## Key Insights

1. **Data Quality**: Identified and handled missing values in Experience and other fields
2. **Feature Relationships**: Created meaningful interaction features
3. **Categorical Processing**: Applied appropriate encoding strategies
4. **Domain Knowledge**: Incorporated business logic into feature creation

## Recommendations

1. **Model Deployment**: Use engineered features for improved predictive performance
2. **Feature Monitoring**: Track feature importance and drift over time
3. **Continuous Improvement**: Regularly update feature engineering pipeline
4. **Business Integration**: Incorporate domain expertise for feature creation

## Technical Implementation

The feature engineering pipeline includes:
- Automated missing value handling
- Feature creation based on business rules
- Appropriate encoding strategies
- Model performance evaluation
- Cross-validation for robustness

This comprehensive approach ensures robust and interpretable features for predictive modeling.
"""
        
        # Save report
        with open('feature_engineering_report.md', 'w') as f:
            f.write(report)
        
        print("Report generated and saved as 'feature_engineering_report.md'")
        print(report)
        
        return report

def main():
    """Main execution function"""
    print("Feature Engineering Analysis - Data Science Capstone Project")
    print("=" * 60)
    
    # Initialize analysis
    analysis = FeatureEngineeringAnalysis()
    
    # Load data
    small_df, large_df = analysis.load_data()
    
    # Explore data
    small_df = analysis.explore_data(small_df, 'small')
    large_df = analysis.explore_data(large_df, 'large')
    
    # Create visualizations
    analysis.create_visualizations(small_df, 'small')
    analysis.create_visualizations(large_df, 'large')
    
    # Perform feature engineering
    small_engineered = analysis.perform_feature_engineering(small_df, 'small')
    large_engineered = analysis.perform_feature_engineering(large_df, 'large')
    
    # Build predictive models
    print("\n" + "="*60)
    print("SMALL DATASET MODELING")
    print("="*60)
    small_model, small_importance = analysis.build_predictive_model(small_engineered)
    
    print("\n" + "="*60)
    print("LARGE DATASET MODELING")
    print("="*60)
    large_model, large_importance = analysis.build_predictive_model(large_engineered)
    
    # Generate comprehensive report
    analysis.generate_report(small_df, large_df, small_engineered, large_engineered)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Files generated:")
    print("- small_exploratory_analysis.png")
    print("- large_exploratory_analysis.png")
    print("- large_dataset_advanced_analysis.png")
    print("- feature_engineering_report.md")

if __name__ == "__main__":
    main()
