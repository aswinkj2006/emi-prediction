import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_data(self, filepath='EMI_dataset.csv'):
        """Load the EMI dataset"""
        print("Loading dataset...")
        # Use low_memory=False to avoid mixed-type column inference warnings
        df = pd.read_csv(filepath, low_memory=False)
        print(f"Dataset loaded: {df.shape[0]} records, {df.shape[1]} columns")
        return df
    
    def data_quality_check(self, df):
        """Comprehensive data quality assessment"""
        print("\n" + "="*50)
        print("DATA QUALITY ASSESSMENT")
        print("="*50)
        
        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"\nMissing Values Found:")
            print(missing[missing > 0])
        else:
            print("\n✓ No missing values found")
        
        # Duplicates
        duplicates = df.duplicated().sum()
        print(f"\nDuplicate Records: {duplicates}")
        
        # Data types
        print(f"\nData Types:")
        print(df.dtypes.value_counts())
        
        # Basic statistics
        print(f"\nDataset Shape: {df.shape}")
        print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        return {
            'missing_values': missing.sum(),
            'duplicates': duplicates,
            'shape': df.shape
        }
    
    def clean_data(self, df):
        """Clean and prepare data"""
        print("\nCleaning data...")
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values (if any)
        # For numerical columns, fill with median
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
        
        # For categorical columns, fill with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0], inplace=True)
        # Coerce expected numeric columns that may be stored as object dtype
        # This avoids errors like adding integers to string columns
        numeric_expected = [
            'current_emi_amount', 'monthly_salary', 'school_fees', 'college_fees',
            'travel_expenses', 'groceries_utilities', 'other_monthly_expenses',
            'monthly_rent', 'bank_balance', 'emergency_fund', 'credit_score',
            'requested_amount', 'requested_tenure', 'years_of_employment',
            'age', 'family_size', 'dependents', 'max_monthly_emi'
        ]
        for col in numeric_expected:
            if col in df.columns:
                # convert non-numeric strings to NaN, then fill with median
                df[col] = pd.to_numeric(df[col], errors='coerce')
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].median(), inplace=True)

        print(f"✓ Data cleaned: {df.shape[0]} records remaining")
        return df
    
    def feature_engineering(self, df):
        """Create advanced financial features"""
        print("\nEngineering features...")
        
        df = df.copy()
        
        # Financial Ratios
        df['debt_to_income'] = df['current_emi_amount'] / (df['monthly_salary'] + 1)
        df['expense_to_income'] = (df['school_fees'] + df['college_fees'] + 
                                    df['travel_expenses'] + df['groceries_utilities'] + 
                                    df['other_monthly_expenses']) / (df['monthly_salary'] + 1)
        
        # Total monthly obligations
        df['total_monthly_expenses'] = (df['school_fees'] + df['college_fees'] + 
                                         df['travel_expenses'] + df['groceries_utilities'] + 
                                         df['other_monthly_expenses'] + df['monthly_rent'])
        
        # Disposable income
        df['disposable_income'] = df['monthly_salary'] - df['total_monthly_expenses'] - df['current_emi_amount']
        
        # Affordability ratio
        df['affordability_ratio'] = df['disposable_income'] / (df['monthly_salary'] + 1)
        
        # Savings ratio
        df['savings_ratio'] = df['bank_balance'] / (df['monthly_salary'] * 12 + 1)
        
        # Emergency fund adequacy (months of expenses covered)
        df['emergency_fund_months'] = df['emergency_fund'] / (df['total_monthly_expenses'] + 1)
        
        # Credit risk score (normalized)
        df['credit_risk_score'] = (df['credit_score'] - 300) / 550  # Normalize to 0-1
        
        # Loan burden ratio
        df['loan_burden'] = (df['current_emi_amount'] + (df['requested_amount'] / df['requested_tenure'])) / (df['monthly_salary'] + 1)
        
        # Employment stability score
        df['employment_stability'] = df['years_of_employment'] / (df['age'] - 22 + 1)  # Normalize by working years
        
        # Family financial burden
        df['per_capita_income'] = df['monthly_salary'] / (df['family_size'] + 1)
        df['dependent_ratio'] = df['dependents'] / (df['family_size'] + 1)
        
        # Requested EMI amount
        df['requested_emi'] = df['requested_amount'] / df['requested_tenure']
        
        # Total debt if approved
        df['total_debt_ratio'] = (df['current_emi_amount'] + df['requested_emi']) / (df['monthly_salary'] + 1)
        
        print(f"✓ Created 15 new engineered features")
        return df
    
    def encode_features(self, df, fit=True):
        """Encode categorical variables"""
        print("\nEncoding categorical features...")
        
        df = df.copy()
        categorical_cols = ['gender', 'marital_status', 'education', 'employment_type', 
                           'company_type', 'house_type', 'existing_loans', 'emi_scenario']
        
        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    if col in self.label_encoders:
                        df[col] = self.label_encoders[col].transform(df[col])
        
        print(f"✓ Encoded {len(categorical_cols)} categorical features")
        return df
    
    def prepare_features(self, df, target_col, fit=True):
        """Prepare final feature set"""
        # Separate features and target
        if target_col in df.columns:
            X = df.drop([target_col], axis=1)
            y = df[target_col]
        else:
            X = df
            y = None
        
        # Remove other target column if present
        other_targets = ['emi_eligibility', 'max_monthly_emi']
        for col in other_targets:
            if col in X.columns and col != target_col:
                X = X.drop([col], axis=1)
        
        # Scale numerical features
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        return X_scaled, y
    
    def create_splits(self, X, y, test_size=0.2, val_size=0.1, random_state=42):
        """Create train-test-validation splits"""
        print("\nCreating data splits...")
        
        # First split: train+val and test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if y.dtype == 'object' else None
        )
        
        # Second split: train and validation
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=random_state, 
            stratify=y_temp if y_temp.dtype == 'object' else None
        )
        
        print(f"✓ Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_preprocessor(self, filepath='models/preprocessor.pkl'):
        """Save preprocessor objects"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'label_encoders': self.label_encoders,
            'scaler': self.scaler
        }, filepath)
        print(f"✓ Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath='models/preprocessor.pkl'):
        """Load preprocessor objects"""
        data = joblib.load(filepath)
        self.label_encoders = data['label_encoders']
        self.scaler = data['scaler']
        print(f"✓ Preprocessor loaded from {filepath}")


def main():
    """Main preprocessing pipeline"""
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load data
    df = preprocessor.load_data('EMI_dataset.csv')
    
    # Quality check
    preprocessor.data_quality_check(df)
    
    # Clean data
    df = preprocessor.clean_data(df)
    
    # Feature engineering
    df = preprocessor.feature_engineering(df)
    
    # Encode features
    df = preprocessor.encode_features(df, fit=True)
    
    # Save processed data
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/processed_data.csv', index=False)
    print("\n✓ Processed data saved to data/processed/processed_data.csv")
    
    # Prepare classification data
    print("\n" + "="*50)
    print("PREPARING CLASSIFICATION DATA")
    print("="*50)
    X_clf, y_clf = preprocessor.prepare_features(df, 'emi_eligibility', fit=True)
    X_train_clf, X_val_clf, X_test_clf, y_train_clf, y_val_clf, y_test_clf = preprocessor.create_splits(X_clf, y_clf)
    
    # Save classification data
    # Save numpy arrays (convert DataFrames/Series to ndarray to avoid object arrays)
    np.save('data/processed/X_train_clf.npy', X_train_clf.to_numpy())
    np.save('data/processed/X_val_clf.npy', X_val_clf.to_numpy())
    np.save('data/processed/X_test_clf.npy', X_test_clf.to_numpy())
    # Ensure y arrays are numeric ndarrays (avoid object dtype which forces pickling)
    def _to_numeric_ndarray(y):
        if hasattr(y, 'to_numpy'):
            arr = y.to_numpy()
        else:
            arr = np.array(y)
        if arr.dtype == object:
            # try numeric cast first
            try:
                return arr.astype(float)
            except Exception:
                # fallback to integer codes for categorical labels
                return pd.factorize(arr)[0]
        return arr

    np.save('data/processed/y_train_clf.npy', _to_numeric_ndarray(y_train_clf))
    np.save('data/processed/y_val_clf.npy', _to_numeric_ndarray(y_val_clf))
    np.save('data/processed/y_test_clf.npy', _to_numeric_ndarray(y_test_clf))
    
    # Prepare regression data
    print("\n" + "="*50)
    print("PREPARING REGRESSION DATA")
    print("="*50)
    
    # Reload and prepare for regression
    df_reg = pd.read_csv('data/processed/processed_data.csv')
    X_reg, y_reg = preprocessor.prepare_features(df_reg, 'max_monthly_emi', fit=False)
    X_train_reg, X_val_reg, X_test_reg, y_train_reg, y_val_reg, y_test_reg = preprocessor.create_splits(X_reg, y_reg)
    
    # Save regression data
    np.save('data/processed/X_train_reg.npy', X_train_reg.to_numpy())
    np.save('data/processed/X_val_reg.npy', X_val_reg.to_numpy())
    np.save('data/processed/X_test_reg.npy', X_test_reg.to_numpy())
    np.save('data/processed/y_train_reg.npy', _to_numeric_ndarray(y_train_reg))
    np.save('data/processed/y_val_reg.npy', _to_numeric_ndarray(y_val_reg))
    np.save('data/processed/y_test_reg.npy', _to_numeric_ndarray(y_test_reg))
    
    # Save preprocessor
    preprocessor.save_preprocessor('models/preprocessor.pkl')
    
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE!")
    print("="*50)
    print("\nAll data splits saved to data/processed/")
    print("Preprocessor saved to models/preprocessor.pkl")


if __name__ == "__main__":
    main()