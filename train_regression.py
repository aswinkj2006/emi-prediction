import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
import mlflow
import mlflow.sklearn
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

class RegressionModelTrainer:
    def __init__(self, experiment_name="EMI_Regression"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load preprocessed data"""
        print("Loading regression data...")
        self.X_train = pd.DataFrame(np.load('data/processed/X_train_reg.npy'))
        self.X_val = pd.DataFrame(np.load('data/processed/X_val_reg.npy'))
        self.X_test = pd.DataFrame(np.load('data/processed/X_test_reg.npy'))
        self.y_train = np.load('data/processed/y_train_reg.npy')
        self.y_val = np.load('data/processed/y_val_reg.npy')
        self.y_test = np.load('data/processed/y_test_reg.npy')
        print(f"✓ Data loaded - Train: {len(self.X_train)}, Val: {len(self.X_val)}, Test: {len(self.X_test)}")
    
    def evaluate_model(self, model, X, y, dataset_name=""):
        """Evaluate model and return metrics"""
        y_pred = model.predict(X)
        
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        # MAPE (handling division by zero)
        try:
            mape = mean_absolute_percentage_error(y, y_pred) * 100
        except:
            mape = np.mean(np.abs((y - y_pred) / (y + 1))) * 100
        
        metrics = {
            f'{dataset_name}_rmse': rmse,
            f'{dataset_name}_mae': mae,
            f'{dataset_name}_r2': r2,
            f'{dataset_name}_mape': mape
        }
        
        return metrics, y_pred
    
    def plot_predictions(self, y_true, y_pred, model_name):
        """Plot actual vs predicted"""
        plt.figure(figsize=(10, 6))
        plt.scatter(y_true, y_pred, alpha=0.5, s=10)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Actual Max EMI')
        plt.ylabel('Predicted Max EMI')
        plt.title(f'Actual vs Predicted - {model_name}')
        plt.tight_layout()
        
        os.makedirs('reports/regression', exist_ok=True)
        path = f'reports/regression/predictions_{model_name}.png'
        plt.savefig(path)
        plt.close()
        return path
    
    def plot_residuals(self, y_true, y_pred, model_name):
        """Plot residuals"""
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Residual plot
        axes[0].scatter(y_pred, residuals, alpha=0.5, s=10)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Values')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title(f'Residual Plot - {model_name}')
        
        # Residual distribution
        axes[1].hist(residuals, bins=50, edgecolor='black')
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title(f'Residual Distribution - {model_name}')
        
        plt.tight_layout()
        path = f'reports/regression/residuals_{model_name}.png'
        plt.savefig(path)
        plt.close()
        return path
    
    def train_linear_regression(self):
        """Train Linear Regression"""
        print("\n" + "="*60)
        print("Training Linear Regression...")
        print("="*60)
        
        with mlflow.start_run(run_name="Linear_Regression"):
            # Parameters
            params = {
                'fit_intercept': True,
                'n_jobs': -1
            }
            
            # Train model
            model = LinearRegression(**params)
            model.fit(self.X_train, self.y_train)
            
            # Evaluate
            train_metrics, _ = self.evaluate_model(model, self.X_train, self.y_train, "train")
            val_metrics, y_val_pred = self.evaluate_model(model, self.X_val, self.y_val, "val")
            test_metrics, y_test_pred = self.evaluate_model(model, self.X_test, self.y_test, "test")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics({**train_metrics, **val_metrics, **test_metrics})
            
            # Save plots
            pred_path = self.plot_predictions(self.y_test, y_test_pred, "LinearRegression")
            resid_path = self.plot_residuals(self.y_test, y_test_pred, "LinearRegression")
            mlflow.log_artifact(pred_path)
            mlflow.log_artifact(resid_path)
            
            # Save model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Linear Regression'] = model
            self.results['Linear Regression'] = {**test_metrics}
            
            print(f"✓ Test RMSE: {test_metrics['test_rmse']:.2f}")
            print(f"✓ Test R²: {test_metrics['test_r2']:.4f}")
            print(f"✓ Test MAPE: {test_metrics['test_mape']:.2f}%")
    
    def train_random_forest(self):
        """Train Random Forest Regressor"""
        print("\n" + "="*60)
        print("Training Random Forest Regressor...")
        print("="*60)
        
        with mlflow.start_run(run_name="Random_Forest"):
            # Parameters
            params = {
                'n_estimators': 200,
                'max_depth': 20,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': 42,
                'n_jobs': -1
            }
            
            # Train model
            model = RandomForestRegressor(**params)
            model.fit(self.X_train, self.y_train)
            
            # Evaluate
            train_metrics, _ = self.evaluate_model(model, self.X_train, self.y_train, "train")
            val_metrics, y_val_pred = self.evaluate_model(model, self.X_val, self.y_val, "val")
            test_metrics, y_test_pred = self.evaluate_model(model, self.X_test, self.y_test, "test")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics({**train_metrics, **val_metrics, **test_metrics})
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': [f'feature_{i}' for i in range(len(model.feature_importances_))],
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(20)
            
            plt.figure(figsize=(10, 6))
            plt.barh(feature_importance['feature'], feature_importance['importance'])
            plt.xlabel('Importance')
            plt.title('Top 20 Feature Importances - Random Forest')
            plt.tight_layout()
            fi_path = 'reports/regression/feature_importance_rf.png'
            plt.savefig(fi_path)
            plt.close()
            mlflow.log_artifact(fi_path)
            
            # Save plots
            pred_path = self.plot_predictions(self.y_test, y_test_pred, "RandomForest")
            resid_path = self.plot_residuals(self.y_test, y_test_pred, "RandomForest")
            mlflow.log_artifact(pred_path)
            mlflow.log_artifact(resid_path)
            
            # Save model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Random Forest'] = model
            self.results['Random Forest'] = {**test_metrics}
            
            print(f"✓ Test RMSE: {test_metrics['test_rmse']:.2f}")
            print(f"✓ Test R²: {test_metrics['test_r2']:.4f}")
            print(f"✓ Test MAPE: {test_metrics['test_mape']:.2f}%")
    
    def train_xgboost(self):
        """Train XGBoost Regressor"""
        print("\n" + "="*60)
        print("Training XGBoost Regressor...")
        print("="*60)
        
        with mlflow.start_run(run_name="XGBoost"):
            # Parameters
            params = {
                'n_estimators': 200,
                'max_depth': 10,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'n_jobs': -1
            }
            
            # Train model
            model = XGBRegressor(**params)
            model.fit(self.X_train, self.y_train)
            
            # Evaluate
            train_metrics, _ = self.evaluate_model(model, self.X_train, self.y_train, "train")
            val_metrics, y_val_pred = self.evaluate_model(model, self.X_val, self.y_val, "val")
            test_metrics, y_test_pred = self.evaluate_model(model, self.X_test, self.y_test, "test")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics({**train_metrics, **val_metrics, **test_metrics})
            
            # Save plots
            pred_path = self.plot_predictions(self.y_test, y_test_pred, "XGBoost")
            resid_path = self.plot_residuals(self.y_test, y_test_pred, "XGBoost")
            mlflow.log_artifact(pred_path)
            mlflow.log_artifact(resid_path)
            
            # Save model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['XGBoost'] = model
            self.results['XGBoost'] = {**test_metrics}
            
            print(f"✓ Test RMSE: {test_metrics['test_rmse']:.2f}")
            print(f"✓ Test R²: {test_metrics['test_r2']:.4f}")
            print(f"✓ Test MAPE: {test_metrics['test_mape']:.2f}%")
    
    def train_gradient_boosting(self):
        """Train Gradient Boosting Regressor"""
        print("\n" + "="*60)
        print("Training Gradient Boosting Regressor...")
        print("="*60)
        
        with mlflow.start_run(run_name="Gradient_Boosting"):
            # Parameters
            params = {
                'n_estimators': 150,
                'max_depth': 8,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'random_state': 42
            }
            
            # Train model
            model = GradientBoostingRegressor(**params)
            model.fit(self.X_train, self.y_train)
            
            # Evaluate
            train_metrics, _ = self.evaluate_model(model, self.X_train, self.y_train, "train")
            val_metrics, y_val_pred = self.evaluate_model(model, self.X_val, self.y_val, "val")
            test_metrics, y_test_pred = self.evaluate_model(model, self.X_test, self.y_test, "test")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics({**train_metrics, **val_metrics, **test_metrics})
            
            # Save plots
            pred_path = self.plot_predictions(self.y_test, y_test_pred, "GradientBoosting")
            resid_path = self.plot_residuals(self.y_test, y_test_pred, "GradientBoosting")
            mlflow.log_artifact(pred_path)
            mlflow.log_artifact(resid_path)
            
            # Save model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Gradient Boosting'] = model
            self.results['Gradient Boosting'] = {**test_metrics}
            
            print(f"✓ Test RMSE: {test_metrics['test_rmse']:.2f}")
            print(f"✓ Test R²: {test_metrics['test_r2']:.4f}")
            print(f"✓ Test MAPE: {test_metrics['test_mape']:.2f}%")
    
    def compare_models(self):
        """Compare all models and select the best"""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        results_df = pd.DataFrame(self.results).T
        results_df = results_df.sort_values('test_rmse', ascending=True)
        
        print("\n", results_df)
        
        # Select best model (lowest RMSE)
        best_model_name = results_df.index[0]
        best_model = self.models[best_model_name]
        
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"   RMSE: {results_df.loc[best_model_name, 'test_rmse']:.2f}")
        print(f"   R²: {results_df.loc[best_model_name, 'test_r2']:.4f}")
        print(f"   MAPE: {results_df.loc[best_model_name, 'test_mape']:.2f}%")
        
        # Save best model
        os.makedirs('models/regression', exist_ok=True)
        joblib.dump(best_model, 'models/regression/best_model.pkl')
        
        # Save model info
        with open('models/regression/model_info.txt', 'w') as f:
            f.write(f"Best Regression Model: {best_model_name}\n")
            f.write(f"Test RMSE: {results_df.loc[best_model_name, 'test_rmse']:.2f}\n")
            f.write(f"Test R²: {results_df.loc[best_model_name, 'test_r2']:.4f}\n")
            f.write(f"Test MAPE: {results_df.loc[best_model_name, 'test_mape']:.2f}%\n")
        
        print(f"\n✓ Best model saved to models/regression/")
        
        return best_model_name, best_model


def main():
    """Main training pipeline"""
    print("\n" + "="*60)
    print("REGRESSION MODEL TRAINING")
    print("="*60)
    
    # Initialize trainer
    trainer = RegressionModelTrainer()
    
    # Load data
    trainer.load_data()
    
    # Train all models
    trainer.train_linear_regression()
    trainer.train_random_forest()
    trainer.train_xgboost()
    trainer.train_gradient_boosting()
    
    # Compare and select best
    trainer.compare_models()
    
    print("\n" + "="*60)
    print("REGRESSION TRAINING COMPLETE!")
    print("="*60)
    print("\nView MLflow UI with: mlflow ui")


if __name__ == "__main__":
    main()