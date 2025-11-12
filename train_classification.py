import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import classification_report, confusion_matrix
import mlflow
import mlflow.sklearn
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

class ClassificationModelTrainer:
    def __init__(self, experiment_name="EMI_Classification"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load preprocessed data"""
        print("Loading classification data...")
        self.X_train = pd.DataFrame(np.load('data/processed/X_train_clf.npy'))
        self.X_val = pd.DataFrame(np.load('data/processed/X_val_clf.npy'))
        self.X_test = pd.DataFrame(np.load('data/processed/X_test_clf.npy'))
        self.y_train = np.load('data/processed/y_train_clf.npy')
        self.y_val = np.load('data/processed/y_val_clf.npy')
        self.y_test = np.load('data/processed/y_test_clf.npy')
        print(f"✓ Data loaded - Train: {len(self.X_train)}, Val: {len(self.X_val)}, Test: {len(self.X_test)}")
    
    def evaluate_model(self, model, X, y, dataset_name=""):
        """Evaluate model and return metrics"""
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X) if hasattr(model, 'predict_proba') else None
        
        metrics = {
            f'{dataset_name}_accuracy': accuracy_score(y, y_pred),
            f'{dataset_name}_precision': precision_score(y, y_pred, average='weighted'),
            f'{dataset_name}_recall': recall_score(y, y_pred, average='weighted'),
            f'{dataset_name}_f1_score': f1_score(y, y_pred, average='weighted')
        }
        
        # ROC AUC for multiclass
        if y_pred_proba is not None:
            try:
                metrics[f'{dataset_name}_roc_auc'] = roc_auc_score(y, y_pred_proba, multi_class='ovr', average='weighted')
            except:
                metrics[f'{dataset_name}_roc_auc'] = 0.0
        
        return metrics, y_pred
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        os.makedirs('reports/classification', exist_ok=True)
        plt.savefig(f'reports/classification/cm_{model_name}.png')
        plt.close()
        return f'reports/classification/cm_{model_name}.png'
    
    def train_logistic_regression(self):
        """Train Logistic Regression"""
        print("\n" + "="*60)
        print("Training Logistic Regression...")
        print("="*60)
        
        with mlflow.start_run(run_name="Logistic_Regression"):
            # Parameters
            params = {
                'max_iter': 1000,
                'random_state': 42,
                'multi_class': 'multinomial',
                'solver': 'lbfgs'
            }
            
            # Train model
            model = LogisticRegression(**params)
            model.fit(self.X_train, self.y_train)
            
            # Evaluate
            train_metrics, _ = self.evaluate_model(model, self.X_train, self.y_train, "train")
            val_metrics, y_val_pred = self.evaluate_model(model, self.X_val, self.y_val, "val")
            test_metrics, y_test_pred = self.evaluate_model(model, self.X_test, self.y_test, "test")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics({**train_metrics, **val_metrics, **test_metrics})
            
            # Save confusion matrix
            cm_path = self.plot_confusion_matrix(self.y_test, y_test_pred, "LogisticRegression")
            mlflow.log_artifact(cm_path)
            
            # Save model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Logistic Regression'] = model
            self.results['Logistic Regression'] = {**test_metrics}
            
            print(f"✓ Test Accuracy: {test_metrics['test_accuracy']:.4f}")
            print(f"✓ Test F1-Score: {test_metrics['test_f1_score']:.4f}")
    
    def train_random_forest(self):
        """Train Random Forest Classifier"""
        print("\n" + "="*60)
        print("Training Random Forest Classifier...")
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
            model = RandomForestClassifier(**params)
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
            fi_path = 'reports/classification/feature_importance_rf.png'
            plt.savefig(fi_path)
            plt.close()
            mlflow.log_artifact(fi_path)
            
            # Save confusion matrix
            cm_path = self.plot_confusion_matrix(self.y_test, y_test_pred, "RandomForest")
            mlflow.log_artifact(cm_path)
            
            # Save model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Random Forest'] = model
            self.results['Random Forest'] = {**test_metrics}
            
            print(f"✓ Test Accuracy: {test_metrics['test_accuracy']:.4f}")
            print(f"✓ Test F1-Score: {test_metrics['test_f1_score']:.4f}")
    
    def train_xgboost(self):
        """Train XGBoost Classifier"""
        print("\n" + "="*60)
        print("Training XGBoost Classifier...")
        print("="*60)
        
        with mlflow.start_run(run_name="XGBoost"):
            # Encode labels for XGBoost
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y_train_encoded = le.fit_transform(self.y_train)
            y_val_encoded = le.transform(self.y_val)
            y_test_encoded = le.transform(self.y_test)
            
            # Parameters
            params = {
                'n_estimators': 200,
                'max_depth': 10,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'n_jobs': -1,
                'eval_metric': 'mlogloss'
            }
            
            # Train model
            model = XGBClassifier(**params)
            model.fit(self.X_train, y_train_encoded)
            
            # Evaluate (need to transform predictions back)
            y_train_pred_encoded = model.predict(self.X_train)
            y_val_pred_encoded = model.predict(self.X_val)
            y_test_pred_encoded = model.predict(self.X_test)
            
            y_train_pred = le.inverse_transform(y_train_pred_encoded)
            y_val_pred = le.inverse_transform(y_val_pred_encoded)
            y_test_pred = le.inverse_transform(y_test_pred_encoded)
            
            train_metrics = {
                'train_accuracy': accuracy_score(self.y_train, y_train_pred),
                'train_precision': precision_score(self.y_train, y_train_pred, average='weighted'),
                'train_recall': recall_score(self.y_train, y_train_pred, average='weighted'),
                'train_f1_score': f1_score(self.y_train, y_train_pred, average='weighted')
            }
            
            val_metrics = {
                'val_accuracy': accuracy_score(self.y_val, y_val_pred),
                'val_precision': precision_score(self.y_val, y_val_pred, average='weighted'),
                'val_recall': recall_score(self.y_val, y_val_pred, average='weighted'),
                'val_f1_score': f1_score(self.y_val, y_val_pred, average='weighted')
            }
            
            test_metrics = {
                'test_accuracy': accuracy_score(self.y_test, y_test_pred),
                'test_precision': precision_score(self.y_test, y_test_pred, average='weighted'),
                'test_recall': recall_score(self.y_test, y_test_pred, average='weighted'),
                'test_f1_score': f1_score(self.y_test, y_test_pred, average='weighted')
            }
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics({**train_metrics, **val_metrics, **test_metrics})
            
            # Save confusion matrix
            cm_path = self.plot_confusion_matrix(self.y_test, y_test_pred, "XGBoost")
            mlflow.log_artifact(cm_path)
            
            # Save model with label encoder
            mlflow.sklearn.log_model(model, "model")
            joblib.dump(le, 'models/xgb_label_encoder.pkl')
            
            # Store model with label encoder
            self.models['XGBoost'] = {'model': model, 'label_encoder': le}
            self.results['XGBoost'] = {**test_metrics}
            
            print(f"✓ Test Accuracy: {test_metrics['test_accuracy']:.4f}")
            print(f"✓ Test F1-Score: {test_metrics['test_f1_score']:.4f}")
    
    def train_gradient_boosting(self):
        """Train Gradient Boosting Classifier"""
        print("\n" + "="*60)
        print("Training Gradient Boosting Classifier...")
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
            model = GradientBoostingClassifier(**params)
            model.fit(self.X_train, self.y_train)
            
            # Evaluate
            train_metrics, _ = self.evaluate_model(model, self.X_train, self.y_train, "train")
            val_metrics, y_val_pred = self.evaluate_model(model, self.X_val, self.y_val, "val")
            test_metrics, y_test_pred = self.evaluate_model(model, self.X_test, self.y_test, "test")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics({**train_metrics, **val_metrics, **test_metrics})
            
            # Save confusion matrix
            cm_path = self.plot_confusion_matrix(self.y_test, y_test_pred, "GradientBoosting")
            mlflow.log_artifact(cm_path)
            
            # Save model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Gradient Boosting'] = model
            self.results['Gradient Boosting'] = {**test_metrics}
            
            print(f"✓ Test Accuracy: {test_metrics['test_accuracy']:.4f}")
            print(f"✓ Test F1-Score: {test_metrics['test_f1_score']:.4f}")
    
    def compare_models(self):
        """Compare all models and select the best"""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        results_df = pd.DataFrame(self.results).T
        results_df = results_df.sort_values('test_accuracy', ascending=False)
        
        print("\n", results_df)
        
        # Select best model
        best_model_name = results_df.index[0]
        best_model = self.models[best_model_name]
        
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"   Accuracy: {results_df.loc[best_model_name, 'test_accuracy']:.4f}")
        print(f"   F1-Score: {results_df.loc[best_model_name, 'test_f1_score']:.4f}")
        
        # Save best model
        os.makedirs('models/classification', exist_ok=True)
        if best_model_name == 'XGBoost':
            joblib.dump(best_model['model'], 'models/classification/best_model.pkl')
            joblib.dump(best_model['label_encoder'], 'models/classification/label_encoder.pkl')
        else:
            joblib.dump(best_model, 'models/classification/best_model.pkl')
        
        # Save model info
        with open('models/classification/model_info.txt', 'w') as f:
            f.write(f"Best Classification Model: {best_model_name}\n")
            f.write(f"Test Accuracy: {results_df.loc[best_model_name, 'test_accuracy']:.4f}\n")
            f.write(f"Test F1-Score: {results_df.loc[best_model_name, 'test_f1_score']:.4f}\n")
        
        print(f"\n✓ Best model saved to models/classification/")
        
        return best_model_name, best_model


def main():
    """Main training pipeline"""
    print("\n" + "="*60)
    print("CLASSIFICATION MODEL TRAINING")
    print("="*60)
    
    # Initialize trainer
    trainer = ClassificationModelTrainer()
    
    # Load data
    trainer.load_data()
    
    # Train all models
    trainer.train_logistic_regression()
    trainer.train_random_forest()
    trainer.train_xgboost()
    trainer.train_gradient_boosting()
    
    # Compare and select best
    trainer.compare_models()
    
    print("\n" + "="*60)
    print("CLASSIFICATION TRAINING COMPLETE!")
    print("="*60)
    print("\nView MLflow UI with: mlflow ui")


if __name__ == "__main__":
    main()