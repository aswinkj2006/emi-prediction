"""
EMIPredict AI - Complete Pipeline Runner
Run all steps automatically: preprocessing, training, and launch app
"""

import os
import sys
import subprocess
import time
from datetime import datetime

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f" {text}")
    print("="*70 + "\n")

def print_step(step_num, total_steps, description):
    """Print step information"""
    print(f"\n{'='*70}")
    print(f"STEP {step_num}/{total_steps}: {description}")
    print(f"{'='*70}\n")

def run_command(command, description):
    """Run a shell command and handle errors"""
    print(f"⏳ {description}...")
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=False,
            text=True
        )
        print(f"✅ {description} completed successfully!\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error during {description}")
        print(f"   Error: {str(e)}\n")
        return False
    except Exception as e:
        print(f"❌ Unexpected error during {description}")
        print(f"   Error: {str(e)}\n")
        return False

def check_file_exists(filepath, description):
    """Check if a required file exists"""
    if os.path.exists(filepath):
        print(f"✅ {description} found")
        return True
    else:
        print(f"❌ {description} not found at: {filepath}")
        return False

def check_prerequisites():
    """Check if all prerequisites are met"""
    print_header("PREREQUISITES CHECK")
    
    all_good = True
    
    # Check dataset
    if not check_file_exists('EMI_dataset.csv', 'Dataset'):
        print("   Please ensure EMI_dataset.csv is in the project root directory")
        all_good = False
    
    # Check Python scripts
    scripts = [
        ('data_preprocessing.py', 'Data preprocessing script'),
        ('train_classification.py', 'Classification training script'),
        ('train_regression.py', 'Regression training script'),
        ('app.py', 'Streamlit application')
    ]
    
    for script, desc in scripts:
        if not check_file_exists(script, desc):
            all_good = False
    
    # Check directories
    print("\n📁 Checking directories...")
    os.makedirs('data/processed', exist_ok=True)
    print("✅ data/processed/ created/verified")
    
    os.makedirs('models/classification', exist_ok=True)
    print("✅ models/classification/ created/verified")
    
    os.makedirs('models/regression', exist_ok=True)
    print("✅ models/regression/ created/verified")
    
    os.makedirs('reports/eda_visualizations', exist_ok=True)
    print("✅ reports/eda_visualizations/ created/verified")
    
    os.makedirs('reports/classification', exist_ok=True)
    print("✅ reports/classification/ created/verified")
    
    os.makedirs('reports/regression', exist_ok=True)
    print("✅ reports/regression/ created/verified")
    
    return all_good

def run_preprocessing():
    """Run data preprocessing"""
    print_step(1, 4, "DATA PREPROCESSING")
    return run_command(
        f"{sys.executable} data_preprocessing.py",
        "Data preprocessing"
    )

def run_eda():
    """Run exploratory data analysis"""
    print_step(2, 4, "EXPLORATORY DATA ANALYSIS")
    print("⚠️  EDA is optional and takes 5-10 minutes")
    response = input("Do you want to run EDA? (y/n): ").strip().lower()
    
    if response == 'y':
        return run_command(
            f"{sys.executable} eda_analysis.py",
            "Exploratory data analysis"
        )
    else:
        print("⏭️  Skipping EDA\n")
        return True

def run_classification_training():
    """Run classification model training"""
    print_step(3, 4, "CLASSIFICATION MODEL TRAINING")
    print("⚠️  This will take 10-15 minutes")
    print("    Training 4 models: Logistic Regression, Random Forest, XGBoost, Gradient Boosting\n")
    
    return run_command(
        f"{sys.executable} train_classification.py",
        "Classification model training"
    )

def run_regression_training():
    """Run regression model training"""
    print_step(4, 4, "REGRESSION MODEL TRAINING")
    print("⚠️  This will take 10-15 minutes")
    print("    Training 4 models: Linear Regression, Random Forest, XGBoost, Gradient Boosting\n")
    
    return run_command(
        f"{sys.executable} train_regression.py",
        "Regression model training"
    )

def launch_mlflow():
    """Launch MLflow UI"""
    print_header("MLFLOW UI")
    print("🔬 Launching MLflow UI...")
    print("📊 Access at: http://localhost:5000")
    print("⚠️  MLflow will run in the background")
    print("💡 Press Ctrl+C to stop MLflow and continue to Streamlit\n")
    
    try:
        subprocess.Popen(
            ['mlflow', 'ui'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print("✅ MLflow UI started successfully!\n")
        time.sleep(2)
        return True
    except Exception as e:
        print(f"❌ Could not start MLflow UI: {str(e)}")
        print("   You can start it manually with: mlflow ui\n")
        return False

def launch_streamlit():
    """Launch Streamlit application"""
    print_header("STREAMLIT APPLICATION")
    print("🚀 Launching Streamlit app...")
    print("🌐 Access at: http://localhost:8501")
    print("⚠️  Press Ctrl+C to stop the application\n")
    
    try:
        subprocess.run(
            ['streamlit', 'run', 'app.py'],
            check=True
        )
    except KeyboardInterrupt:
        print("\n\n⏹️  Streamlit app stopped by user")
    except Exception as e:
        print(f"\n❌ Error launching Streamlit: {str(e)}")
        print("   You can start it manually with: streamlit run app.py\n")

def print_summary(success_steps):
    """Print execution summary"""
    print_header("EXECUTION SUMMARY")
    
    print("✅ Completed Steps:")
    for step in success_steps:
        print(f"   ✓ {step}")
    
    print("\n📁 Generated Files:")
    
    if os.path.exists('data/processed/processed_data.csv'):
        print("   ✓ Processed dataset")
    
    if os.path.exists('models/classification/best_model.pkl'):
        print("   ✓ Best classification model")
    
    if os.path.exists('models/regression/best_model.pkl'):
        print("   ✓ Best regression model")
    
    if os.path.exists('reports/eda_visualizations'):
        viz_count = len([f for f in os.listdir('reports/eda_visualizations') if f.endswith('.html')])
        if viz_count > 0:
            print(f"   ✓ {viz_count} EDA visualizations")
    
    print("\n🎯 Next Steps:")
    print("   1. View MLflow UI at http://localhost:5000")
    print("   2. Access Streamlit app at http://localhost:8501")
    print("   3. Test predictions on the 'Predict EMI' page")
    print("   4. Explore the dashboard and analytics")
    
    print("\n📚 Documentation:")
    print("   • README.md - Complete project guide")
    print("   • mlflow_setup_guide.md - MLflow usage")
    print("   • DEPLOYMENT_GUIDE.md - Streamlit Cloud deployment")

def main():
    """Main execution function"""
    start_time = datetime.now()
    
    print("\n" + "="*70)
    print(" 💰 EMIPredict AI - Complete Pipeline Runner")
    print(" Intelligent Financial Risk Assessment Platform")
    print("="*70 + "\n")
    
    print("🎯 This script will:")
    print("   1. Check prerequisites")
    print("   2. Run data preprocessing")
    print("   3. Run EDA (optional)")
    print("   4. Train classification models (4 models)")
    print("   5. Train regression models (4 models)")
    print("   6. Launch MLflow UI")
    print("   7. Launch Streamlit application")
    
    print("\n⏱️  Total estimated time: 30-40 minutes")
    print("⚠️  Make sure EMI_dataset.csv is in the project root\n")
    
    response = input("Do you want to continue? (y/n): ").strip().lower()
    if response != 'y':
        print("❌ Execution cancelled by user")
        return
    
    success_steps = []
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n❌ Prerequisites check failed. Please fix the issues and try again.")
        return
    success_steps.append("Prerequisites check")
    
    # Run preprocessing
    if not run_preprocessing():
        print("\n❌ Data preprocessing failed. Please check the errors and try again.")
        return
    success_steps.append("Data preprocessing")
    
    # Run EDA (optional)
    if run_eda():
        success_steps.append("Exploratory data analysis")
    
    # Run classification training
    if not run_classification_training():
        print("\n❌ Classification training failed. Please check the errors.")
        response = input("Do you want to continue with regression training? (y/n): ").strip().lower()
        if response != 'y':
            return
    else:
        success_steps.append("Classification model training")
    
    # Run regression training
    if not run_regression_training():
        print("\n❌ Regression training failed. Please check the errors.")
        response = input("Do you want to continue to launch the application? (y/n): ").strip().lower()
        if response != 'y':
            return
    else:
        success_steps.append("Regression model training")
    
    # Calculate execution time
    end_time = datetime.now()
    duration = end_time - start_time
    
    print_header("TRAINING COMPLETE! 🎉")
    print(f"⏱️  Total execution time: {duration}")
    
    print_summary(success_steps)
    
    # Launch MLflow
    print("\n" + "="*70)
    response = input("\n🔬 Do you want to launch MLflow UI? (y/n): ").strip().lower()
    if response == 'y':
        launch_mlflow()
        print("💡 MLflow is running. You can view experiments at http://localhost:5000")
    
    # Launch Streamlit
    print("\n" + "="*70)
    response = input("\n🚀 Do you want to launch Streamlit application? (y/n): ").strip().lower()
    if response == 'y':
        launch_streamlit()
    
    print("\n" + "="*70)
    print(" ✅ ALL DONE!")
    print(" Thank you for using EMIPredict AI")
    print("="*70 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Execution interrupted by user")
        print("   You can resume by running individual scripts\n")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        print("   Please check the error and try again\n")
        sys.exit(1)