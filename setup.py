#!/usr/bin/env python
"""
Setup script for Credit Scoring Project
Initializes directories, installs dependencies, and validates setup
"""

import os
import sys
import subprocess
from pathlib import Path

def create_directories():
    """Create necessary project directories"""
    print("\n📁 Creating project directories...")
    
    directories = [
        'data',
        'models',
        'results',
        'src',
        'notebooks'
    ]
    
    for directory in directories:
        path = Path(directory)
        path.mkdir(exist_ok=True)
        print(f"  ✓ {directory}/")
    
    print("✓ All directories created!")

def check_python_version():
    """Verify Python version is 3.7 or higher"""
    print("\n🐍 Checking Python version...")
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 7:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} detected")
        return True
    else:
        print(f"❌ Python 3.7+ required. You have {version.major}.{version.minor}")
        return False

def install_dependencies():
    """Install required Python packages"""
    print("\n📦 Installing dependencies...")
    
    try:
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
        ])
        print("✓ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        return False

def verify_dataset():
    """Check if dataset exists"""
    print("\n📊 Verifying dataset...")
    
    dataset_path = Path('data/credit_risk_dataset.csv')
    
    if dataset_path.exists():
        print(f"✓ Dataset found: {dataset_path}")
        return True
    else:
        print(f"⚠️  Dataset not found at {dataset_path}")
        print("   Please place 'credit_risk_dataset.csv' in the 'data' directory")
        return False

def validate_imports():
    """Validate that all required packages can be imported"""
    print("\n✅ Validating imports...")
    
    required_modules = [
        'pandas',
        'numpy',
        'sklearn',
        'matplotlib',
        'seaborn'
    ]
    
    all_ok = True
    for module in required_modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError:
            print(f"  ❌ {module}")
            all_ok = False
    
    if all_ok:
        print("✓ All imports validated!")
    else:
        print("❌ Some imports failed. Please check requirements.txt")
    
    return all_ok

def print_project_info():
    """Print project information and next steps"""
    print("\n" + "="*60)
    print("🎉 PROJECT SETUP COMPLETE!")
    print("="*60)
    
    print("\n📋 Project Structure:")
    print("""
    CodeAlpha_ProjectName/
    ├── data/                 (place credit_risk_dataset.csv here)
    ├── src/
    │   ├── train_model.py   (run to train the model)
    │   └── predict.py       (run to make predictions)
    ├── models/              (trained model will be saved here)
    ├── results/             (visualizations will be saved here)
    ├── config.py
    ├── requirements.txt
    └── README.md
    """)
    
    print("\n🚀 Next Steps:")
    print("   1. Place 'credit_risk_dataset.csv' in the 'data/' directory")
    print("   2. Run training: python src/train_model.py")
    print("   3. Run predictions: python src/predict.py")
    print("   4. Check 'results/' for visualizations")
    print("   5. Check 'models/' for trained model")
    
    print("\n📚 Documentation:")
    print("   See README.md for comprehensive project documentation")
    
    print("\n" + "="*60)
    print("Happy coding! 🚀")
    print("="*60 + "\n")

def main():
    """Main setup function"""
    print("\n" + "="*60)
    print("CREDIT SCORING PROJECT - SETUP WIZARD")
    print("="*60)
    
    # Run setup checks
    if not check_python_version():
        sys.exit(1)
    
    create_directories()
    
    if not install_dependencies():
        print("\n⚠️  Some dependencies failed to install")
        print("Try running: pip install -r requirements.txt")
    
    if not validate_imports():
        print("\n⚠️  Some packages are not properly installed")
        sys.exit(1)
    
    verify_dataset()
    
    print_project_info()

if __name__ == "__main__":
    main()
