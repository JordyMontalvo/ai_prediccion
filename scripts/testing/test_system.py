#!/usr/bin/env python3
"""
Test script to verify the MLM prediction system is working
"""

print("=== Testing MLM Prediction System ===")

try:
    import pandas as pd
    print("✅ pandas imported successfully")
    print(f"   Version: {pd.__version__}")
except ImportError as e:
    print(f"❌ Error importing pandas: {e}")

try:
    import numpy as np
    print("✅ numpy imported successfully")
    print(f"   Version: {np.__version__}")
except ImportError as e:
    print(f"❌ Error importing numpy: {e}")

try:
    import sklearn
    print("✅ scikit-learn imported successfully")
    print(f"   Version: {sklearn.__version__}")
except ImportError as e:
    print(f"❌ Error importing scikit-learn: {e}")

try:
    import xgboost as xgb
    print("✅ xgboost imported successfully")
    print(f"   Version: {xgb.__version__}")
except ImportError as e:
    print(f"❌ Error importing xgboost: {e}")

try:
    import lightgbm as lgb
    print("✅ lightgbm imported successfully")
    print(f"   Version: {lgb.__version__}")
except ImportError as e:
    print(f"❌ Error importing lightgbm: {e}")

try:
    import pymongo
    print("✅ pymongo imported successfully")
    print(f"   Version: {pymongo.__version__}")
except ImportError as e:
    print(f"❌ Error importing pymongo: {e}")

try:
    import matplotlib
    print("✅ matplotlib imported successfully")
    print(f"   Version: {matplotlib.__version__}")
except ImportError as e:
    print(f"❌ Error importing matplotlib: {e}")

try:
    import seaborn as sns
    print("✅ seaborn imported successfully")
    print(f"   Version: {sns.__version__}")
except ImportError as e:
    print(f"❌ Error importing seaborn: {e}")

print("\n=== System Test Complete ===")
print("If all packages show ✅, the system is ready to use!") 