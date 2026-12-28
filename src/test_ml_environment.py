import sys
import importlib
from importlib.metadata import version

LIBRARIES = {
    "pycaret": "pycaret",
    "mlflow": "mlflow",
    "scikit-learn": "sklearn",
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "joblib": "joblib",
    "imbalanced-learn": "imblearn",
}

print("ML ENVIRONMENT CHECK")
print("-" * 50)
print(f"Python: {sys.version}")
print(f"Executable: {sys.executable}")
print("-" * 50)

passed = 0
failed = 0

for package, module in LIBRARIES.items():
    try:
        importlib.import_module(module)
        print(f"PASS: {package}=={version(package)}")
        passed += 1
    except Exception as error:
        print(f"FAIL: {package}: {error}")
        failed += 1

print("-" * 50)
print(f"Passed: {passed}/{len(LIBRARIES)}")
print(f"Failed: {failed}")

if failed:
    print("ML ENVIRONMENT CHECK FAILED")
    sys.exit(1)

print("ML ENVIRONMENT CHECK PASSED")
