from pathlib import Path
from tempfile import NamedTemporaryFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]

WORKSPACE = PROJECT_ROOT / "airflow_workspace"

for directory in ["models", "mlruns", "reports"]:

    path = WORKSPACE / directory

    with NamedTemporaryFile(
        mode="w+",
        dir=path,
        prefix=".write_test_",
        encoding="utf-8",
    ) as test_file:

        test_file.write("OK")
        test_file.flush()
        test_file.seek(0)

        if test_file.read() != "OK":
            raise RuntimeError(f"Write test failed: {directory}")

    print(f"WRITE TEST PASSED: {directory}")

print("\nALL WORKSPACE TESTS PASSED")
