
"""
PDE4446 PROJECT HEALTH CHECK
----------------------------
Checks:
1. Project root and folder structure
2. Virtual environments
3. Active Python interpreter
4. Installed Python dependencies
5. Important library imports
6. Git repository and remote
7. .gitignore
8. Required project files

Run from any working directory:
    python tools/project_check.py
"""

from pathlib import Path
import sys
import subprocess
import importlib.util
import importlib.metadata
import platform


# --------------------------------------------------
# PROJECT ROOT
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

print("\n" + "=" * 65)
print(" PDE4446 - PROJECT HEALTH CHECK")
print("=" * 65)

print(f"\nProject root:\n{PROJECT_ROOT}")
print(f"\nOperating system: {platform.platform()}")
print(f"Python version: {platform.python_version()}")
print(f"Python executable:\n{sys.executable}")

# --------------------------------------------------
# 1. PROJECT STRUCTURE
# --------------------------------------------------

print("\n" + "=" * 65)
print("1. PROJECT STRUCTURE")
print("=" * 65)

required_directories = [
    "config",
    "src",
    "src/vision",
    "src/tracking",
    "src/hardware",
    "src/interface",
    "src/evaluation",
    "tools",
    "tests",
    "models",
    "recordings",
    "logs",
    "results",
    "docs",
    "docs/images",
]

required_files = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "tools/project_check.py",
]

for folder in required_directories:
    path = PROJECT_ROOT / folder
    status = "OK" if path.is_dir() else "MISSING"
    print(f"[{status:7}] {folder}/")

for filename in required_files:
    path = PROJECT_ROOT / filename
    status = "OK" if path.is_file() else "MISSING"
    print(f"[{status:7}] {filename}")

# --------------------------------------------------
# 2. VIRTUAL ENVIRONMENTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("2. VIRTUAL ENVIRONMENTS")
print("=" * 65)

venv_names = [".venv", "venv", "env"]

found_venvs = []

for name in venv_names:
    path = PROJECT_ROOT / name

    if path.is_dir():
        found_venvs.append(path)

        python_exe = (
            path / "Scripts" / "python.exe"
        )

        if python_exe.exists():
            print(f"[FOUND] {name}")
            print(f"        Python: {python_exe}")
        else:
            print(f"[WARNING] {name} exists but Python was not found.")

if not found_venvs:
    print("[WARNING] No project virtual environment found.")

if len(found_venvs) > 1:
    print("\n[WARNING] MULTIPLE VIRTUAL ENVIRONMENTS FOUND!")
    print("Recommended environment: .venv")
else:
    print("\nVirtual environment count:", len(found_venvs))

active_venv = sys.prefix != sys.base_prefix

print("\nActive virtual environment:", active_venv)

if active_venv:
    print("Active environment path:", sys.prefix)
else:
    print("[WARNING] Python is not running inside a virtual environment.")

# --------------------------------------------------
# 3. PYTHON LIBRARIES
# --------------------------------------------------

print("\n" + "=" * 65)
print("3. INSTALLED PYTHON LIBRARIES")
print("=" * 65)

required_packages = {
    "opencv-python": "cv2",
    "numpy": "numpy",
    "pyserial": "serial",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "pytest": "pytest",
}

missing_packages = []

for package, module in required_packages.items():

    try:
        version = importlib.metadata.version(package)
        spec = importlib.util.find_spec(module)

        if spec is not None:
            print(f"[OK] {package}: {version}")
        else:
            print(f"[ERROR] {package}: installed but import unavailable")
            missing_packages.append(package)

    except importlib.metadata.PackageNotFoundError:
        print(f"[MISSING] {package}")
        missing_packages.append(package)

# --------------------------------------------------
# 4. IMPORT TESTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("4. LIBRARY IMPORT TESTS")
print("=" * 65)

modules = [
    "cv2",
    "numpy",
    "serial",
    "scipy",
    "matplotlib",
    "pytest",
]

for module in modules:

    try:
        imported = __import__(module)
        version = getattr(imported, "__version__", "Available")
        print(f"[PASS] {module}: {version}")

    except Exception as error:
        print(f"[FAIL] {module}: {error}")

# --------------------------------------------------
# 5. REQUIREMENTS FILE
# --------------------------------------------------

print("\n" + "=" * 65)
print("5. REQUIREMENTS FILE")
print("=" * 65)

requirements_file = PROJECT_ROOT / "requirements.txt"

if requirements_file.exists():

    print("requirements.txt found.")

    for line in requirements_file.read_text().splitlines():
        line = line.strip()

        if line and not line.startswith("#"):
            print("  -", line)

else:
    print("[MISSING] requirements.txt")

# --------------------------------------------------
# 6. GIT INFORMATION
# --------------------------------------------------

print("\n" + "=" * 65)
print("6. GIT INFORMATION")
print("=" * 65)


def git_command(arguments):

    try:
        result = subprocess.run(
            ["git"] + arguments,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True
        )

        return result.stdout.strip()

    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


git_root = git_command(["rev-parse", "--show-toplevel"])

if git_root:

    print("[OK] Git repository detected")
    print("Git root:", git_root)

    branch = git_command(["branch", "--show-current"])
    print("Current branch:", branch)

    remote = git_command(["remote", "-v"])
    print("\nGit remotes:")
    print(remote if remote else "No remote configured.")

    status = git_command(["status", "--short"])
    print("\nGit status:")
    print(status if status else "Working tree clean.")

    commits = git_command(["rev-list", "--count", "HEAD"])
    print("\nTotal commits:", commits)

else:
    print("[ERROR] Git repository not detected.")

# --------------------------------------------------
# 7. GITIGNORE
# --------------------------------------------------

print("\n" + "=" * 65)
print("7. GITIGNORE")
print("=" * 65)

gitignore = PROJECT_ROOT / ".gitignore"

if gitignore.exists():

    print("[OK] .gitignore exists")

    contents = gitignore.read_text()

    expected_entries = [
        "__pycache__/",
        "*.py[cod]",
        ".venv/",
        "venv/",
        ".vscode/",
        ".idea/",
        ".env",
        "recordings/*",
        "logs/*",
        "results/*",
    ]

    for entry in expected_entries:

        if entry in contents:
            print(f"[OK] {entry}")
        else:
            print(f"[MISSING] {entry}")

else:
    print("[ERROR] .gitignore does not exist.")

# --------------------------------------------------
# 8. PROJECT FILE TREE
# --------------------------------------------------

print("\n" + "=" * 65)
print("8. PROJECT FILE TREE")
print("=" * 65)


def print_tree(directory, prefix=""):

    ignored = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".idea",
        ".vscode",
    }

    items = sorted(
        item for item in directory.iterdir()
        if item.name not in ignored
    )

    for index, item in enumerate(items):

        last = index == len(items) - 1
        connector = "└── " if last else "├── "

        print(prefix + connector + item.name)

        if item.is_dir():
            extension = "    " if last else "│   "
            print_tree(item, prefix + extension)


print(PROJECT_ROOT.name)
print_tree(PROJECT_ROOT)

# --------------------------------------------------
# 9. SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("9. SUMMARY")
print("=" * 65)

print("Python:", platform.python_version())
print("Active virtual environment:", active_venv)
print("Virtual environments found:", len(found_venvs))
print("Missing packages:", missing_packages)

if missing_packages:
    print("\nACTION REQUIRED: Install missing packages.")
    print("Run: python -m pip install -r requirements.txt")
else:
    print("\nAll required packages are available.")

print("\nHealth check completed.")
print("=" * 65)
