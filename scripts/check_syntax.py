from pathlib import Path
import py_compile


ROOT = Path(__file__).resolve().parents[1]
PYTHON_FILES = [ROOT / "app.py", *sorted((ROOT / "src").glob("*.py"))]


def main() -> None:
    for file_path in PYTHON_FILES:
        py_compile.compile(str(file_path), doraise=True)
        print(f"ok: {file_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
