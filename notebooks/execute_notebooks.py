"""Execute every notebook in-place so GitHub displays saved outputs."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
if len(notebooks) != 10:
    raise RuntimeError(f"Expected 10 lab notebooks, found {len(notebooks)}")
for path in notebooks:
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook, timeout=600, kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    ).execute()
    nbformat.write(notebook, path)
    print(f"Executed and saved outputs: {path.name}")
