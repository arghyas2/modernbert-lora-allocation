"""Re-execute the submission notebook using the current Python environment."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
os.chdir(root)
path = root / 'notebooks/reproduce_results.ipynb'
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=600, kernel_name='python3').execute()
nbformat.write(notebook, path)
print(f'Executed notebook saved: {path}')
