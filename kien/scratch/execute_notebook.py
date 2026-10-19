import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

kien_dir = Path(__file__).resolve().parent.parent
nb_path = kien_dir / "notebooks" / "02_canonical_anomaly_baselines_phase2.ipynb"

print(f"Reading notebook: {nb_path}")
nb = nbformat.read(nb_path, as_version=4)

client = NotebookClient(nb, timeout=60, kernel_name="python3", resources={"metadata": {"path": str(kien_dir)}})
print("Executing notebook cells...")
client.execute()

with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Notebook executed and saved successfully with outputs: {nb_path}")
