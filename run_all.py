"""Run every Task 16 notebook top-to-bottom (in order) and finish with the scorecard.
Usage:  python run_all.py   (packages in requirements.txt; ~1.5 h on 2 CPU cores — the Fashion-MNIST trainings dominate).
Data files go in data/ (Fashion MNIST *.gz idx files + housing.csv)."""
import glob, subprocess, sys, shutil, pathlib, nbformat
here = pathlib.Path(__file__).resolve().parent
shutil.rmtree(here / "scores", ignore_errors=True)
nbs = sorted(glob.glob(str(here / "0*.ipynb"))) + [str(here / "Task16_Scorecard.ipynb")]
for nb in nbs:
    print("running", pathlib.Path(nb).name, flush=True)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=7200", nb], check=True, cwd=here)
    n = nbformat.read(nb, 4)
    for c in n.cells:
        if c.cell_type == "code": c.outputs = [o for o in c.get("outputs", []) if not (o.output_type == "stream" and o.name == "stderr")]
    nbformat.write(n, nb)
subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "--no-input", str(here / "Task16_Scorecard.ipynb")], check=True, cwd=here)
print("done -> open Task16_Scorecard.html")
