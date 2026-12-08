from pathlib import Path
import numpy as np
from docx import Document

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# Table B from Onsorodi & Korhan (2020) S1 appendix
doc = Document(DATA_DIR / "pone.0226611.s001.docx")
table = doc.tables[2]
B = np.array([[float(c.text) for c in r.cells[1:]] for r in table.rows[1:]])

# Table B puts the first letter on the columns, so transpose to f[first, second]
f = B.T
np.savetxt(DATA_DIR / "f_matrix.csv", f, delimiter=",", fmt="%d")
print(f"Saved data/f_matrix.csv (total bigrams = {int(f.sum())})")
