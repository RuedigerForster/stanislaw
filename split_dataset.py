"""Split Grob mix sequences into train / val at the sequence level.

Writes:
  data/train_sequences.txt  — one sequence dir per line
  data/val_sequences.txt
"""

from pathlib import Path
import numpy as np

GROB_DIR = Path("data/grob_mix")
VAL_FRACTION = 0.20
SEED = 42

sequences = sorted(
    p for p in GROB_DIR.glob("*/*") if p.is_dir()
)

rng = np.random.default_rng(SEED)
idx = rng.permutation(len(sequences))
n_val = max(1, round(len(sequences) * VAL_FRACTION))

val_idx   = set(idx[:n_val].tolist())
train_seq = [sequences[i] for i in range(len(sequences)) if i not in val_idx]
val_seq   = [sequences[i] for i in val_idx]

Path("data/train_sequences.txt").write_text(
    "\n".join(str(p) for p in sorted(train_seq)) + "\n"
)
Path("data/val_sequences.txt").write_text(
    "\n".join(str(p) for p in sorted(val_seq)) + "\n"
)

print(f"Total sequences : {len(sequences)}")
print(f"Train           : {len(train_seq)}")
print(f"Val             : {len(val_seq)}")
print("Written: data/train_sequences.txt, data/val_sequences.txt")
