# Scripts

Helper scripts used to turn the notebook outputs into the manuscript tables and figures.

| Script | Purpose |
|---|---|
| `extract.py`, `extract2.py` | read the CSV tables and notebook outputs |
| `tables.py`, `tables2.py`, `tables3.py` | build the LaTeX tables from `results/` |
| `figs.py`, `figs2.py`, `figs3.py` | result figures (curves, cross-dataset, ablation, cues, qualitative, 3D, training) |
| `figs_arch.py`, `figs_arch2.py`, `figs_arch3.py` | method figures (overview, framework, core operators) |
| `check_stimulus_approx.py` | numerical check of the first-order reading of the stimulus cue |

They were written for the authors' working layout; input and output paths at the top of each script may need to be changed.
