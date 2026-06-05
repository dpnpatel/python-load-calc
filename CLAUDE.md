# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Install dependencies (no package config exists; install manually):
```bash
pip install numpy pandas matplotlib openpyxl
```

Run the main analysis (reads `beam_loads.xlsx`, prints results, opens plots interactively):
```bash
python loadcalc.py
```

List all configured point loads and their sign conventions:
```bash
python list_forces.py
```

There are no tests, linter configs, or CI/CD pipelines in this project.

## Architecture

This is a two-script engineering analysis tool for a belt-driven fan shaft system. Both scripts read `beam_loads.xlsx` from the current working directory — the file must be present at runtime.

**`loadcalc.py`** is the main script. It is not a module; top-level code runs on import. The execution flow is:
1. Read `beam_loads.xlsx` (`loads` sheet + `params` sheet) — fails hard if missing
2. Optionally append shaft weight as a downward load at `L/2`
3. Call `optimize_bearing_positions()` — brute-force grid search (O(n²) over `n_search` points, default 100) to find the two bearing positions on the right half of the shaft that minimize peak bending moment
4. Recompute final reactions `RA`/`RB` using the optimized positions
5. Print results and call `plot_fbd()` to open an interactive matplotlib window

**`list_forces.py`** is a standalone diagnostic utility; it only reads the Excel file and prints a table of loads with estimated end-support reactions. It does not call any functions from `loadcalc.py`.

## Key Conventions

**Units:** All values are USCS throughout — inches, lbf, lbf·in, psi. No SI conversions except a cosmetic display in `list_forces.py`.

**Sign convention:** Positive = upward force, negative = downward force. Applied consistently across both scripts and the Excel input.

**Bearing placement constraint:** Both bearings are constrained to the right half of the shaft (`x ≥ L/2`). This is a hard project requirement, not a configurable option.

**Bearing position parameters:** `min_RA_in` sets an absolute minimum x-position for Bearing A; `min_RA_from_center_in` sets a minimum offset from center (these are mutually exclusive in the params sheet — use one or the other). `min_sep_in` sets minimum spacing between the two bearings; defaults to 5% of shaft length if omitted.

**`loadcalc.py` top-level code:** The file executes analysis at import time. Variables like `M`, `x`, `RA`, `RB`, `bearing_A_pos`, `bearing_B_pos`, and `load_positions`/`load_values` are module-level globals used by `plot_fbd()`, which is defined after the code that sets them.

**Beam section database:** `beam_selection()` uses a four-row hardcoded mock table (W4x13–W10x22). It is noted in the README as replaceable with a CSV or real data source.

**Deflection calculation:** The deflection in `beam_analysis()` uses a double cumulative sum approximation — it is a simplified numeric integration, not an exact analytical solution. `beam_analysis()` is a helper function and is not called in the main execution flow; `optimize_bearing_positions()` performs its own moment calculation inline.
