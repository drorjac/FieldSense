# data/ — local data, never committed

Everything in this folder except this file is git-ignored. It has two parts:

| folder | what | who writes it |
|---|---|---|
| `local/` | an input override: a file placed here, under the same relative path as in the shared store `~/data/cml/`, is read instead of the shared copy (e.g. `local/openmrg/cml/openmrg_cml_full.nc`) | you |
| `outputs/` | everything FieldSense produces: processed archives, caches, trained models, maps, run outputs | the code |

Inputs are looked up in `data/local/` first, then in `~/data/cml/` (set `CML_DATA_ROOT` to
move it). [`docs/data.md`](../docs/data.md) lists every input file and the code that reads it;
[`core/data_paths.py`](../core/data_paths.py) is the only place a path is written down.
