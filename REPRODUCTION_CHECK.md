# Reproduction checks

The supplied materials were checked using Python 3.13.5 and the package versions in `requirements-tested.txt`.

- `python reproduce.py` completed using the archived records. The grid checks validated 144,000 main PLM records, 72,000 linear comparison records and 360 timing records, together with the supplementary location, error and dependence grids.
- All nine CSV summaries in `reported_results/` agree with the regenerated summaries (relative tolerance 1e-9 and absolute tolerance 1e-12). The Beijing summary JSON agrees exactly.
- All eight regenerated PDF figures have identical page renderings to the supplied reference PDFs at 72 dpi in the checked environment. PNG outputs are generated at 600 dpi. Embedded OpenType fonts may produce a font-subsetting warning; the figures rendered successfully.
- Preparing the original UCI archive reproduces the 1,104 daily records in `application_beijing/data/model_data.csv` to numerical tolerance after aligning columns by name. The analysis selects the response and covariates by name.
- The Horváth comparison setup check and all 12 tests passed. The simulation command dry run listed 52 commands. A small fresh PLM simulation and a one-replication Liu comparison with a coarse scan completed successfully.

The full Monte Carlo studies and the Beijing parameter estimation were not rerun. The supplied replication-level CSV records, prepared data and reference PDFs are retained from the recorded experiments. The archived configuration files retain their original source hashes as provenance, with administrative labels removed. `SHA256SUMS` identifies the files supplied in this repository.
