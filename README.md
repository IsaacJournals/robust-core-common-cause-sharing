# Stable cost sharing when common-cause failure rates are uncertain: a robust core for cooperative performance sharing with preventive maintenance

Code and result files for the paper by Gowri Senthil (SIMATS, Chennai; ORCID 0009-0001-8392-3251).

Python code and result files for the paper of the same title: robust (worst-case) cost game under a beta-factor common-cause ambiguity set, preventive-maintenance stage, 1,002-instance test bed, 1,500-instance sweep and the IEEE RTS-96 area 1 case study with a 20-setting stress test.

## Requirements

Python 3.10 or later with the packages in `requirements.txt` (`pip install -r requirements.txt`). Linear programmes are solved with HiGHS through SciPy.

## Reproduce the results

Run from the `src` folder; each script writes to `results/`. Seeds are fixed inside the scripts.

```bash
cd src
python3 p33_testbed.py ../results
python3 p33_rts.py ../results
python3 p33_figures.py ../results
python3 p33_tables.py ../results
```

## Files

- `src/p33_model.py`: scenario costs, dual allocation, exact beta-factor state probabilities
- `src/games.py`: Shapley value, least core, maximum excess, Wilson intervals
- `src/p33_testbed.py`: 1,002-instance test bed and 1,500-instance maintenance-core sweep
- `src/p33_rts.py`: RTS-96 area 1 base case and stress test (Monte Carlo, common random numbers)
- `src/p33_figures.py`: figures from the result files
- `src/p33_tables.py`: LaTeX tables from the result files
- `results/`: every number, table and figure in the paper comes from the CSV and JSON files here

## Data

RTS-96 unit outage rates and ratings are from Grigg et al., The IEEE Reliability Test System-1996, IEEE Trans. Power Syst. 14(3), 1999, doi:10.1109/59.780914, and the 73-bus RTS case of the Power Grid Library (arXiv:1908.02788).

## Licence

MIT (see `LICENSE`).
