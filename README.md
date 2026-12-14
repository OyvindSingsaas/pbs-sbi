# Pair-basis summaries for neural simulation-based inference in point processes

Code for the paper *Pair-basis summaries for neural simulation-based inference in point
processes* (Singsaas, Eidsvik and Paige). It contains the point process representations, simulators,
and scripts for  producing figures and tables in the paper.

## The method in brief

Neural simulation-based inference (SBI) trains a conditional density estimator for
p(θ | X) on simulated pairs (θ, X). For a point pattern, such an 
estimator needs a fixed-length summary of a variable number of events. Pair-basis summaries
(`pbs`) build that summary from relations between pairs of events, in four steps:

1. **Pair relations and basis.** For each event i and each neighbor j, the time lag, the
   distance and the marks are expanded in fixed Gaussian basis functions. Centers are
   log-spaced for lags and distances, and a flat final channel keeps distant pairs counted.
2. **Neighborhood tables.** Summing the basis expansions over the neighbors of event i gives
   the table H_i, a local description of the pattern around that event. Pairs are found with
   a sorted or gridded pair search, so the cost is linear in the number of neighbor pairs
   inside the cutoff.
3. **Event map.** A nonlinear map ψ is applied to each table: frozen random Fourier features
   with several bandwidths, standardized and calibrated on a pilot sample from the prior.
4. **Pooling.** The summary is [log(1 + n), mean_i ψ(H_i)]. It conditions a neural posterior
   estimator (`sbi`, a neural spline flow on logit-scaled parameters).

Because ψ acts before pooling, the summary goes beyond second-order statistics 

## Layout

| Folder | Contents | Paper |
|---|---|---|
| `geyer/` | Strauss and Geyer saturation with n = 200: linear reconstruction of the sufficient statistic from three event maps | Sec. 4, Fig. `fig:geyer` |
| `baddeley_silverman/` | Baddeley–Silverman cell process against Poisson: PCA of four summaries, classifier accuracies | Sec. 4, Fig. `fig:bs` |
| `temporal/` | Temporal ETAS: simulator, exact likelihood, `sb39`, `pbs`, learned ψ and recurrent encoder, MCMC reference | Sec. 5.2 |
| `etasi/` | ETASI in the Southern California setting: simulator with detection, `cells` baseline, `pbs`, synthetic study, observed catalog, predictive checks | Sec. 5.3 |
| `strauss/` | Strauss process with known radius: sufficient statistics against the linear pbs construction | additional |
| `paper_skill_vs_theta.py` | Per-parameter skill against the true parameter value, from the fits of `temporal/` and `etasi/` | additional |

Each folder has a `run.sh` that runs the experiment end to end, a `src/` folder, and writes
its simulations and fits to `<folder>/results/`. Figures and tables go to `output/` (figures
in `output/pdf/`). Finished steps are skipped, so a run can be restarted after an interruption.

## Setup

```bash
conda env create -f environment.yml
conda activate pbs
```

The Strauss and Geyer simulations call `Rscript` with the R packages `spatstat.random` and
`spatstat.geom` (installed by the environment). Check the installation:

```bash
(cd temporal && python -m pytest -q tests)
(cd etasi && python -m pytest -q tests)
```

The run scripts use `python` on the path; set `PY=/path/to/python` to use another
interpreter. Thread counts are set at the top of each run script (`WORKERS`, `JOBS`,
`THREADS`, `CORES`).

## Data

The Southern California catalog (1981 to 31 August 2023) and the background-seismicity
coordinates come from the SBI-ETAS repository of Bountzis, Petrillo and Lippiello:

```bash
git clone https://github.com/PolyzoisB/SBI-ETAS etasi/external/sbi_etas
git -C etasi/external/sbi_etas checkout 37f65db3b14405a1c03a386291257cbc6616bb01
```

`etasi/src/california.py` reads `datasets/sc_1981_31_8_2023_all_conv.txt` and
`datasets/bg_coords.txt` from that folder.

## Reproducing the paper

Training sizes, seeds and settings are fixed in the scripts to the values used in the paper.

```bash
bash geyer/run.sh                 # about 15 minutes on 4 cores
bash baddeley_silverman/run.sh    # a few minutes
bash temporal/run.sh              # a day or more; see below
bash etasi/run.sh                 # about a day; see below
bash strauss/run.sh               # a few minutes
python paper_skill_vs_theta.py    # after temporal/ and etasi/
```

## Figures and tables

| Paper item | Run script | Output |
|---|---|---|
| Fig. `fig:bs` | `baddeley_silverman/run.sh` | `output/pdf/bs_compact`; accuracies in `baddeley_silverman/results/classifiers.json` |
| Fig. `fig:geyer` | `geyer/run.sh` | `output/pdf/geyer_readout` |
| Fig. temporal ETAS, training size (a) and d_h (b) | `temporal/run.sh` | `output/pdf/temporal_curve`, `output/pdf/temporal_dim` |
| Tab. `tab:sbetas` and the paired differences in the text | `temporal/run.sh` | `output/temporal_table.tex`; differences printed |
| Fig. ETASI training size | `etasi/run.sh` | `output/pdf/etasi_curve` |
| Tab. `tab:etasi` and the paired differences in the text | `etasi/run.sh` | `output/etasi_tables.tex` |
| Tab. `tab:california` | `etasi/run.sh` | `output/california_posterior_table.tex` |
| Fig. posterior predictive checks | `etasi/run.sh` | `output/pdf/california_ppc` |

Additional results not in the paper: MSE skill of the temporal posterior means
(`output/temporal_mse_table.tex`), exponential magnitude channels
(`output/pdf/temporal_curve_exp`) and the large-catalog analysis printed by
`temporal/src/paper_temporal.py`, the largest California events in posterior predictive
simulations (`output/pdf/california_outliers`), the Strauss process (`output/pdf/strauss_known_r_*`)
and skill against the true parameter value (`output/pdf/skill_vs_theta`).

## Citation

```bibtex
@article{singsaas_pbs,
  title  = {Pair-basis summaries for neural simulation-based inference in point processes},
  author = {Singsaas, {\O}yvind H. and Eidsvik, Jo and Paige, John},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT (see `LICENSE`). The declustering in `etasi/src/susclust.py` is a port of MIT-licensed
code by Polyzois Bountzis (SusClust); its license is reproduced at the top of that file.
