# HGNN-guided simulated annealing for CVRP

This repository studies candidate screening for the capacitated vehicle routing problem (CVRP). A hybrid graph and hypergraph neural network predicts route costs. At each search step the learned solver ranks candidate solutions, evaluates the retained candidates exactly and applies simulated annealing. Two baselines evaluate the entire candidate set or screen candidates at random.

## Quick check

Run from the repository root in a fresh environment. The local check used Python 3.13.5, NumPy 2.1.3 and PyTorch 2.13.0+cu130. Choose a PyTorch build compatible with your hardware.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

The check creates a temporary copy of the source, generates ten synthetic CVRP20 instances with a target of 20 routes each, trains for one epoch and reloads the checkpoint. All three solvers run four iterations on a separate instance. Each best solution must pass the feasibility check. Expect the last line to read "Smoke test passed". These small runs cannot establish relative solver performance.

## Synthetic experiments

Run these commands in order. Generated data, checkpoints and result tables go into data_all/, models_all/ and results_all/. Repeat runs may overwrite outputs. Only load checkpoints and pickle files you trust.

```bash
python src_all/route_dataset.py
python src_all/train_hgnn.py
python src_all/evaluate_hgnn.py
python src_all/ranking_evaluate.py
python src_all/sa.py
python src_all/random_topk_sa.py
python src_all/hgnn_sa.py
```

The full settings target 100 instances per size (20, 50 and 100 customers) and 300 route samples per instance. The split is by instance. See config.py for generation and training defaults. The search scripts use the settings in sa.py, including 500 iterations and 100 candidates per iteration. The two screening methods default to K = 10. If you change the seed or dataset size, update the fixed test instance IDs in sa.py to match the split in dataset_loader.py.

## Ablations

Run after generating the datasets. The ablation search targets CVRP50.

```bash
python src_all/train_ablation.py
python src_all/train_feature_ablation.py
python src_all/ablation_sa.py
```

## Optional CVRPLIB benchmark

Supply the following instance files in data_all/cvrplib/ and train the synthetic models first. The instance files are excluded from this distribution.

- A-n32-k5.vrp, B-n50-k7.vrp, E-n76-k14.vrp
- P-n101-k4.vrp, F-n135-k7.vrp, M-n200-k17.vrp

```bash
python src_all/check.py
python src_all/run_cvrplib_benchmark.py
```

The benchmark writes cvrplib_benchmark_raw.csv and cvrplib_benchmark_summary.csv in results_all/.

## Figures

Install the additional plotting dependencies and generate the relevant CSV tables first. The figure scripts save PNG and PDF files to figure_outputs/.

```bash
python -m pip install -r requirements-figures.txt
python figures/prediction.py
python figures/ranking.py
python figures/optimization.py
python figures/ablation.py
```

Prediction and ranking use the evaluation tables. Optimization needs all three search results. The ablation figure also needs results_all/ablation/optimization/. The four plotting scripts were checked against existing local experiment tables. Full training, ablations and the benchmark were not rerun for this release.
