# DiffGDM

Structure-Guided Discrete Flow Matching for Network Dismantling

## Reproduce figures and tables (CPU)

Run from the repository root with Python 3.12:

```bash
python -m pip install numpy==2.1.2 scipy==1.15.3 networkx==3.5 igraph==0.11.9 matplotlib==3.10.3
python experiments_figure/generate_figures.py --paper-all
python experiments_figure/paper_tables.py
```

PDFs go to `experiment_results/figures/`. Tables print to the terminal. For selected results, use `--paper-figures 4 7 S4` instead of `--paper-all`, or pass table IDs such as `2 3 S5`. Use `--overwrite` to replace generated figures.

## Rerun experiments

Linux x86-64, one visible CUDA GPU, C++14 for GND. Data and weights are included. For a quick trial, run only `ablation_real.py` and `real05_post.py` with `--graphs arenas-meta --seeds 123`.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
chmod +x model_test/method/noderein_linux/reverse-greedy
out="$PWD/experiment_results/rerun"
cd model_test
python ablation_real.py --output "$out"
python real05_post.py --root "$out"
python ablation_real.py --extra10 --output "$out"
python ablation_real.py --mvc-05 --output "$out"
python agnn_ablation.py --output "$out"
python extra10_baselines.py --original --output "$out"
python extra10_baselines.py --thresholds --output "$out"
python extra10_baselines.py --output "$out"
python dismantle_main.py --methods DiffGDM CoreHD Random-Decycle --output "$out"
python dismantle_main.py --scale --methods DiffGDM DiffGDM_ens CoreHD Random-Decycle --output "$out"
python rewrite_steps_er100.py --output "$out"
python structural_auc.py --output "$out"
cd ..
```

Set `DIFFGDM_RESULTS` only to read a complete alternative result tree under `experiment_results/`.

For new MinSum/BPD inputs, run `python model_test/extra10_fvs.py --dataset synth` on Windows (also `synth_size`, `real_all`, `real_extra10`). Pass the resulting `experiment_results/native/<dataset>.json` via `--native-input`; for synthetic or scale runs include `MinSum BPD` in `--methods`. FINDER, CoreGQN, SPR, DCRS and Fig. S4 start from supplied outputs.

## Training (optional)

```bash
python dataset_generate_platform/dataset_generator.py --output experiment_results/rerun/labels
python model_train/main_SSLtrain_diffusion.py --output experiment_results/rerun/training
python model_train/train_direct_agnn.py --out experiment_results/rerun/agnn
```

## Reproduction notes

- Fig. 3 reproduces the archived MinSum mean, including four invalid ER runs (three empty deletion sets and one above threshold). Fig. 4 counts repeated DomiRank entries on `wikipedia_link_kn`. Some GFD, CoreHD and NIRM results are counts only.
- Table 3 uses the original diffusion times in `experiment_results/ablation/mvc_05/task_seconds.csv`; DFM+AGNN has four timings for `arenas-meta` and five performance results. Table S1 reports database sizes for `linux`; the script prints file and processed sizes. Table S3 rounds the largest MinSum mean to 2930.59 s (manuscript: 2930.60 s).

[MIT](LICENSE). GND retains its [GPL-2.0 license](model_test/method/GND/COPYING).
