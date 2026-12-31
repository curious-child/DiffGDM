# DiffGDM

This repository provides the official implementation of **Structure-Guided Discrete Flow Matching for Network Dismantling**.

DiffGDM combines discrete flow matching with structural guidance to account for network connectivity during decycling. It supports different structural guidance functions and dismantling thresholds without retraining.

The datasets, pretrained models, and experimental results are included in this repository.

## Installation

Python 3.12, PyTorch 2.5.1, and CUDA 12.1.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
chmod +x model_test/method/noderein_linux/reverse-greedy
```

## Reproducing Results

To reproduce the figures and tables in the paper using the provided experimental results, run:

```bash
python experiments_figure/generate_figures.py --paper-all
python experiments_figure/paper_tables.py
```

## Training

To train DiffGDM using the provided training data, run:

```bash
python model_train/main_SSLtrain_diffusion.py --output experiment_results/rerun/training
```

## Evaluation

To evaluate DiffGDM using the pretrained models, run the following commands on Linux with one visible CUDA GPU.

```bash
out="$PWD/experiment_results/rerun"
cd model_test
```

**Real-world networks**

```bash
python ablation_real.py --output "$out"
python real05_post.py --root "$out"
python ablation_real.py --extra10 --output "$out"
```

**Synthetic networks and scalability**

```bash
python dismantle_main.py --methods DiffGDM --output "$out"
python dismantle_main.py --scale --methods DiffGDM DiffGDM_ens --output "$out"
```

**Hyperparameter sensitivity**

```bash
python rewrite_steps_er100.py --output "$out"
cd ..
```

## License

This project is released under the [MIT License](https://github.com/curious-child/DiffGDM/blob/main/LICENSE).
