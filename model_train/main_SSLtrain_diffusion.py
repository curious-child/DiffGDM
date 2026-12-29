"""Train with the original hold-out split and save a fresh checkpoint and loss series."""
import argparse
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split

from train.train_diffusion import run_training
from utils.utils import pre_DataSet

MODEL = Path(__file__).resolve().parent
sys.path.append(str(MODEL.parent / 'model_test'))
from result_cache import ROOT, RESULTS, result_path


def seed_torch(seed=123):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=RESULTS/'training/figure_s1_config.yaml')
    parser.add_argument('--output', type=result_path, default=ROOT/'training')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf8'))
    output = args.output.resolve()
    scores = output/'figure_s1_record_scores.json'
    if scores.exists() or (output/'trained_model').exists():
        parser.error('Select a fresh --output; the released run is read-only.')
    output.mkdir(parents=True, exist_ok=True)
    train = config['train']
    train['device'] = args.device
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error('Epochs must be positive.')
        train['train_epochs'] = args.epochs
    if 'S3_architecture_grid_search' in args.config.parts:
        config['net']['GNNEncoder_param']['norm_groups'] = 16
    dataset = config['dataset']
    dataset['file_path'] = str(MODEL/'dataset/train_dataset_new')
    data = pre_DataSet(**dataset)
    if not data:
        raise ValueError('Missing labelled training data')
    # The loss trace is from config_1; grid_search used the configuration index.
    seed_torch(args.seed)
    trainset, valset = train_test_split(data, train_size=train['traindata_size'])
    trace = run_training(trainset, valset, train, config['net'], config['loss'], config['optimizer'], str(output))
    if not np.isfinite([trace['train_scores'], trace['val_scores']]).all():
        raise ValueError('Nonfinite training loss')
    (output/'train_trace/record_scores.json').replace(scores)
    (output/'train_trace').rmdir()
    print(len(trainset), len(valset), len(trace['epoch']), trace['train_scores'][-1], trace['val_scores'][-1])


if __name__ == '__main__':
    main()
