"""Fit the no-diffusion Table 3 control on the labelled training archive."""
import argparse
import hashlib
import random
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from agnn_direct import DirectFVSAGNN

# SHA256 over the sorted "filename sha256(LF-normalized bytes)" inventory.
ARCHIVE_SHA = "15aecbcfede774ee74ba9ebb2ac1e0aa0734384946aaea15adceb4f67dd20ea4"


def sha(b):
    return hashlib.sha256(b).hexdigest()



def read_examples(folder, target):
    files = sorted(folder.glob("*.graphml"))
    examples, keys = [], []
    for path in files:
        raw = path.read_bytes()
        graph = nx.convert_node_labels_to_integers(nx.parse_graphml(raw))
        if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError(f"Not a simple undirected training graph: {path.name}")
        n = len(graph)
        labels = [graph.nodes[i].get(target) for i in range(n)]
        if not 20 <= n <= 30 or not all(isinstance(v, (bool, int, float)) and v in (0, 1) for v in labels):
            raise ValueError(f"Unexpected size or non-binary FVS label in {path.name}")
        forest = graph.subgraph(i for i, v in enumerate(labels) if not v)
        if forest and not nx.is_forest(forest):
            raise ValueError(f"Invalid FVS in {path.name}")
        # Same two directed edge orientations and ordering as PyG from_networkx.
        edges = list(graph.to_directed().edges())
        ei = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
        examples.append(Data(edge_index=ei, y=torch.tensor(labels, dtype=torch.long), num_nodes=n))
        h = sha(raw.replace(b"\r\n", b"\n"))
        keys.append(path.name + " " + h)
    if len(files) != 2411 or sha("\n".join(keys).encode()) != ARCHIVE_SHA:
        raise ValueError("Training inventory differs from the author-approved archive")
    return examples


def validate_config(cfg):
    ds, enc, tr, op = cfg["dataset"], cfg["net"]["GNNEncoder_param"], cfg["train"], cfg["optimizer"]
    if not (ds["features"] == "None" and ds["targets"] == "2-core decycling" and ds["SL"]
            and ds["file_path"] == "dataset/train_dataset_new" and ds["graph_filter"] == "*"
            and enc["gconv"] == "AGNNConv" and (enc["n_layers"], enc["hidden_dim"]) == (12, 64)
            and enc["gconv_param"] == dict(aggregation="sum", gated=True, learn_norm=True,
                                            mode="direct", norm="layer", sparse=True, track_norm=False)
            and enc["learn_norm"] and tr["train_batch_size"] == 64 and tr["val_batch_size"] == 12
            and tr["train_epochs"] == 400 and tr["traindata_size"] == 0.95
            and op["optimizer_name"] == "Adam" and float(op["lr"]) == 1e-4
            and float(op["weight_decay"]) == 1e-5 and not op["scheduler_set"]):
        raise ValueError("Reference training configuration mismatch")



def train(args,out):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate_config(cfg)
    tr, op = cfg["train"], cfg["optimizer"]
    seed = 123
    examples = read_examples(args.data, cfg["dataset"]["targets"])
    itrain, ival = train_test_split(list(range(len(examples))),train_size=tr["traindata_size"],random_state=seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = DirectFVSAGNN(cfg["net"]["GNNEncoder_param"], profile="training")
    optimizer = torch.optim.Adam(model.parameters(), lr=float(op["lr"]), weight_decay=float(op["weight_decay"]))
    train_loader = DataLoader([examples[i] for i in itrain], batch_size=tr["train_batch_size"], shuffle=True)
    val_loader = DataLoader([examples[i] for i in ival], batch_size=tr["val_batch_size"], shuffle=False)

    epochs = args.epochs or tr["train_epochs"]
    for epoch in range(1, epochs+1):
        model.train()
        total, count = 0., 0
        for i, batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch.edge_index, batch.num_nodes)
            loss = F.cross_entropy(logits, batch.y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite train loss at {epoch}/{i+1}")
            loss.backward()
            if epoch == 1 and i == 0:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(torch.any(g != 0) for g in grads):
                    raise FloatingPointError("Invalid gradient on first formal batch")
            optimizer.step()
            total += loss.item()*batch.num_nodes
            count += batch.num_nodes
        model.eval()
        val_total, val_count = 0., 0
        with torch.inference_mode():
            for batch in val_loader:
                val_loss = F.cross_entropy(model(batch.edge_index, batch.num_nodes), batch.y, reduction="sum")
                if not torch.isfinite(val_loss):
                    raise FloatingPointError(f"Nonfinite validation loss at {epoch}")
                val_total += val_loss.item()
                val_count += batch.num_nodes
        print(epoch,total/count,val_total/val_count,flush=True)
    torch.save(dict(model='DirectFVSAGNN',epoch=epochs,state_dict=model.state_dict(),
               encoder=cfg['net']['GNNEncoder_param'],fit_profile='training',
               figure3_profile='figure3_inference'),out/'final.pt')


if __name__=='__main__':
    base = Path(__file__).resolve().parent
    sys.path.append(str(base.parent/'model_test'))
    from result_cache import ROOT, result_path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=base/'dataset/train_dataset_new')
    parser.add_argument('--config',type=Path,default=base.parent/'model_test/method/modelGym/trained_models/DiffGDM/DiffGDM.yaml')
    parser.add_argument('--out',type=result_path,default=ROOT/'training/AGNN')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--epochs',type=int)
    args = parser.parse_args()
    if args.epochs is not None and args.epochs<1:
        parser.error('Epochs must be positive')
    args.out.mkdir(parents=True,exist_ok=False)
    train(args,args.out)
