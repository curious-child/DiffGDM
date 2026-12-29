"""Per-method saved results. Reads never start a solver or change an archive."""
import argparse
import copy
import hashlib
import json
import math
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

MODEL = Path(__file__).resolve().parent
RESULTS = (MODEL.parent / "experiment_results").resolve()


def result_path(value):
    path = Path(value).resolve()
    if not path.is_relative_to(RESULTS):
        raise argparse.ArgumentTypeError(f"Use a path under {RESULTS}")
    return path


ROOT = result_path(os.environ.get("DIFFGDM_RESULTS", RESULTS))
GUIDES = ("ACC", "Density", "GCC", "GE", "LCC", "NC")
GUIDE_DIR = "method/modelGym/Diffusion_model/robustness_metrics_models"


def category(dataset_type):
    return {"real_all": "real_world", "real": "real_world", "synth": "synthetic",
            "real_extra10": "real_world_extra10", "synth_size": "scalability", "synth_large": "synthetic"}[dataset_type]


def canonical(method):
    label = re.sub(r"_(?:decycle|direct)$", "", method) if method.startswith(("DiffGDM", "T2T")) else method
    if not re.fullmatch("[a-zA-Z0-9_-]+", label):
        raise ValueError("Unsafe method name: " + method)
    if label == "DiffGDM":
        return "DiffGDM_MVC"
    if label.startswith("DiffGDM_") and label[8:] not in (*GUIDES, "base", "MVC", "ens"):
        raise ValueError("Expected a public DiffGDM method: " + method)
    return label


def cache_path(dataset_type, method, seed, *, root=None):
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("Expected a nonnegative seed or None")
    name = "default.json" if seed is None else f"seed_{seed}.json"
    folder = (root or ROOT) / category(dataset_type)
    if dataset_type == "synth_large":
        folder /= "large"
    return folder / canonical(method) / name


def _location(dataset, method, seed, route, config, root):
    if route not in ("fvs", "direct", "decycle", "ranking"):
        raise ValueError("Unknown route: " + route)
    path = cache_path(dataset, method, seed, root=root)
    if route == "direct" and path.parent.name == "DiffGDM_base":
        raise ValueError("DiffGDM_base uses decycling only. Fig. S4 reads the original structural_guidance rankings.")
    if config.get("graph_property") is not None:
        if route != "ranking":
            raise ValueError("AUC is not a dismantling endpoint")
        path = root / "structural_guidance" / path.relative_to(root)
        route += ":" + config["graph_property"]
    return path, route


@lru_cache(maxsize=2)
def _load(path, identity):
    return json.loads(path.read_bytes())


def _document(path, method, seed):
    if not path.exists():
        return {"method": canonical(method), "seed": seed, "config": {"records": {}}, "results": {}}
    info = path.stat()
    data = _load(path, (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino))
    if data["method"] != canonical(method) or data["seed"] != seed:
        raise ValueError("Method or seed mismatch: " + str(path))
    return data


def _validate(record, route, config):
    n = record["node_count"]
    if type(n) is not int or n <= 0:
        raise ValueError("Invalid node count")
    if route == "direct" and record.get("stop_rule", "LCC<C").replace(" ", "") != "LCC<C":
        raise ValueError("Direct removal must stop below C before reinsertion")
    field = "remove_nodes"
    if route == "fvs":
        field = "raw_fvs_nodes"
    elif route == "ranking" or (route.startswith("ranking:") and "ranking" in record):
        field = "ranking"
    nodes = record[field]
    if (len(set(nodes)) != len(nodes) or any(type(i) is not int or not 0 <= i < n for i in nodes)
            or (field == "ranking" and len(nodes) != n)):
        raise ValueError("Invalid node list: " + field)
    if route in ("direct", "decycle"):
        fields = ("ranking",) if route=="direct" else ("raw_fvs_nodes","treebreak_nodes")
        for key in fields:
            ids = record[key]
            if len(set(ids))!=len(ids) or any(type(i)!=int or not 0<=i<n for i in ids):
                raise ValueError("Invalid node list: " + key)
        if route=="decycle":
            before = record["raw_fvs_nodes"]+record["treebreak_nodes"]
            if len(set(before))!=len(before) or not set(nodes)<=set(before):
                raise ValueError("Inconsistent FVS, cuts or final set")
        elif len(record["ranking"])!=n:
            raise ValueError("Incomplete direct ranking")
        if not 0 <= record["final_lcc"] <= n - len(nodes):
            raise ValueError("Invalid residual size")
        if not math.isclose(record["cfn"], len(nodes) / n, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Inconsistent CFN")
        threshold = math.ceil(n * config["target"] * .01)
        if record.get("method") == "Random-Decycle" and "lcc_threshold" in record:
            threshold = max(2, threshold)
        if record["threshold"] != threshold or record.get("final_lcc", 0) > threshold:
            raise ValueError("Inconsistent dismantling threshold")


def read_result(dataset_type, method, seed, graph, route, config, *, root=None):
    root = root or ROOT
    path, slot = _location(dataset_type, method, seed, route, config, root)
    data = _document(path, method, seed)
    row = data["results"].get(graph)
    if row is None or slot not in row:
        return None
    record = row[slot]
    if (row["graph_sha256"] != config["graph_sha256"] or
            record["graph_sha256"] != row["graph_sha256"] or
            data["config"]["records"][record["config_id"]] != config):
        raise ValueError(f"Incompatible result: {path} / {graph} / {slot}")
    _validate(record, slot, config)
    return copy.deepcopy(record)


def save_result(dataset_type, method, seed, graph, route, config, record, *, root=None):
    """Append a missing record under an exclusive lock. Never replace an existing observation."""
    path, slot = _location(dataset_type, method, seed, route, config, result_path(root or ROOT))
    _validate(record, slot, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    tmp = None
    lock.touch(exist_ok=False)
    try:
        data = _document(path, method, seed)
        row = data["results"].get(graph, {})
        identity = dict(node_count=record["node_count"], graph_sha256=config["graph_sha256"])
        if row and any(row.get(k) != v for k, v in identity.items()):
            raise ValueError("Conflicting graph identity: " + graph)
        if slot in row:
            raise FileExistsError(f"Refusing to overwrite {path} / {graph} / {slot}")
        cid = "local_" + hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        row = {**row, **identity, slot: dict(record, config_id=cid, graph_sha256=config["graph_sha256"])}
        records = {**data["config"]["records"], cid: config}
        payload = dict(data, config=dict(data["config"], records=records), results={**data["results"], graph: row})
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        os.replace(tmp, path)
        _load.cache_clear()
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        lock.unlink()
