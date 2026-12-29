import copy
import json
import os
import random
from collections import deque
from operator import itemgetter
import numpy as np
import torch
import yaml
import itertools as it
from utils.utils import seed_torch

import time
import networkx as nx
import math
from .model_utils.utils import load_model, to_gnngraph, extract_list_del
if os.name == "nt":
    from ..NodeRein.noderein import NodeRein
else:
    from ..noderein_linux.noderein_linux import NodeRein_linux as NodeRein
from ..NodeRein.TreeBreak import TreeBreak
from typing import Callable, List, Dict, Tuple
import warnings

TRAINED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_models")


def graph_models(gnn_name,net_param):
    if gnn_name=="ND_GNN_vanilla":
        from .GNN_ND.vanilla_models import ND_GNN_vanilla
        return ND_GNN_vanilla(net_param=net_param)
    elif gnn_name=="robustenss_metircs_model":
        from .metrics_model.vanilla_models import robustenss_metircs_model
        return robustenss_metircs_model(net_param=net_param)
    elif gnn_name=="diffusion_CEP_model":
        from .metrics_model.vanilla_models import diffusion_CEP_model
        return diffusion_CEP_model(net_param=net_param)
    else:
        raise ValueError("the definition  don't exit\n"
                         "\tyou can define it before using it")

def diffusion_models(task_model,net_param):
    from .Diffusion_model.diffusion_gnn_encoder import T2TGNNEncoder, NDGNNEncoder
    from .Diffusion_model.diffusion_model import FVSModel
    if net_param["GNNEncoder_set"] == "T2TGNNEncoder":
        GNNEnconder = T2TGNNEncoder
    elif net_param["GNNEncoder_set"] == "NDGNNEncoder":
        GNNEnconder = NDGNNEncoder
    else:
        raise ValueError("the definition  don't exit\n"
                         "\tyou can define it before using it")

    if task_model=="FVSModel":
        return FVSModel(net_param=net_param,GNNEncoder=GNNEnconder)
    else:
        raise ValueError("the definition  don't exit\n"
                         "\tyou can define it before using it")

def load_diffusion_model(path: str,device,infer_para=None) :
    """
    Loads a model checkpoint.

    :param path: Path where checkpoint is saved.
    :return: The loaded model,loaded network parameters.
    """

    # Load model and args
    state = torch.load(path, map_location="cpu", weights_only=True)

    loaded_net_param = state["net_param"]
    loaded_state_dict = state['state_dict']

    if infer_para is not None:
        loaded_net_param.update(infer_para)

    loaded_net_param["device"] = device
   # loaded_net_param["parallel_sampling"]=4
    model = diffusion_models(task_model=loaded_net_param["task_model"], net_param=loaded_net_param).to(
        device)
    model.load_state_dict(loaded_state_dict,strict=False)
    model = model.to(device)

    return model,loaded_net_param
def modelGym_evaluation(G,target,method_name,models_REIN,graph_name=None,infer_param=None,iszero=False,seed=123,**kwargs):
    method_path=os.path.join(TRAINED,method_name)

    method_config_path=method_path+"/{}.yaml".format(method_name)
    with open(method_config_path,'r') as f:
        method_config_param=yaml.safe_load(f)

    method_model_path = method_path + "/{}".format(method_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   # device="cpu"





    g = copy.deepcopy(G)
    num_nodes = nx.number_of_nodes(g)
    features=method_config_param["dataset"]["features"]
    input_g = copy.deepcopy(g)
    if infer_param is not None:
        if infer_param.get("Missing_link"):
            input_g, _ = inject_deletion_noise(input_g,
                                               deletion_rate=infer_param["Missing_link"],
                                               )
        elif infer_param.get("Spurious_link"):
            input_g, _ = inject_addition_noise(input_g,
                                               addition_rate=infer_param["Spurious_link"],
                                               )
    tg_g=to_gnngraph(input_g,graph_name,features).to(device)
    print("modelGym_evaluation")
    #tg_g = to_gnngraph(g, features)

    seed_torch(seed)
    if method_name == "DiffGDM" or method_name == "T2T":



        model, _ = load_diffusion_model(path=method_model_path, device=device, infer_para=infer_param)
        model.eval()
        time_start = time.time()

        keynodes_probs_list, _ = model.heatmap_pred_step(batch=tg_g, device=device)
        # Each entry may contain concatenated parallel samples. Reshape all
        # samples back to [sample, node] before taking the ensemble mean.
        keynodes_predictions = np.concatenate(
            [np.asarray(probs).reshape(-1) for probs in keynodes_probs_list]
        ).reshape(-1, num_nodes)
        pred = keynodes_predictions.mean(axis=0)

    else:
        model, _ = load_model(path=method_model_path, model=graph_models, device=device)
        model.eval()
        time_start = time.time()

        pred = model(tg_g).squeeze().cpu().detach().numpy()
    time_int = time.time() - time_start
    torch.cuda.empty_cache()
    record = kwargs.get("result_record")
    if record is not None:
        record["seed_calls"] = [seed]
    return direct_from_scores(G, pred, target, models_REIN, record), time_int


def direct_from_scores(G, pred, target, models_REIN, record=None):
    """Use the original direct-removal rule for any fixed vector of scores."""
    g = G.copy()
    num_nodes = len(g)
    #下几行将预测值与网络节点序号做映射，因此无需考虑网络节点序号问题
    predictions = list(zip(list(g.nodes), pred))
    sorted_prediction = sorted(predictions, key=itemgetter(1), reverse=True)
    removal_order = list(map(itemgetter(0), sorted_prediction))
    removal_order=list(map(int, removal_order))
    if record is not None:
        record["ranking"] = removal_order.copy()

    num_nodes = nx.number_of_nodes(g)
    lcc_size = len(max(nx.connected_components(g), key=len))
    stop_condition=math.ceil(num_nodes * target * 0.01)
    remove_list = []

    if stop_condition!=0:

        while lcc_size >= stop_condition:
            remove_counts = math.ceil(lcc_size * 0.01)
           # remove_counts=1
            remove_nodes, removal_order = extract_list_del(removal_order, end=remove_counts)
            g.remove_nodes_from(remove_nodes)
            remove_list += remove_nodes
            if g.number_of_edges()==0:
                lcc_size=0
            else:
                lcc_size = len(max(nx.connected_components(g), key=len))
        if record is not None:
            record["before_reinsertion"] = remove_list.copy()
        if models_REIN:
            remove_list=NodeRein(G,remove_list,target=stop_condition)
    else:
        print("stop condition is equal to 0")
        print("record all nodes sequence")
        remove_list=removal_order


    return remove_list


def _DiffGDM_candidate_is_valid(G,remove_list,decode_target):
    remaining_graph = G.copy()
    remaining_graph.remove_nodes_from(remove_list)
    if decode_target == "decycle":
        return nx.is_forest(remaining_graph)
    if remaining_graph.number_of_nodes() == 0:
        lcc_size = 0
    else:
        lcc_size = len(max(nx.connected_components(remaining_graph), key=len))
    stop_condition = math.ceil(G.number_of_nodes() * decode_target * 0.01)
    return lcc_size <= stop_condition


def DiffGDM_ensemble_evaluation(G,decode_target,graph_name=None,models_REIN=True,
                                iszero=False,infer_param=None,
                                postprocess="decycle",seed=123,**kwargs):
    """Ensemble inference; opt in with ensemble_workers > 1.

    ensemble_directions selects a subset (comparison order stays canonical).
    Options may be supplied in infer_param or kwargs; kwargs take precedence.
    ensemble_worker_timeout optionally bounds each spawned wave in seconds.
    Resource estimates use a 1.5 safety factor and leave 20% free RAM/VRAM;
    these are best-effort protections, not an OOM-free capacity guarantee.
    The public second return value is still the SUM of inference times.
    Spawn callers must use a __main__ guard. Independent jobs must use separate
    working directories because NodeRein uses fixed filenames.

    ensemble_audit is an opt-in, empty parent-owned dictionary for decycle
    inference records. ensemble_fixed_waves requires the approved five-guide
    schedule on one visible GPU; insufficient resources stop instead of changing
    the schedule. Neither option changes legacy calls without these options.
    """
    import logging
    import numbers

    logger = logging.getLogger(__name__ + ".ensemble")
    worker = kwargs.get("_ensemble_worker")  # Private spawn entry; not a public option.
    audit = kwargs.get("ensemble_audit")
    if audit is not None and not kwargs.get("_ensemble_audit_active"):
        if not isinstance(audit, dict) or audit:
            raise ValueError("ensemble_audit must be a new empty dictionary.")
        audit.update(status="RUNNING", branches=[], waves=[], failures=[], winner=None,
                     inference_parallel_seconds=0.0, legacy_inference_sum_seconds=0.0,
                     wall_seconds=0.0)
        wall_started = time.monotonic()
        try:
            options = dict(kwargs, _ensemble_audit_active=True)
            result = DiffGDM_ensemble_evaluation(
                G, decode_target, graph_name=graph_name, models_REIN=models_REIN,
                iszero=iszero, infer_param=infer_param, postprocess=postprocess,
                seed=seed, **options)
            audit["status"] = "COMPLETE"
            return result
        except BaseException as exc:
            audit["status"] = "FAILED"
            audit["failures"].append({"type": type(exc).__name__, "error": str(exc),
                                      "directions": list(audit.get("current_wave", [])),
                                      "direction": audit.get("current_direction")})
            raise
        finally:
            audit["wall_seconds"] = time.monotonic() - wall_started
    audited = audit is not None or bool(worker and worker.get("audit"))
    if audited and postprocess != "decycle":
        raise ValueError("Audited ensemble inference currently requires postprocess='decycle'.")
    canonical = ["MVC", "LCC", "GCC", "ACC", "GE", "Density", "NC"]
    base_param = copy.deepcopy(infer_param) if infer_param is not None else {}
    workers = kwargs.get("ensemble_workers", base_param.get("ensemble_workers", 1))
    selected = kwargs.get("ensemble_directions", base_param.get("ensemble_directions", canonical))
    timeout = kwargs.get("ensemble_worker_timeout", base_param.get("ensemble_worker_timeout"))
    fixed_waves = kwargs.get("ensemble_fixed_waves", base_param.get("ensemble_fixed_waves"))
    if isinstance(workers, bool) or not isinstance(workers, numbers.Integral) or workers < 1:
        raise ValueError("ensemble_workers must be a positive integer.")
    if isinstance(selected, str) or not isinstance(selected, (list, tuple)) or not selected:
        raise ValueError("ensemble_directions must be a nonempty list/tuple of guidance names.")
    if any(direction not in canonical for direction in selected) or len(set(selected)) != len(selected):
        raise ValueError("ensemble_directions contains an unknown or duplicate guidance name.")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, numbers.Real)
                                or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("ensemble_worker_timeout must be a finite positive number or None.")
    if postprocess not in ["direct", "decycle"]:
        raise ValueError("DiffGDM postprocess must be 'direct' or 'decycle'.")
    directions = [direction for direction in canonical if direction in selected]
    if fixed_waves is not None:
        approved_waves = [["MVC"], ["LCC", "GCC"], ["ACC", "Density"]]
        if (fixed_waves != approved_waves or directions != ["MVC", "LCC", "GCC", "ACC", "Density"]
                or workers < 2 or audit is None):
            raise ValueError("Fixed waves require the five-guide schedule, at least two workers, and ensemble_audit.")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Fixed waves require exactly one visible CUDA device (logical 0).")
        audit["fixed_waves"] = copy.deepcopy(fixed_waves)
    for option in ("ensemble_workers", "ensemble_directions", "ensemble_worker_timeout",
                   "ensemble_fixed_waves", "ensemble_audit"):
        base_param.pop(option, None)
    g = G.copy()
    num_nodes = nx.number_of_nodes(g)
    timing = {}

    def retain_raw_report(report):
        if audit is None:
            return
        direction = report["direction"]
        if not report.get("ok"):
            audit["failures"].append({"direction": direction, "error": report.get("error"),
                                      "type": "WorkerError", "pid": report.get("pid"),
                                      "inference_started": report.get("inference_started"),
                                      "inference_finished": report.get("inference_finished"),
                                      "effective_config": report.get("effective_config")})
            return
        if any(item["direction"] == direction for item in audit["branches"]):
            raise RuntimeError("Duplicate audited branch: " + direction)
        nodes = list(report["candidate"])
        start, end, elapsed = (report["inference_started"], report["inference_finished"], report["elapsed"])
        if (not all(math.isfinite(value) for value in (start, end, elapsed)) or end < start
                or elapsed < 0 or not math.isclose(elapsed, end - start, rel_tol=1e-9, abs_tol=1e-9)):
            raise RuntimeError("Invalid audited inference interval: " + direction)
        audit["branches"].append({
            "direction": direction, "raw_fvs_nodes": nodes, "raw_fvs_count": len(nodes),
            "final_nodes": None, "final_count": None, "postprocess_seconds": None,
            "inference_started": report["inference_started"],
            "inference_finished": report["inference_finished"],
            "inference_seconds": report["elapsed"],
            "external_decode_seconds": report["external_decode_seconds"],
            "device": report["device"], "effective_config": report["effective_config"],
            "seed": seed, "pid": report.get("pid")})
        audit["legacy_inference_sum_seconds"] += report["elapsed"]

    def retain_wave(tasks, reports):
        if audit is None:
            return
        starts = [reports[direction]["inference_started"] for direction in tasks]
        finishes = [reports[direction]["inference_finished"] for direction in tasks]
        start, end = min(starts), max(finishes)
        if not all(math.isfinite(value) for value in starts + finishes) or end < start:
            raise RuntimeError("Invalid audited inference timestamps.")
        audit["waves"].append({"directions": list(tasks), "start": start, "end": end,
                               "seconds": end - start})
        audit["inference_parallel_seconds"] += end - start

    def raw_candidate(direction, rein=False):
        timing.clear()
        direction_param = copy.deepcopy(base_param)
        direction_param.update({"rewrite": True, "infer_direction": direction})
        if postprocess == "direct":
            if worker is not None:
                worker["barrier"].wait()
            return modelGym_evaluation(
                G, decode_target, method_name="DiffGDM", models_REIN=rein,
                graph_name=graph_name, infer_param=direction_param,
                iszero=iszero, seed=seed,
            )
        # The original decycle ensemble does NOT apply topology perturbations.
        direction_param.pop("Missing_link", None)
        direction_param.pop("Spurious_link", None)
        seed_torch(seed)
        method_path = os.path.join(TRAINED, "DiffGDM")
        with open(method_path + "/DiffGDM.yaml", 'r') as f:
            method_config_param = yaml.safe_load(f)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, effective_param = load_diffusion_model(path=method_path + "/DiffGDM", device=device,
                                                     infer_para=direction_param)
        if audited:
            timing["effective_config"] = json.loads(json.dumps(effective_param, default=str))
        model.eval()
        tg_g = to_gnngraph(g, graph_name, method_config_param["dataset"]["features"]).to(device)
        if audited and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        if worker is not None:
            # Align inference only after every worker has loaded its own model.
            worker["barrier"].wait()
        timing["inference_started"] = time.monotonic()
        time_start = timing["inference_started"] if audited else time.time()
        g_stacked_predict_labels = model.decode_step(batch=tg_g, device=device)
        if audited and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        if audited:
            timing["inference_finished"] = time.monotonic()
            time_all = timing["inference_finished"] - time_start
        else:
            time_all = time.time() - time_start
            timing["inference_finished"] = time.monotonic()
        decode_started = time.monotonic() if audited else None
        solved_solutions = [fvs_decode_np_fast(labels, tg_g) for labels in g_stacked_predict_labels]
        solved_solution = solved_solutions[np.argmin([solution.sum() for solution in solved_solutions])]
        if audited:
            timing["external_decode_seconds"] = time.monotonic() - decode_started
        torch.cuda.empty_cache()
        return [node for node, value in zip(list(g.nodes), solved_solution) if value == 1], time_all

    if worker is not None:
        # The top-level function is picklable by spawn; nested helpers never are
        # passed as process targets. Only plain candidates/reports cross the pipe.
        import traceback
        connection = worker["connection"]
        thread_limits = None
        try:
            torch.set_num_threads(1)
            if audited:
                from threadpoolctl import threadpool_limits
                thread_limits = threadpool_limits(limits=1)
                torch.set_num_interop_threads(1)
            device_id = worker["device"]
            if device_id is not None:
                torch.cuda.set_device(device_id)
                torch.cuda.reset_peak_memory_stats(device_id)
            started = time.monotonic()
            remove_list, elapsed = raw_candidate(worker["direction"])
            if device_id is not None:
                torch.cuda.synchronize(device_id)
            report = dict(ok=True, direction=worker["direction"], pid=os.getpid(),
                          device=device_id, started=started, finished=time.monotonic(),
                          candidate=remove_list, elapsed=elapsed, **timing)
            report["gpu_reserved_peak"] = (torch.cuda.max_memory_reserved(device_id)
                                            if device_id is not None else 0)
            report["gpu_allocated_peak"] = (torch.cuda.max_memory_allocated(device_id)
                                             if device_id is not None else 0)
            # POSIX high-water mark also covers imports before this function.
            report["os_rss_peak"] = 0
            if os.name == "posix":
                import resource
                import sys
                report["os_rss_peak"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                    1 if sys.platform == "darwin" else 1024)
            connection.send(report)
        except BaseException:
            connection.send(dict(ok=False, direction=worker["direction"],
                                 pid=os.getpid(), error=traceback.format_exc(), **timing))
        finally:
            if thread_limits is not None:
                thread_limits.restore_original_limits()
            connection.close()
        return None

    def postprocess_candidate(candidate, raw_direct=False):
        stop = math.ceil(num_nodes * decode_target * 0.01) if decode_target != "decycle" else None
        if postprocess == "decycle" and stop is not None:
            candidate, _ = break_rein(g, candidate, stop, models_REIN)
        elif postprocess == "direct" and raw_direct and models_REIN and stop != 0:
            candidate = NodeRein(G, candidate, target=stop)
        return candidate

    results = {}
    if workers > 1 and postprocess == "direct" and (
            base_param.get("Missing_link") or base_param.get("Spurious_link")):
        warnings.warn("Direct topology perturbations retain the original serial path.")
        workers = 1

    if workers > 1:
        import multiprocessing as mp
        from pathlib import Path
        try:
            import psutil
        except ImportError:
            if fixed_waves is not None:
                raise RuntimeError("Fixed waves require psutil resource checks; no serial fallback.")
            warnings.warn("psutil unavailable: resource-aware ensemble falls back to serial.")
            workers = 1

    if workers > 1:
        windows_gpu_probe = None

        def gpu_free_memory():
            nonlocal windows_gpu_probe
            if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
                return {}
            if os.name != "nt":
                return {index: int(torch.cuda.mem_get_info(index)[0])
                        for index in range(torch.cuda.device_count())}
            # WDDM cudaMemGetInfo can omit other processes. Query NVML device
            # memory instead, mapping ONLY PyTorch-selected contexts via UUIDs.
            # Use installed driver DLLs, with no extra Python dependency.
            if windows_gpu_probe is None:
                import ctypes
                import uuid

                class DeviceUUID(ctypes.Structure):
                    _fields_ = [("data", ctypes.c_ubyte * 16)]

                class DeviceMemory(ctypes.Structure):
                    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                                ("used", ctypes.c_ulonglong)]

                driver = ctypes.WinDLL("nvcuda.dll")
                nvml = ctypes.CDLL("nvml.dll")
                driver.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
                get_uuid = getattr(driver, "cuDeviceGetUuid_v2", driver.cuDeviceGetUuid)
                get_uuid.argtypes = [ctypes.POINTER(DeviceUUID), ctypes.c_int]
                nvml.nvmlDeviceGetHandleByUUID.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
                nvml.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(DeviceMemory)]

                def check_status(status):
                    if status != 0:
                        raise RuntimeError("CUDA/NVML memory probe failed with status {}".format(status))

                visible_uuids = {}
                for index in range(torch.cuda.device_count()):
                    # Native driver ordinals need not match CUDA_VISIBLE_DEVICES.
                    # Ask for the device of the context selected by PyTorch,
                    # never pass a logical index to cuDeviceGet.
                    with torch.cuda.device(index):
                        torch.cuda.synchronize(index)
                        device_id, device_uuid = ctypes.c_int(), DeviceUUID()
                        check_status(driver.cuCtxGetDevice(ctypes.byref(device_id)))
                        check_status(get_uuid(ctypes.byref(device_uuid), device_id))
                        visible_uuids[index] = ("GPU-" + str(uuid.UUID(bytes=bytes(device_uuid.data)))).encode("ascii")

                def probe():
                    check_status(nvml.nvmlInit_v2())
                    try:
                        free = {}
                        for index, device_uuid in visible_uuids.items():
                            handle, memory = ctypes.c_void_p(), DeviceMemory()
                            check_status(nvml.nvmlDeviceGetHandleByUUID(device_uuid, ctypes.byref(handle)))
                            check_status(nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)))
                            free[index] = int(memory.free)
                        return free
                    finally:
                        nvml.nvmlShutdown()

                windows_gpu_probe = probe
            return windows_gpu_probe()

        def snapshot():
            """Read this job's current resources, not a saved workstation profile."""
            state = {"cpu": None, "ram": None, "gpus": None, "errors": []}
            try:
                process = psutil.Process()
                state["cpu"] = len(process.cpu_affinity()) if hasattr(process, "cpu_affinity") else psutil.cpu_count()
                state["ram"] = psutil.virtual_memory().available
                for name in ("SLURM_CPUS_PER_TASK", "PBS_NP", "NSLOTS"):
                    value = os.environ.get(name, "")
                    if value.isdigit() and int(value) > 0:
                        state["cpu"] = min(state["cpu"], int(value))
                # Check readable v1/v2 cgroup quotas, including ancestors and
                # namespace roots. An absent file means no readable constraint.
                groups = [(Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup"))]
                cgroup_file = Path("/proc/self/cgroup")
                if os.name == "posix" and cgroup_file.exists():
                    for entry in cgroup_file.read_text().splitlines():
                        _, controllers, relative = entry.split(":", 2)
                        roots = [Path("/sys/fs/cgroup")] if not controllers else [
                            Path("/sys/fs/cgroup") / controller
                            for controller in (controllers, *controllers.split(","))]
                        for root in roots:
                            groups.append((root / relative.lstrip("/"), root))
                for path, root in groups:
                    for directory in (path, *path.parents):
                        if directory != root and root not in directory.parents:
                            break
                        cpu_max = directory / "cpu.max"
                        if cpu_max.is_file():
                            quota, period = cpu_max.read_text().split()[:2]
                            if quota != "max":
                                state["cpu"] = min(state["cpu"], max(1, int(quota) // int(period)))
                        quota_file, period_file = directory / "cpu.cfs_quota_us", directory / "cpu.cfs_period_us"
                        if quota_file.is_file() and period_file.is_file():
                            quota, period = int(quota_file.read_text()), int(period_file.read_text())
                            if quota > 0:
                                state["cpu"] = min(state["cpu"], max(1, quota // period))
                        for limit_name, used_name in (("memory.max", "memory.current"),
                                                      ("memory.limit_in_bytes", "memory.usage_in_bytes")):
                            limit_file, used_file = directory / limit_name, directory / used_name
                            if limit_file.is_file() and used_file.is_file():
                                limit = limit_file.read_text().strip()
                                if limit != "max":
                                    state["ram"] = min(state["ram"], max(0, int(limit) - int(used_file.read_text())))
            except (OSError, ValueError, TypeError, psutil.Error) as exc:
                state["errors"].append("CPU/RAM: " + str(exc))
            try:
                state["gpus"] = gpu_free_memory()
            except (RuntimeError, OSError, AttributeError, ValueError) as exc:
                state["errors"].append("CUDA: " + str(exc))
            return state

        initial = snapshot()
        try:
            startup_rss = psutil.Process().memory_info().rss
            if startup_rss <= 0:
                initial["errors"].append("Startup RSS is unavailable.")
        except (OSError, psutil.Error) as exc:
            initial["errors"].append("Startup RSS: " + str(exc))
        if initial["errors"] or initial["cpu"] is None or initial["ram"] is None or initial["gpus"] is None:
            if fixed_waves is not None:
                raise RuntimeError("Incomplete fixed-wave resource information; no fallback: " + str(initial))
            warnings.warn("Incomplete resource information; using serial ensemble: " + str(initial))
            workers = 1

    if workers > 1:
        context = mp.get_context("spawn")
        safety, usable = 1.5, 0.8
        # Startup estimates only; the real first task provides the profile.
        ram_peak = startup_rss
        gpu_peak = 256 * 1024 ** 2 if initial["gpus"] else 0
        gpu_context_allowance = 1024 ** 3
        reliable_profile = True

        def devices_for_wave(state, count):
            nonlocal reliable_profile
            if fixed_waves is not None:
                if (not reliable_profile or state["errors"] or
                        any(state[key] is None for key in ("cpu", "ram", "gpus"))):
                    raise RuntimeError("Incomplete fixed-wave resource information; no fallback.")
                if (count > 2 or count > workers or state["cpu"] < count or
                        usable * state["ram"] < count * safety * ram_peak):
                    raise RuntimeError("Insufficient CPU/RAM for the complete fixed wave; no fallback.")
                required_gpu = count * (1.2 * gpu_peak + gpu_context_allowance) + 2 * 1024 ** 3
                if audit is not None:
                    audit.setdefault("gpu_budget_checks", []).append(dict(
                        workers=count, process_reserved_peak=gpu_peak,
                        context_allowance_per_process=gpu_context_allowance,
                        peak_margin=1.2, card_reserve=2 * 1024 ** 3,
                        required_bytes=required_gpu, free_bytes=state["gpus"].get(0, 0)))
                if set(state["gpus"]) != {0} or state["gpus"][0] < required_gpu:
                    raise RuntimeError("Insufficient GPU memory for the complete fixed wave on logical 0; no fallback.")
                return [0] * count
            if state["errors"] or any(state[key] is None for key in ("cpu", "ram", "gpus")):
                warnings.warn("Resource refresh incomplete; remaining tasks will run one at a time.")
                reliable_profile = False
            # Still enforce every available bound, even after a probe failure.
            cpu_slots = state["cpu"] if state["cpu"] is not None else 1
            ram_slots = (int(usable * state["ram"] // (safety * ram_peak))
                         if state["ram"] is not None else 1)
            limit = min(int(workers), count, cpu_slots, ram_slots)
            if not reliable_profile:
                limit = min(limit, 1)
            if limit < 1:
                raise RuntimeError("Insufficient CPU/RAM budget for even one ensemble worker.")
            gpu_free = state["gpus"]
            if gpu_free is None:
                # Never guess a new device or reach outside the job's visibility.
                return [max(initial["gpus"], key=initial["gpus"].get) if initial["gpus"] else None]
            if not gpu_free:
                return [None] * limit
            capacity = {index: int(usable * free // (safety * gpu_peak)) for index, free in gpu_free.items()}
            chosen = []
            # Round robin: use different visible GPUs before reusing a GPU.
            order = sorted(capacity, key=lambda index: (-gpu_free[index], index))
            while len(chosen) < limit:
                available = [index for index in order if capacity[index] > 0]
                if not available:
                    break
                for index in available:
                    chosen.append(index)
                    capacity[index] -= 1
                    if len(chosen) == limit:
                        break
            if not chosen:
                raise RuntimeError("Insufficient free GPU memory budget for even one ensemble worker.")
            return chosen

        def run_wave(tasks, devices, state):
            """Observe whole child lifetimes, including spawn/import memory."""
            nonlocal ram_peak, gpu_peak, gpu_context_allowance, reliable_profile
            children, reports, rss_peaks = [], {}, {}
            gpu_min = dict(state["gpus"] or {})
            barrier = context.Barrier(len(tasks))
            started = time.monotonic()
            thread_environment = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
            saved_environment = {name: os.environ.get(name) for name in thread_environment} if audited else {}
            if audit is not None:
                audit["current_wave"] = list(tasks)
            try:
                # Spawn inherits these limits before importing NumPy/BLAS. The
                # parent restores its environment immediately after startup.
                if audited:
                    os.environ.update({name: "1" for name in thread_environment})
                for direction, device_id in zip(tasks, devices):
                    receiver, sender = context.Pipe(duplex=False)
                    child = context.Process(target=DiffGDM_ensemble_evaluation, args=(G, decode_target),
                        kwargs=dict(graph_name=graph_name, models_REIN=False, iszero=iszero,
                                    infer_param=base_param, postprocess=postprocess, seed=seed,
                                    _ensemble_worker=dict(direction=direction, device=device_id,
                                                          connection=sender, barrier=barrier, audit=audited)))
                    children.append((direction, child, receiver, sender))
                    child.start()
                    sender.close()
                    rss_peaks[direction] = 0
                for name, previous in saved_environment.items():
                    if previous is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = previous
                while True:
                    for direction, child, receiver, _ in children:
                        # Read exit status BEFORE polling: a report may arrive
                        # between the poll and a later process-exit observation.
                        exit_code = child.exitcode
                        try:
                            memory = psutil.Process(child.pid).memory_info()
                            rss_peaks[direction] = max(rss_peaks[direction], memory.rss,
                                                       getattr(memory, "peak_wset", 0))
                        except psutil.NoSuchProcess:
                            pass
                        except psutil.Error:
                            reliable_profile = False
                        if direction not in reports and (receiver.poll() or
                                                         (exit_code is not None and receiver.poll())):
                            try:
                                reports[direction] = receiver.recv()
                            except EOFError as exc:
                                raise RuntimeError("Ensemble worker exited without a report: " + direction) from exc
                            retain_raw_report(reports[direction])
                            if not reports[direction]["ok"]:
                                raise RuntimeError("Ensemble worker failed (no automatic retry): " + direction + "\n" +
                                                   reports[direction]["error"])
                        if exit_code is not None and (exit_code != 0 or direction not in reports):
                            raise RuntimeError("Ensemble worker exited unexpectedly: {} (exit {})".format(direction, exit_code))
                    try:
                        observed_free = gpu_free_memory()
                        for device_id in gpu_min:
                            gpu_min[device_id] = min(gpu_min[device_id], observed_free[device_id])
                    except (RuntimeError, OSError, AttributeError, ValueError, KeyError):
                        reliable_profile = False
                    if len(reports) == len(children) and all(child.exitcode is not None for _, child, _, _ in children):
                        break
                    if timeout is not None and time.monotonic() - started > timeout:
                        raise TimeoutError("Ensemble worker wave exceeded ensemble_worker_timeout; no retry.")
                    time.sleep(0.02)
            finally:
                for name, previous in saved_environment.items():
                    if previous is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = previous
                # Preserve any completed peer report even if an earlier peer
                # failed before the normal poll reached it. No result is retried.
                if audit is not None:
                    for direction, child, receiver, _ in children:
                        if direction not in reports and receiver.poll():
                            try:
                                reports[direction] = receiver.recv()
                                retain_raw_report(reports[direction])
                            except (EOFError, OSError):
                                pass
                # On error/interrupt stop and reap only THIS call's workers.
                for _, child, _, _ in children:
                    if child.pid is not None and child.is_alive():
                        child.terminate()
                for direction, child, receiver, sender in children:
                    if child.pid is not None:
                        child.join(timeout=5)
                        if child.is_alive():
                            child.kill()
                            child.join(timeout=5)
                    if audit is not None and direction not in reports and receiver.poll():
                        try:
                            reports[direction] = receiver.recv()
                            retain_raw_report(reports[direction])
                        except (EOFError, OSError):
                            pass
                    receiver.close()
                    sender.close()
                    if child.pid is not None and not child.is_alive():
                        child.close()
            for direction in tasks:
                report = reports[direction]
                report["rss_peak"] = max(rss_peaks[direction], report["os_rss_peak"])
                device_id = report["device"]
                # Device-wide delta includes contexts/workspaces but also other
                # jobs. For a same-GPU wave charge the entire delta per worker
                # (conservative), never pretend allocator bytes are total VRAM.
                report["gpu_free_delta"] = (max(0, state["gpus"][device_id] - gpu_min[device_id])
                                              if device_id in gpu_min else 0)
                report["gpu_memory_source"] = ("none" if device_id is None else
                                                "nvml" if os.name == "nt" else "cudaMemGetInfo")
                ram_peak = max(ram_peak, report["rss_peak"])
                if fixed_waves is not None:
                    # The device-wide delta belongs to a WAVE, not each process.
                    # Retain it for audit, but never multiply it by worker count.
                    gpu_peak = max(gpu_peak, report["gpu_reserved_peak"])
                    allocated_sum = sum(r["gpu_reserved_peak"] for r in reports.values()
                                        if r["device"] == device_id)
                    gpu_context_allowance = max(gpu_context_allowance,
                                                report["gpu_free_delta"] - allocated_sum)
                else:
                    gpu_peak = max(gpu_peak, report["gpu_reserved_peak"], report["gpu_free_delta"])
                if report["rss_peak"] <= 0:
                    reliable_profile = False
                log_report = {key: value for key, value in report.items() if key != "candidate"}
                log_report["candidate_size"] = len(report["candidate"])
                logger.info("ensemble_worker %s", json.dumps(log_report))
            if not reliable_profile:
                if fixed_waves is not None:
                    raise RuntimeError("Fixed-wave resource profile incomplete; no serial fallback.")
                warnings.warn("Worker resource profile incomplete; subsequent waves will be serial.")
            retain_wave(tasks, reports)
            return reports

        if fixed_waves is not None:
            for wave_index, tasks in enumerate(fixed_waves):
                audit["current_wave"] = list(tasks)
                current = initial if wave_index == 0 else snapshot()
                devices = devices_for_wave(current, len(tasks))
                logger.info("ensemble_fixed_wave directions=%s devices=%s", tasks, devices)
                results.update(run_wave(tasks, devices, current))
        else:
            first = "MVC" if "MVC" in directions else directions[0]
            devices = devices_for_wave(initial, 1)
            logger.info("ensemble_calibration direction=%s device=%s", first, devices[0])
            results.update(run_wave([first], devices, initial))
            remaining = [direction for direction in directions if direction != first]
            while remaining:
                current = snapshot()  # Previous children have exited; their memory is released.
                devices = devices_for_wave(current, len(remaining))
                tasks = remaining[:len(devices)]
                logger.info("ensemble_wave directions=%s devices=%s ram_budget=%s gpu_budget=%s",
                            tasks, devices, int(safety * ram_peak), int(safety * gpu_peak))
                results.update(run_wave(tasks, devices, current))
                remaining = remaining[len(tasks):]

    final_remove_list, final_time_all, best_remove_scores = [], 0, num_nodes + 1
    for direction in directions:
        if audit is not None:
            audit["current_direction"] = direction
        if workers == 1:
            candidate, elapsed = raw_candidate(direction, rein=models_REIN)
            if audit is not None:
                report = dict(ok=True, direction=direction, candidate=list(candidate), elapsed=elapsed,
                              device=0 if torch.cuda.is_available() else None, pid=os.getpid(), **timing)
                retain_raw_report(report)
                retain_wave([direction], {direction: report})
        else:
            candidate = list(results[direction]["candidate"])
            elapsed = results[direction]["elapsed"]
        if audit is not None:
            branch = next(item for item in audit["branches"] if item["direction"] == direction)
            if (len(candidate) != len(set(candidate)) or not set(candidate).issubset(set(g.nodes))
                    or not _DiffGDM_candidate_is_valid(G, candidate, "decycle")):
                raise RuntimeError("Invalid raw FVS in audited branch: " + direction)
        post_started = time.monotonic() if audit is not None else None
        candidate = postprocess_candidate(candidate, raw_direct=workers > 1)
        if audit is not None:
            branch.update(final_nodes=list(candidate), final_count=len(candidate),
                          postprocess_seconds=time.monotonic() - post_started)
        if audit is not None and decode_target != "decycle":
            # Audit the author's existing TreeBreak stopping rule, including
            # its two-node floor on small graphs. This changes validation only;
            # neither legacy validation nor either postprocessor is altered.
            remaining = G.copy()
            remaining.remove_nodes_from(candidate)
            final_lcc = max((len(component) for component in nx.connected_components(remaining)), default=0)
            component_limit = max(2, math.ceil(num_nodes * decode_target * 0.01))
            branch.update(final_lcc=final_lcc, component_size_limit=component_limit)
            valid = final_lcc <= component_limit
        else:
            valid = _DiffGDM_candidate_is_valid(G, candidate, decode_target)
        if audit is not None and (not valid or len(candidate) != len(set(candidate))
                                  or not set(candidate).issubset(set(g.nodes))):
            raise RuntimeError("Invalid final candidate in audited branch: " + direction)
        if valid and len(candidate) < best_remove_scores:
            best_remove_scores, final_remove_list = len(candidate), candidate
            if audit is not None:
                audit["winner"] = direction
        final_time_all += elapsed
    if not final_remove_list:
        raise RuntimeError("DiffGDM_ens did not produce a valid candidate.")
    if audit is not None:
        audit.pop("current_direction", None)
        audit.pop("current_wave", None)
    return final_remove_list, final_time_all


def DiffGDM_dismantle_evaluation(G,target,method_name="DiffGDM",graph_name=None,
                                 models_REIN=True,iszero=False,infer_param=None,
                                 postprocess="decycle",seed=123,**kwargs):
    if postprocess not in ["direct", "decycle"]:
        raise ValueError("Diffusion postprocess must be 'direct' or 'decycle'.")
    if method_name == "DiffGDM_ens":
        return DiffGDM_ensemble_evaluation(
            G, target, graph_name=graph_name, models_REIN=models_REIN,
            iszero=iszero, infer_param=infer_param,
            postprocess=postprocess, seed=seed,
        )
    # Guidance/base suffixes identify inference settings, not checkpoints.
    # Every non-ensemble DiffGDM variant uses the shared DiffGDM model files.
    if method_name.startswith("DiffGDM_"):
        method_name = "DiffGDM"
    if postprocess == "direct":
        return modelGym_evaluation(
            G, target, method_name=method_name, models_REIN=models_REIN,
            graph_name=graph_name, infer_param=infer_param,
            iszero=iszero, seed=seed, result_record=kwargs.get("result_record"),
        )
    return modelGym_decycle2dismantle_evaluation(
        G, target, method_name=method_name, graph_name=graph_name,
        models_REIN=models_REIN, iszero=iszero,
        infer_param=infer_param, seed=seed, result_record=kwargs.get("result_record"),
    )


def modelGym_decycle2dismantle_evaluation(G,decode_target,method_name,graph_name=None,models_REIN=True,iszero=False,infer_param=None,seed=123,result_record=None):

    g = G.copy()
    num_nodes = nx.number_of_nodes(g)
    infer_param = infer_param if infer_param is not None else {}
    seed_torch(seed)

    method_path = os.path.join(TRAINED, method_name)
    method_config_path = method_path + "/{}.yaml".format(method_name)
    with open(method_config_path, 'r') as f:
        method_config_param = yaml.safe_load(f)
    method_model_path = method_path + "/{}".format(method_name)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #device = "cpu"
    model,_=load_diffusion_model(path=method_model_path,device=device,infer_para=infer_param)
    model.eval()
    features=method_config_param["dataset"]["features"]
    #features ="none"
    input_g=copy.deepcopy(g)
    if infer_param.get("Missing_link"):
        input_g,_=inject_deletion_noise(input_g,
                      deletion_rate=infer_param["Missing_link"],
                      )
    elif infer_param.get("Spurious_link"):
        input_g, _ = inject_addition_noise(input_g,
                                           addition_rate=infer_param["Spurious_link"],
                                           )
    #print(input_g.nodes)
    tg_g = to_gnngraph(input_g,graph_name,features).to(device)
    time_start = time.time()
    decoded_output=model.decode_step(batch=tg_g,device=device)#
    decode_time = time.time() - time_start
    if method_name == "T2T":
        # Categorical diffusion already returns its best decoded FVS.
        solved_solutions = np.asarray(decoded_output[0], dtype=int)
    else:
        solved_candidates = [fvs_decode_np_fast(predict_labels, tg_g)
                             for predict_labels in decoded_output]
        solved_costs = [solution.sum() for solution in solved_candidates]
        solved_solutions = solved_candidates[np.argmin(solved_costs)]

    torch.cuda.empty_cache()
    solutions_map_dict = dict(zip(list(g.nodes), solved_solutions))  # 将节点实际编码序号与删除节点顺序相对应
    remove_dict = dict(filter(lambda x: x[1] == 1, solutions_map_dict.items()))
    remove_list = list(remove_dict.keys())

    seed_torch(seed)
    if decode_target=="decycle":
        remove_list=remove_list
    else:

        num_nodes = nx.number_of_nodes(G)
        stop_condition = math.ceil(num_nodes * decode_target * 0.01)
        if result_record is not None:
            result_record.update(raw_fvs_nodes=list(map(int, remove_list)), seed_calls=[seed, seed])
        remove_list, cuts=break_rein(g,remove_list,stop_condition,models_REIN)
        if result_record is not None:
            result_record["treebreak_nodes"] = list(map(int, cuts))
            result_record["before_reinsertion"] = result_record["raw_fvs_nodes"] + result_record["treebreak_nodes"]
    torch.cuda.empty_cache()

    return remove_list, decode_time

def fvs_decode_np_fast(preds, graph_data):
    """
    高效版自顶向下 FVS 解码：保持原算法逻辑，速度提升数十倍。
    """
    # 1. 获取基础数据 (适配 PyG 格式)
    edge_index = graph_data.edge_index.cpu().numpy()
    num_nodes = graph_data.num_nodes

    # 建立邻接表 (使用 list of lists，比 NetworkX 快得多)
    adj = [[] for _ in range(num_nodes)]
    degrees = np.zeros(num_nodes, dtype=int)
    for u, v in edge_index.T:
        adj[u].append(v)
        degrees[u] += 1

    # 2. 初始 2-Core 提取 (线性剪枝)
    # in_core 标记节点是否在当前的 2-Core 中
    in_core = np.ones(num_nodes, dtype=bool)

    def prune_graph(core_mask, current_degrees):
        """将所有度数 < 2 的节点从 core 中剔除"""
        queue = deque([i for i in range(num_nodes) if core_mask[i] and current_degrees[i] < 2])
        while queue:
            node = queue.popleft()
            if not core_mask[node]: continue
            core_mask[node] = False
            for neighbor in adj[node]:
                if core_mask[neighbor]:
                    current_degrees[neighbor] -= 1
                    if current_degrees[neighbor] == 1:
                        queue.append(neighbor)

    # 初始修剪
    prune_graph(in_core, degrees)

    # 3. 排序
    # 这里的逻辑与原代码一致：分数越高越优先被删除
    removal_order = np.argsort(preds)[::-1]
    order_ptr = 0  # 用于遍历排序后的节点

    solution = np.zeros(num_nodes, dtype=int)
    core_nodes_indices = np.where(in_core)[0]
    core_count = len(core_nodes_indices)

    # 4. 迭代删除逻辑 (1% 步长)
    while core_count > 0:
        # 计算这一轮需要从 core 中删除多少个预测最高分的节点
        num_to_remove = math.ceil(core_count * 0.01)
        removed_this_round = 0

        while removed_this_round < num_to_remove and order_ptr < num_nodes:
            node = removal_order[order_ptr]
            order_ptr += 1

            # 只有当该节点还在 2-Core 中时，才执行删除
            if in_core[node]:
                solution[node] = 1
                in_core[node] = False
                # 节点被删除，更新邻居度数
                for neighbor in adj[node]:
                    if in_core[neighbor]:
                        degrees[neighbor] -= 1
                removed_this_round += 1

        # 批量删除后，立即进行剪枝，缩小 2-Core 范围
        # 只需对度数可能受影响的节点进行修剪
        queue = deque([i for i in range(num_nodes) if in_core[i] and degrees[i] < 2])
        while queue:
            node = queue.popleft()
            if not in_core[node]: continue
            in_core[node] = False
            for neighbor in adj[node]:
                if in_core[neighbor]:
                    degrees[neighbor] -= 1
                    if degrees[neighbor] == 1:
                        queue.append(neighbor)

        core_count = np.sum(in_core)

    return solution.astype(int)
def break_rein(G,decycle_list,target,rein):
    '''

    :param G: nx.graph before remove nodes in decycle_list
    :param decycle_list:
    :param target: int,max lcc size
    :return: final remove list,sol_treebraek
    '''
    sol_treebraek = TreeBreak(G, decycle_list, target)
    if rein:
        final_remove_list=NodeRein(G,decycle_list+sol_treebraek,target)
        return final_remove_list,sol_treebraek
    else:
        return decycle_list+sol_treebraek,sol_treebraek
def modelGym_keynodes_predict(G,method_name,infer_param=None,graph_name=None,seed=123):
    method_path = os.path.join(TRAINED, method_name)
    target_radio=100
    method_config_path = method_path + "/{}.yaml".format(method_name)
    with open(method_config_path, 'r') as f:
        method_config_param = yaml.safe_load(f)

    method_model_path = method_path + "/{}".format(method_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #device = "cpu"
    g = copy.deepcopy(G)
    num_nodes = nx.number_of_nodes(g)
    features = method_config_param["dataset"]["features"]
    tg_g = to_gnngraph(g,graph_name,features).to(device)
    seed_torch(seed)
    if "DiffGDM" in method_name:

        model, _ = load_diffusion_model(path=method_model_path, device=device, infer_para=infer_param)
        model.eval()
        time_start = time.time()
        decyle_keynodes_probs_list,target_keynodes_probs_list, _ = model.heatmap_pred_step(batch=tg_g, device=device)

        all_sample=len(decyle_keynodes_probs_list)
        keynodes_predictions = np.zeros(num_nodes)
        for keynodes_probs in decyle_keynodes_probs_list:
            keynodes_predictions = keynodes_predictions + keynodes_probs
        if target_keynodes_probs_list is not None:
            target_keynodes_predictions = np.zeros(num_nodes)
            for keynodes_probs in target_keynodes_probs_list:
                target_keynodes_predictions = target_keynodes_predictions + keynodes_probs
            keynodes_predictions=(keynodes_predictions+target_radio*target_keynodes_predictions)/(1+target_radio)

        average_predicts = keynodes_predictions / all_sample
        predictions =[ dict(zip(list(g.nodes), average_predicts))]
        # predictions=[]
        # for keynodes_probs in keynodes_probs_list:
        #     predictions.append(dict(zip(list(g.nodes), keynodes_probs.tolist())))
        time_int = time.time() - time_start
        return predictions, time_int
    else:
        model, _ = load_model(path=method_model_path, model=graph_models, device=device)
        model.eval()
        time_start = time.time()

        x, edge_index = tg_g.x, tg_g.edge_index

        pred = model(tg_g).squeeze().cpu().detach().numpy()
        pred=pred.astype(float)
        # 下几行将预测值与网络节点序号做映射，因此无需考虑网络节点序号问题
        predictions =[ dict(zip(list(g.nodes), pred))]
        time_int = time.time() - time_start
        return predictions, time_int


def Random_dismantle(G,target,method_name):



    g = G.copy()
    num_nodes = nx.number_of_nodes(g)

    time_start = time.time()
    pred=np.random.rand(num_nodes)
    predictions = list(zip(list(g.nodes), pred))
    sorted_prediction = sorted(predictions, key=itemgetter(1), reverse=True)
    removal_order = list(map(itemgetter(0), sorted_prediction))
    removal_order=list(map(int, removal_order))

    num_nodes = nx.number_of_nodes(g)
    lcc_size = len(max(nx.connected_components(g), key=len))
    stop_condition=math.ceil(num_nodes * target * 0.01)
    remove_list = []
    while lcc_size and lcc_size >= stop_condition:
        remove_counts = math.ceil(lcc_size * 0.01)
       # remove_counts=1
        remove_nodes, removal_order = extract_list_del(removal_order, end=remove_counts)
        g.remove_nodes_from(remove_nodes)
        remove_list += remove_nodes
        connected_component = list(nx.connected_components(g))
        if connected_component:
            lcc_size = len(max(connected_component, key=len))
        else:
            lcc_size=0
    if method_name=="random_rein":
        remove_list=NodeRein(G,remove_list,target=stop_condition)
    time_int = time.time() - time_start
    return remove_list, time_int

def Random_decycle_dismantle(G,target,method_name, result_record=None):
    """Randomly decycle ``G`` with the shared 2-core decoding logic."""
    time_start = time.time()
    num_nodes = G.number_of_nodes()
    if num_nodes == 0:
        return [], time.time() - time_start

    nodes = list(G.nodes)
    node_to_index = {node: index for index, node in enumerate(nodes)}
    adj = [[node_to_index[neighbor] for neighbor in G.neighbors(node)] for node in nodes]
    degrees = np.fromiter((len(neighbors) for neighbors in adj), dtype=int)
    in_core = np.ones(num_nodes, dtype=bool)

    def prune_core():
        queue = deque(index for index in range(num_nodes)
                      if in_core[index] and degrees[index] < 2)
        while queue:
            node = queue.popleft()
            if not in_core[node]:
                continue
            in_core[node] = False
            for neighbor in adj[node]:
                if in_core[neighbor]:
                    degrees[neighbor] -= 1
                    if degrees[neighbor] == 1:
                        queue.append(neighbor)

    prune_core()
    removal_order = np.argsort(np.random.rand(num_nodes))[::-1]
    solution = np.zeros(num_nodes, dtype=bool)
    order_ptr = 0

    while in_core.any():
        num_to_remove = math.ceil(in_core.sum() * 0.01)
        removed = 0
        while removed < num_to_remove:
            node = removal_order[order_ptr]
            order_ptr += 1
            if not in_core[node]:
                continue
            solution[node] = True
            in_core[node] = False
            for neighbor in adj[node]:
                if in_core[neighbor]:
                    degrees[neighbor] -= 1
            removed += 1
        prune_core()

    stop_condition = math.ceil(num_nodes * target * 0.01)
    decycle_list = [nodes[index] for index in np.flatnonzero(solution)]
    if result_record is not None:
        result_record['raw_fvs_nodes'] = list(map(int,decycle_list))
    remove_list, _ = break_rein(G, decycle_list, stop_condition, rein=True)

    return remove_list, time.time() - time_start
def model_rank(G,method_name):
    method_path=os.path.join(TRAINED,method_name)

    method_config_path=method_path+"/{}.yaml".format(method_name)
    with open(method_config_path,'r') as f:
        method_config_param=yaml.safe_load(f)

    method_model_path = method_path + "/{}".format(method_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #device="cpu"
    model,_=load_model(path=method_model_path,model=graph_models,device=device)

    model.eval()
    g = G.copy()
    features=method_config_param["dataset"]["dataset_features"]
    tg_g = to_gnngraph(g,features).to(device)
    #tg_g = to_gnngraph(g, features)


    pred = model(tg_g).squeeze().tolist()

    # predictions = list(zip(list(g.nodes), pred))
    # sorted_prediction = sorted(predictions, key=itemgetter(1), reverse=True)
    # removal_order = list(map(itemgetter(0), sorted_prediction))
    # removal_order=list(map(int, removal_order))

    return pred


def inject_deletion_noise(G: nx.Graph,
                          deletion_rate: float,
                          seed: int = 42,
                          ensure_connected: bool = False) -> Tuple[nx.Graph, float]:
    """
    注入第一类结构噪声：随机缺失真实边（Edge Deletion）

    参数:
    ----------
    G : nx.Graph
        输入的无向图
    deletion_rate : float
        边删除比例，范围[0, 1]。表示将被删除的边数占总边数的比例。
    seed : int
        随机种子，确保结果可重复
    ensure_connected : bool
        如果为True，在删除边后检查并保持图的连通性（可能删除少于预期的边）

    返回:
    ----------
    G_noisy : nx.Graph
        注入删除噪声后的图
    actual_deletion_rate : float
        实际删除的边比例
    """
    if deletion_rate < 0 or deletion_rate > 1:
        raise ValueError("删除比例必须在[0,1]范围内")

    np.random.seed(seed)
    G_noisy = G.copy()

    if G_noisy.number_of_edges() == 0:
        warnings.warn("输入图没有边，无法进行边删除")
        return G_noisy, 0.0

    # 获取所有边
    edges = list(G_noisy.edges())
    num_edges = len(edges)
    num_to_delete = int(num_edges * deletion_rate)

    if num_to_delete <= 0:
        return G_noisy, 0.0

    # 随机选择要删除的边
    indices_to_delete = np.random.choice(num_edges, size=num_to_delete, replace=False)

    # 记录原始连通性（如果需要保持）
    was_connected = nx.is_connected(G_noisy) if ensure_connected else False

    deleted_count = 0
    for idx in indices_to_delete:
        u, v = edges[idx]
        if G_noisy.has_edge(u, v):  # 确保边还存在
            G_noisy.remove_edge(u, v)
            deleted_count += 1

            # 如果要求保持连通性且图已不连通，则停止删除
            if ensure_connected and was_connected and not nx.is_connected(G_noisy):
                G_noisy.add_edge(u, v)  # 恢复这条边
                deleted_count -= 1
                break

    actual_deletion_rate = deleted_count / num_edges
    return G_noisy, actual_deletion_rate


# 可选的优化：使用更高效的方法采样不存在的边
def inject_addition_noise(G: nx.Graph,
                                    addition_rate: float,
                                    seed: int = 42,
                                    allow_self_loops: bool = False) -> Tuple[nx.Graph, float]:
    """
    高效版本：特别适用于大型稀疏图
    """
    if addition_rate < 0 or addition_rate > 1:
        raise ValueError("添加比例必须在[0,1]范围内")

    np.random.seed(seed)
    random.seed(seed)
    G_noisy = G.copy()
    nodes = list(G_noisy.nodes())
    n = len(nodes)

    if n < 2:
        warnings.warn("节点数太少，无法添加边")
        return G_noisy, 0.0

    # 计算边数
    max_possible_edges = n * (n - 1) // 2
    current_edges = G_noisy.number_of_edges()
    num_possible = max_possible_edges - current_edges

    if num_possible == 0:
        warnings.warn("图已是完全图，无法添加更多边")
        return G_noisy, 0.0

    # 计算需要添加的边数
    num_by_current = int(current_edges * addition_rate)
    num_by_possible = int(num_possible * addition_rate)
    num_to_add = min(num_by_current, num_by_possible)

    if num_to_add <= 0:
        return G_noisy, 0.0

    # 方法1：如果图比较稠密，使用基于索引的方法
    density = 2 * current_edges / (n * (n - 1)) if n > 1 else 0
    if density > 0.5:  # 图比较稠密
        # 为稀疏的缺失边生成索引
        node_to_idx = {node: i for i, node in enumerate(nodes)}

        # 使用邻接矩阵加速查找（稀疏存储）
        adj_set = set()
        for u, v in G_noisy.edges():
            i, j = node_to_idx[u], node_to_idx[v]
            if i < j:
                adj_set.add(i * n + j)
            else:
                adj_set.add(j * n + i)

        # 采样不存在的边
        added_count = 0
        max_attempts = num_to_add * 10

        while added_count < num_to_add and max_attempts > 0:
            i, j = random.sample(range(n), 2)
            if i > j:
                i, j = j, i

            edge_hash = i * n + j
            if edge_hash not in adj_set:
                G_noisy.add_edge(nodes[i], nodes[j])
                adj_set.add(edge_hash)
                added_count += 1

            max_attempts -= 1
    else:
        # 方法2：如果图比较稀疏，使用简单的随机采样
        added_edges = set()
        added_count = 0
        attempts = 0
        max_attempts = num_to_add * 100

        while added_count < num_to_add and attempts < max_attempts:
            u = random.choice(nodes)
            v = random.choice(nodes)

            if u == v and not allow_self_loops:
                attempts += 1
                continue

            if u > v:
                u, v = v, u

            edge_key = (u, v)

            if not G_noisy.has_edge(u, v) and edge_key not in added_edges:
                G_noisy.add_edge(u, v)
                added_edges.add(edge_key)
                added_count += 1

            attempts += 1

    actual_addition_rate = added_count / num_possible
    return G_noisy, actual_addition_rate


if __name__=="__main__":
   pass
