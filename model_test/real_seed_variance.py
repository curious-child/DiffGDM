"""Graph loading and checks shared by the released experiments."""
import hashlib
import json
import math
from pathlib import Path

KBS_GRAPH_MAP_SHA256 = "bbcdd10605bf65fdb60c30c9de86410dc03a4ae81fcf0c47d4aca8b27571c638"
PAIRED_GRAPHS = (
    "arenas-meta", "cfinder-google", "corruption", "dblp-cite", "econ-wm1",
    "ego-twitter", "eu-powergrid", "inf-USAir97", "internet-topology", "linux",
    "maayan-figeys", "maayan-foodweb", "maayan-vidal", "moreno_crime_projected",
    "moreno_propro", "munmun_digg_reply_LCC", "opsahl-openflights",
    "opsahl-powergrid", "oregon2_010526", "p2p-Gnutella06", "petster-hamster",
    "power-eris1176", "subelj_jdk_jdk", "subelj_jung-j_jung-j", "web-EPA",
    "web-webbase-2001", "wikipedia_link_kn",
)
PAIRED_CHECKPOINT_SHA256 = "34f2ba53b7dd28ace02aa247104b048df75ac599bf2c5de6f9f1cd10d9ed464d"
PAIRED_GUIDE_SHA256 = {
    "ACC": "02225d05a43e8c97405cd67ec8bc51c6aa34502c3d0d6276ee36897ae736ce38",
    "Density": "2faa859433a5ba18245de1292b8b837cfd204aecf42af0be0ec50139e0f25797",
    "GCC": "26ed78eb07554106a64f764d56d1a4283f0d06000457eea8f7c2021d1843f185",
    "GE": "993e947bc81b972afb04aa1c45cdae376090e6abb5366259e550a5e9e99ebefe",
    "LCC": "91bf1abc1a8a9e3e22b2470e767d3951863857c885b35e978a43d86e7ab4cb85",
    "NC": "af925bbf951802becfb8fa81eeb0c9638b5bc20eb022b72d59cccd28a2f9cbd6",
}
PAIRED_REQUIRED_PARAM = {
    "parallel_sampling": 4, "sequential_sampling": 2,
    "rewrite_steps": 6, "rewrite_ratio": .5, "inference_diffusion_steps": 20,
    "gradient_estimator_type": "cost_estimator", "target_weight": 1,
    "MVC_P": 1000, "task_model": "FVSModel", "diffusion_type": "discretFlow",
    "use_tag": True,
}


def read_real_network(file_path):
    import igraph
    import networkx as nx

    graph = igraph.Graph.Read_GraphML(file_path).to_networkx()
    graph = nx.Graph(graph)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    graph.remove_nodes_from(list(nx.isolates(graph)))
    return nx.convert_node_labels_to_integers(graph)


def _paired_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _paired_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paired_graph_files(root, dataset=None):
    dataset = Path(dataset) if dataset else Path(root) / "dataset/dataset_real_all"
    paths = sorted(dataset.glob("*.graphml"))
    if tuple(path.stem for path in paths) != PAIRED_GRAPHS:
        raise ValueError("Paired run requires exactly the original 27 real networks")
    return paths


def _paired_nodes(nodes, node_count, label):
    if (not isinstance(nodes, list) or any(isinstance(node, bool) or not isinstance(node, int)
                                         or not 0 <= node < node_count for node in nodes)
            or len(set(nodes)) != len(nodes)):
        raise ValueError("Invalid or duplicate nodes in " + label)
    return nodes


def _paired_metrics(graph, raw, final):
    import networkx as nx

    node_count = graph.number_of_nodes()
    _paired_nodes(raw, node_count, "raw FVS")
    _paired_nodes(final, node_count, "final deletion set")
    remaining = graph.copy()
    remaining.remove_nodes_from(raw)
    if remaining.number_of_nodes() and not nx.is_forest(remaining):
        raise ValueError("Raw FVS does not leave a forest")
    remaining = graph.copy()
    remaining.remove_nodes_from(final)
    lcc = max((len(component) for component in nx.connected_components(remaining)), default=0)
    threshold = math.ceil(node_count * .01)
    if lcc > threshold:
        raise ValueError("Final deletion set violates the original LCC threshold")
    return {"raw_fvs_ratio": len(raw) / node_count, "raw_fvs_valid": True,
            "cfn": len(final) / node_count, "final_lcc": lcc, "lcc_threshold": threshold}
