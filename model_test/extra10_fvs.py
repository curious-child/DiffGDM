"""Export the Windows decycling results or CI order for use on Linux."""
import argparse
import ctypes
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from result_cache import ROOT, result_path

HERE = Path(__file__).resolve().parent
BPD = HERE / 'method/BPD/BPD.dll'
MS = HERE / 'method/MinSum/decycler.exe'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import networkx as nx
    from real_seed_variance import read_real_network
    assert sha(BPD) == 'f755845e661efdc0327e4a407aeeaae01122fc7361186fa945cfeb89aae05590'
    assert sha(MS) == '3d6225b1449fff8176b6ccf0ef595490479adfd5311c1d6cdb00b3821e02aa3c'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='real_extra10',choices=['real_all','real_extra10','synth','synth_size'])
    parser.add_argument('--ci',action='store_true',help='CI order for the original real networks only')
    parser.add_argument('--graphs',nargs='+')
    parser.add_argument('--output',type=result_path)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / 'native' / ('ci.json' if args.ci else args.dataset+'.json')
    if args.output.exists():
        parser.error('Output exists')
    folder = HERE/'dataset'/('dataset_'+args.dataset)
    paths = {p.stem:p for p in folder.glob('*.graphml')}
    if not paths or set(args.graphs or [])-paths.keys():
        parser.error('Unknown graph or missing data')
    methods = [('BPD',None)]
    methods += [('MinSum',s) for s in range(123,128)] if args.dataset=='real_extra10' else [('MinSum',None)]
    out = {}
    for name in args.graphs or sorted(paths):
        g = read_real_network(str(paths[name]))
        n,m = len(g),g.number_of_edges()
        nx.relabel_nodes(g, {0:n}, copy=False)
        assert set(g) == set(range(1,n+1))
        if args.ci:
            if args.dataset!='real_all':
                parser.error('Use --ci with --dataset real_all')
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'CITEMP.csv'
                nx.write_edgelist(g,path,delimiter=',',data=False)
                subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'ci'],cwd=folder,check=True)
                with Path(str(path)+'_out').open() as f:
                    ids = [int(row[1]) for row in csv.reader(f)]
                if len(ids)!=len(set(ids)) or not set(ids)<=set(g):
                    raise ValueError('Invalid CI ranking')
                out[name] = dict(graph_sha256=sha(paths[name]),CI=dict(ranking=[v%n for v in ids]))
            continue
        raw = ''.join('D '+s+'\n' for s in nx.generate_edgelist(g, delimiter=' ', data=False)).encode()
        for method,seed in methods:
            with tempfile.TemporaryDirectory(prefix='extra10_') as folder:
                start=perf_counter()
                if method == 'BPD':
                    b = Path(folder)/'method/BPD'
                    b.mkdir(parents=True)
                    nx.write_edgelist(g, b/'bpdtemp.txt', delimiter=' ', data=False)
                    subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), 'bpd',
                                    str(n), str(m), str((n+99)//100)], cwd=folder,
                                   capture_output=True, check=True)
                    words = (b/'bpdtemp.txtFVS').read_text().split()
                    ids = list(map(int, words[2:]))
                    assert words[:2] == ['FVS', str(len(ids))]
                else:
                    command = [str(MS),'-o']
                    if seed is not None:
                        command.extend(['-s', str(seed), '-z', str(seed)])
                    proc = subprocess.run(command, input=raw, capture_output=True, cwd=folder,
                                          check=True)
                    ids = [int(s.split()[1]) for s in proc.stdout.splitlines() if s.startswith(b'S ')]
                elapsed=perf_counter()-start
                assert ids and set(ids) <= set(g) and len(ids) == len(set(ids))
                h = g.copy()
                h.remove_nodes_from(ids)
                assert nx.is_forest(h), (name,method,seed)
                out.setdefault(name,{}).setdefault(method,{})[str(seed)] = {
                    'raw_fvs_nodes':[0 if x==n else x for x in ids],'solve_seconds':elapsed}
                print(name,method,seed,len(ids),flush=True)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x') as f:
        json.dump(out,f,separators=(',',':'))


if __name__ == '__main__':
    if sys.argv[1:2] == ['ci']:
        dll = HERE/'method/CI/ComplexCi.dll'
        if sha(dll) != '8412e102d24b47cfbcf98839b7fb70b793c68a3140e57693c05d93da48f84c23':
            raise ValueError('Unexpected CI solver')
        ctypes.CDLL(str(dll)).submain(ctypes.create_string_buffer(b'CITEMP.csv'),
                                      2,0,1,1,ctypes.c_double(.01),ctypes.c_bool(True))
    elif sys.argv[1:2] == ['bpd']:
        ctypes.CDLL(str(BPD)).main(ctypes.create_string_buffer(b'method/BPD/bpdtemp.txt'),
                                  *(ctypes.c_int(int(k)) for k in sys.argv[2:]))
    else:
        main()
