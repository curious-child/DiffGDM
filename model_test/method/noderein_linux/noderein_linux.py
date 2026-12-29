import subprocess
from pathlib import Path
import re
from networkx import generate_edgelist



def NodeRein_linux(G, remove_list, target, *, work_dir=None):
    if work_dir is None:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as work:
            return NodeRein_linux(G,remove_list,target,work_dir=work)
    native = Path(__file__).resolve().parent
    folder = Path(work_dir)
    path = folder / 'graph.txt'
    with open(path, "wb") as fh:
        for line in generate_edgelist(G, ' ', data=False):
            line = "D " + line + "\n"
            fh.write(line.encode("utf-8"))
        for i in remove_list:
            line = 'S ' + str(i) + "\n"
            fh.write(line.encode("utf-8"))
    output = folder / 'output.txt'
    with path.open('rb') as source, output.open('wb') as dest:
        subprocess.run([str(native / 'reverse-greedy'), '-t', str(target)],
                       stdin=source, stdout=dest, cwd=folder, check=True)
    final_remove_list = []
    with open(output, 'r') as fo:
        for line in fo:
            if 'S' in line:
                number = re.findall(r"\d+", line)
                number = int(number.pop())
                final_remove_list.append(number)
    return final_remove_list
