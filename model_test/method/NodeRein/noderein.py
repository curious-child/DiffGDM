
from ctypes import *
import re
from pathlib import Path

import win32api
from networkx import generate_edgelist


def NodeRein(G,remove_list,target, *, work_dir=None):
    native = Path(__file__).resolve().parent
    folder = Path(work_dir) if work_dir is not None else native
    path = str(folder / 'graph.txt')
    if work_dir is not None:
        (folder / 'graph.txt_out').unlink(missing_ok=True)
    with open(path, "wb") as fh:
        for line in generate_edgelist(G, ' ', data=False):
            line = "D " + line + "\n"
            fh.write(line.encode("utf-8"))
        for i in remove_list:
            line='S '+str(i)+"\n"
            fh.write(line.encode("utf-8"))

    dll = CDLL(str(native / 'NodeRein.dll'))
    try:
        dll.main(create_string_buffer(path.encode(encoding="utf-8")), c_int(target))
    finally:
        win32api.FreeLibrary(dll._handle)
    final_remove_list = []
    with open(path+'_out', 'r') as fo:
        for line in fo:
            if 'S' in line:
                number = re.findall(r"\d+", line)
                number = int(number.pop())
                final_remove_list.append(number)
    return final_remove_list
