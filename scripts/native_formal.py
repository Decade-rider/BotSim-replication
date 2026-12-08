"""Use Mesa initialization and NumPy's own next_double for accelerated formal ticks."""
import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np
from botsim.model import BotSimModel, HUMAN, BAD_BOT, IC_BOT, GOOD_BOT

DEFAULT_KERNEL_DIR = Path(__file__).resolve().parents[1] / "build" / "native"

@cache
def kernel(path, parallel=False):
    dll = ct.CDLL(str(Path(path).resolve()))
    fn = dll.simulate_parallel_correction_only if parallel else dll.simulate_correction_only
    integers = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int, ct.c_int, integers, integers, integers, ct.c_int, ct.c_int,
                   ct.c_double, ct.c_double, ct.c_double] + (
        [np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS"), integers, ct.c_int]
        if parallel else [ct.c_void_p, ct.c_void_p, integers])
    fn.restype = ct.c_int
    return fn


def run(spec, dll, threads=None):
    m = BotSimModel(**spec)
    if (m.flip_oneway or not m.flip_resets_counts or m.flip_rule != "opposite"
            or m.propagate_mode != "full"):
        raise ValueError("Native loop supports the default paper transition rules only")
    agents = list(m.agents)
    ids = {a.unique_id: i for i, a in enumerate(agents)}
    kinds = np.array([(HUMAN,BAD_BOT,IC_BOT,GOOD_BOT).index(a.kind) for a in agents], dtype=np.int32)
    offsets, neighbors = [0], []
    for a in agents:
        neighbors.extend(ids[b.unique_id] for b in m.grid.get_neighbors(a.pos, include_center=False))
        offsets.append(len(neighbors))
    trace=np.empty(m.max_ticks, dtype=np.int32)
    common=(len(agents), m.n_h, kinds, np.array(offsets,np.int32),
            np.array(neighbors,np.int32), m.max_ticks, m.threshold, m.p_g,m.p_c,m.p_p,
    )
    if threads is None:
        rng=m.rng.bit_generator.ctypes
        stop=kernel(dll)(*common,rng.state_address,ct.cast(rng.next_double,ct.c_void_p),trace)
    else:
        state=m.rng.bit_generator.state
        if state["bit_generator"]!="PCG64" or threads<1:
            raise ValueError("Parallel draws require PCG64 and at least one CPU thread")
        words=np.array([word for k in ("state","inc") for word in
                        (state["state"][k] % (1<<64), state["state"][k] >> 64)],dtype=np.uint64)
        stop=kernel(dll,True)(*common,words,trace,threads)
        state["state"]["state"]=int(words[0]) + (int(words[1])<<64)
        m.rng.bit_generator.state=state
    if stop < 1:
        raise MemoryError("Native model could not allocate message storage")
    trace=trace[:stop]
    hits=np.flatnonzero(trace>m.n_h/2)
    nb=int(trace[-1])
    keys=("n_h","alpha1","alpha2","alpha3","seed","placement","topology","network_p",
          "max_ticks","p_g","p_c","p_p","threshold","propagate_mode","flip_rule","flip_resets_counts","flip_oneway")
    row={k: spec[k] for k in keys}
    row.update(ic_generates_originals=False, ws_k=m.topology_kwargs.get("k"), Step=stop,n_good_humans=m.n_h-nb,
               n_bad_humans=nb,bad_human_majority_tick=int(hits[0])+1 if len(hits) else None,
               all_bad_tick=stop if nb==m.n_h else None,
               stop_reason="all_bad" if nb==m.n_h else "max_ticks",msg_budget=None)
    return row,trace
