"""
python3 -m examples.benchmark_sync_check.benchmark_sync_check {--short|--full}
"""
from typing import List, Tuple
import json
import timeit
import os
import sys
from . import common
from dataclasses import replace

this_dir, _ = os.path.split(__file__)
sys.path[:0] = [os.path.join(this_dir, "..")]

# Configure camspork (sync check) jit dir before importing procs
os.environ.setdefault("CAMSPORK_JIT_DIR", os.path.join(this_dir, "jit"))

# Import GEMM and sporkbench modules
# Known risk: this has the side effect of regenerating the JSON cases,
# but this should be deterministic and idempotent.
from exo.platforms.Sm90.tk_gemm_util import GemmConfig, schedule_gemm
from pldi_Sm80_gemm.exocc_Sm80_starter import Sm80_f16_gemm
from Sm90a_tk_fa.exocc_Sm90a_tk_attn_fwd import make_attn

if __name__ == "__main__":
    # Note, diagnose missing flag BEFORE expensive proc generation!
    if len(sys.argv) != 2:
        raise ValueError("Expect --short or --full")
    if sys.argv[1] == "--full":
        filter_problem_sizes = lambda sizes: sizes
    elif sys.argv[1] == "--short":
        filter_problem_sizes = lambda sizes: sizes[:(len(sizes) + 1) // 2]
    else:
        raise ValueError("Expect --short or --full")
else:
    filter_problem_sizes = lambda sizes: sizes

gemm_config = GemmConfig(
    A_type=common.Sm90a_gemm_precision,
    A_major="row",
    B_type=common.Sm90a_gemm_precision,
    B_major="col",
    C_type="f32",
    C_major="row",
)
Sm90a_coop_gemm_M1_KF = schedule_gemm(replace(gemm_config, ncta_M=1, ping_pong=False, enable_split_k=False))
Sm90a_coop_gemm_M2_KF = schedule_gemm(replace(gemm_config, ncta_M=2, ping_pong=False, enable_split_k=False))
Sm90a_coop_gemm_M1_KT = schedule_gemm(replace(gemm_config, ncta_M=1, ping_pong=False, enable_split_k=True))
Sm90a_coop_gemm_M2_KT = schedule_gemm(replace(gemm_config, ncta_M=2, ping_pong=False, enable_split_k=True))
Sm90a_ping_pong_gemm = schedule_gemm(replace(gemm_config, ping_pong=True, K_cluster=common.ping_pong_K, K_cluster_no_wrap=True))
Sm90a_attn_causalF = make_attn(Hdim=common.attn_Hdim, causal=False, cases=[])
Sm90a_attn_causalT = make_attn(Hdim=common.attn_Hdim, causal=True, cases=[])

def benchmark(p, sz_to_args, original_problem_sizes) -> List[Tuple[int, float]]:
    problem_sizes = filter_problem_sizes(original_problem_sizes)
    results = []
    for number in (1, 5):  # 1 is warmup
        for sz in problem_sizes:
            def callback():
                p.sync_check(**sz_to_args(sz))
            dt = timeit.timeit(callback, number=number) / number
            print("%4d %9.2f %s" % (sz, dt, p.name()), file=sys.stderr)
            if number > 1:
                results.append((sz, dt))
    return results


if __name__ == "__main__":
    results = {}

    with os.popen("lscpu") as lscpu:
        results["lscpu"] = lscpu.read()

    results[
        common.Sm90a_coop_gemm_M1_KF_label
    ] = benchmark(
        Sm90a_coop_gemm_M1_KF,
        lambda sz: common.sz_to_coop_gemm_args(sz, False),
        common.Sm90a_gemm_problem_sizes,
    )
    results[
        common.Sm90a_coop_gemm_M2_KF_label
    ] = benchmark(
        Sm90a_coop_gemm_M2_KF,
        lambda sz: common.sz_to_coop_gemm_args(sz, False),
        common.Sm90a_gemm_problem_sizes,
    )
    results[
        common.Sm90a_coop_gemm_M1_KT_label
    ] = benchmark(
        Sm90a_coop_gemm_M1_KT,
        lambda sz: common.sz_to_coop_gemm_args(sz, True),
        common.Sm90a_gemm_problem_sizes,
    )
    results[
        common.Sm90a_coop_gemm_M2_KT_label
    ] = benchmark(
        Sm90a_coop_gemm_M2_KT,
        lambda sz: common.sz_to_coop_gemm_args(sz, True),
        common.Sm90a_gemm_problem_sizes,
    )
    results[
        common.Sm90a_ping_pong_gemm_label
    ] = benchmark(
        Sm90a_ping_pong_gemm,
        common.sz_to_ping_pong_gemm_args,
        common.Sm90a_gemm_problem_sizes,
    )
    results[
        common.Sm80_f16_gemm_label
    ] = benchmark(
        Sm80_f16_gemm,
        common.sz_to_Sm80_gemm_args,
        common.Sm80_gemm_problem_sizes,
    )
    results[
        common.Sm90a_attn_causalF_label
    ] = benchmark(
        Sm90a_attn_causalF,
        common.sz_to_attn_args,
        common.Sm90a_attn_SeqLen_sizes,
    )
    results[
        common.Sm90a_attn_causalT_label
    ] = benchmark(
        Sm90a_attn_causalT,
        common.sz_to_attn_args,
        common.Sm90a_attn_SeqLen_sizes,
    )

    this_dir = os.path.split(__file__)[0]
    out_name = os.path.join(this_dir, "benchmark_sync_check.json")
    print(out_name)
    with open(out_name, "w") as f:
        json.dump(results, f)
