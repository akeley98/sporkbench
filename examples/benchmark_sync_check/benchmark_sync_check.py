"""
python3 -m examples.benchmark_sync_check.benchmark_sync_check {plot name} {--short|--full}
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

# Configure camspork (sync check) jit dir before generating procs
os.environ.setdefault("CAMSPORK_JIT_DIR", os.path.join(this_dir, "jit"))

if __name__ == "__main__":
    # Note, diagnose missing flag BEFORE expensive proc generation!
    if len(sys.argv) != 3:
        raise ValueError("Expect 2 arguments {plot name} {--short|--full}")
    if sys.argv[2] == "--full":
        filter_problem_sizes = lambda sizes: sizes
    elif sys.argv[2] == "--short":
        filter_problem_sizes = lambda sizes: sizes[:(len(sizes) + 1) // 2]
    else:
        raise ValueError(f"Expect --short or --full, not {sys.argv[2]}")
    plot_name = sys.argv[1]
else:
    filter_problem_sizes = lambda sizes: sizes

from exo.platforms.Sm90.tk_gemm_util import GemmConfig, schedule_gemm

gemm_config = GemmConfig(
    A_type=common.Sm90a_gemm_precision,
    A_major="row",
    B_type=common.Sm90a_gemm_precision,
    B_major="col",
    C_type="f32",
    C_major="row",
)


def proc_from_label(label):
    # Known risk: importing sporkbench modules has the side effect of regenerating the JSON cases,
    # but this should be deterministic and idempotent.
    if label == common.Sm80_f16_gemm_label:
        from pldi_Sm80_gemm.exocc_Sm80_starter import Sm80_f16_gemm
        return Sm80_f16_gemm
    if label == common.Sm90a_coop_gemm_M1_KF_label:
        return schedule_gemm(replace(gemm_config, ncta_M=1, ping_pong=False, enable_split_k=False))
    if label == common.Sm90a_coop_gemm_M2_KF_label:
        return schedule_gemm(replace(gemm_config, ncta_M=2, ping_pong=False, enable_split_k=False))
    if label == common.Sm90a_coop_gemm_M1_KT_label:
        return schedule_gemm(replace(gemm_config, ncta_M=1, ping_pong=False, enable_split_k=True))
    if label == common.Sm90a_coop_gemm_M2_KT_label:
        return schedule_gemm(replace(gemm_config, ncta_M=2, ping_pong=False, enable_split_k=True))
    if label == common.Sm90a_ping_pong_gemm_label:
        return schedule_gemm(replace(gemm_config, ping_pong=True, K_cluster=common.ping_pong_K, K_cluster_no_wrap=True))
    if label == common.Sm90a_attn_causalF_label:
        from Sm90a_tk_fa.exocc_Sm90a_tk_attn_fwd import make_attn
        return make_attn(Hdim=common.attn_Hdim, causal=False, cases=[])
    if label == common.Sm90a_attn_causalT_label:
        from Sm90a_tk_fa.exocc_Sm90a_tk_attn_fwd import make_attn
        return make_attn(Hdim=common.attn_Hdim, causal=True, cases=[])
    assert 0, f"Unknown label {label!r}"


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


def main(plot_name_arg):
    results = {}

    with os.popen("lscpu") as lscpu:
        results["lscpu"] = lscpu.read()

    for _plot in common.plots:
        if _plot.name == plot_name_arg:
            plot = _plot
            break
    else:
        raise ValueError(f"Unknown plot name {plot_name_arg}")

    this_dir = os.path.split(__file__)[0]
    out_name = os.path.join(this_dir, f"benchmark_{plot.name}.json")
    print(out_name)

    for label in plot.labels:
        assert label != "lscpu"
        p = proc_from_label(label)
        sz_to_args = common.sz_to_args_from_label(label)
        results[label] = benchmark(p, sz_to_args, plot.problem_sizes)

    with open(out_name, "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main(plot_name)
