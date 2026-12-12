from typing import List
from dataclasses import dataclass, replace

@dataclass(slots=True)
class Plot:
    name: str
    title: str
    axis: str
    problem_sizes: List[int]
    labels: List[str]

Sm90a_gemm_problem_sizes = [512, 640, 768, 1024, 1536, 2048, 3072, 4096]
Sm80_gemm_problem_sizes = [512, 1024, 1536, 2048]
Sm90a_attn_SeqLen_sizes = [768 << n for n in range(0, 4)]

ping_pong_K = 512
K_split=4
Sm90a_gemm_precision = "bf16"
plots = []

### Cooperative GEMM ###

def sz_to_coop_gemm_args(sz, split_k):
    # RISK: not currently enforcing M, N, K divisibility restrictions.
    if split_k:
        assert sz % K_split == 0, sz
        return dict(L=1, M=sz, N=sz, K_cluster=sz//K_split, K_split=K_split)
    else:
        return dict(L=1, M=sz, N=sz, K_cluster=sz, K_split=1)

Sm90a_coop_gemm_M1_KF_label = f"non-split-k, clusterDim=1"
Sm90a_coop_gemm_M2_KF_label = f"non-split-k, clusterDim=2"
Sm90a_coop_gemm_M1_KT_label = f"split-k (K_split={K_split}), clusterDim=1"
Sm90a_coop_gemm_M2_KT_label = f"split-k (K_split={K_split}), clusterDim=2"
plots.append(
    Plot(
        "Sm90a_coop_gemm",
        f"sm_90a {Sm90a_gemm_precision} co-op GEMM, L=1",
        "M = N = K",
        Sm90a_gemm_problem_sizes,
        [
            Sm90a_coop_gemm_M1_KF_label,
            Sm90a_coop_gemm_M2_KF_label,
            Sm90a_coop_gemm_M1_KT_label,
            Sm90a_coop_gemm_M2_KT_label,
        ]
    )
)

### Ping-pong GEMM ###

def sz_to_ping_pong_gemm_args(sz):
    # Inner proc takes no K_cluster argument.
    return dict(L=1, M=sz, N=sz, K_split=1)

Sm90a_ping_pong_gemm_label = f"ping-pong GEMM"
plots.append(
    Plot(
        "Sm90a_ping_pong_gemm",
        f"sm_90a {Sm90a_gemm_precision} ping-pong GEMM, L=1, K={ping_pong_K}",
        "M = N",
        Sm90a_gemm_problem_sizes,
        [
            Sm90a_ping_pong_gemm_label,
        ]
    )
)

### Sm80 GEMM ###

def sz_to_Sm80_gemm_args(sz):
    return dict(L=1, M=sz, N=sz, K=sz)

Sm80_f16_gemm_label = f"Sm80 GEMM"
plots.append(
    Plot(
        "Sm80_gemm",
        f"sm_80 f16 GEMM, L=1",
        "M = N = K",
        Sm80_gemm_problem_sizes,
        [
            Sm80_f16_gemm_label,
        ]
    )
)

### Sm90a Attention ###

Sm90a_attn_causalF_label = "non-causal"
Sm90a_attn_causalT_label = "causal"
attn_Batch = 1
attn_KV_Heads = 2
attn_Groups = 2
attn_Hdim = 128

def sz_to_attn_args(sz):
    return dict(Batch=attn_Batch, KV_Heads=attn_KV_Heads, Groups=attn_Groups, SeqLen=sz)

plots.append(
    Plot(
        "Sm90a_attn",
        f"sm_90a bf16 Attention, Hdim={attn_Hdim}, Batch={attn_Batch}, KV_Heads={attn_KV_Heads}, Groups={attn_Groups}",
        "SeqLen",
        Sm90a_attn_SeqLen_sizes,
        [
            Sm90a_attn_causalF_label,
            Sm90a_attn_causalT_label,
        ]
    )
)


def sz_to_args_from_label(label):
    if label == Sm80_f16_gemm_label:
        return sz_to_Sm80_gemm_args
    if label == Sm90a_coop_gemm_M1_KF_label or label == Sm90a_coop_gemm_M2_KF_label:
        return lambda sz: sz_to_coop_gemm_args(sz, False)
    if label == Sm90a_coop_gemm_M1_KT_label or label == Sm90a_coop_gemm_M2_KT_label:
        return lambda sz: sz_to_coop_gemm_args(sz, True)
    if label == Sm90a_ping_pong_gemm_label:
        return sz_to_ping_pong_gemm_args
    if label == Sm90a_attn_causalF_label or label == Sm90a_attn_causalT_label:
        return sz_to_attn_args
    assert 0, f"Unknown label {label!r}"
