# Sporkbench

Compiles your Exo-GPU kernels and compares them to cublas.
We require the `ninja` build tool (Ubuntu package `ninja-build`), `exocc`, and `nvcc` 12.3+.

TEMPORARY: we require `cutlass` cloned as a directory next to `sporkbench` (this directory); we should make this optional later.

**Compile Exo:** `./sporkbench.py [source directory] [upload script]` (e.g. `examples/Sm90a_gemm` `kennel_dfs`)

**Run CUDA:** `[source directory]/bin/sporkbench/run_sporkbench [data.json]`

**Plot Data:** `./plot_sporkbench.py [data.json] [outdir]`

For `Sm90a`, the middle step needs to be run remotely on `dogo` (or whatever machine that has H100s).
So currently I don't automate running the full pipeline.

You can specify the compilers with environment variables `EXO_NVCC`, `EXO_CXX`, `EXO_NINJA`.

The environment variable `EXO_KITTENS` must be the `include/` directory of [ThunderKittens](https://github.com/HazyResearch/ThunderKittens)

TODO: generate wrappers for nvbench, instead of our own test harness.


# Exo Compilation

`./sporkbench.py` scans `[source directory]`  recursively for Exo sources matching `exocc_*.py`; these are compiled and linked as CUDA kernels in the `[source directory]/bin/sporkbench/` directory.
These files must start with one of

* `exocc_Sm80_`: run on all supported Exo-GPU architectures

* `exocc_Sm90a_`: run on Hopper only

* `exocc_Sm100a_`: [TODO] Run on Blackwell only

Known issue: CPU-only Exo is not supported and will crash the build script.

Each `exocc_*.py` file must have an accompanying `exocc_*.py.json` file describing the kernels to test.
These JSON files must contain a list of objects (`dict`) of the format:

    {
        "algorithm": str  # "gemm", "gemv", or "attn_fwd"
        "proc": str  # Name of Exo proc
        "args": List[str]  # Names of Exo proc arguments (not including implicit ctxt)
        "A_major": str  # gemm only, "row" or "col"; gemv always has A row-major
        "B_major": str  # gemm only, "row" or "col"
        "C_major": str  # gemm only, "row" or "col"
        f"{arg}_max": int  # (optional) maximum supported value for {arg} (e.g. K_max)
        f"{arg}_min": int  # (optional) minimum supported value for {arg} (e.g. K_min), gemm only
        f"{arg}_divisor": int  # (optional) this must divide {arg} (e.g. K_divisor)
        "A_type": str  # "f16" or "f32", gemm only
        "B_type": str  # "f16" or "f32", gemm only
        "C_type": str  # "f16" or "f32", gemm only
        "L_type": str  # lse type, attn only (TODO document)
        "T_type": str  # tensor type, attn only (TODO document)
        "Hdim": int  # Head dimension, attn only
        "causal": bool  # attn only
        "test_correctness_only": bool, default false. Reports 0 TFLOPS if true.
    }

For `gemv`, the args must be some permutation of `["M", "K", "A", "x", "y"]`

For `gemm`, the args mut be some permutation of `["M", "N", "K", "A", "B", "C"]`, and optionally,

* `L` (batch size); if not included, `L_max=1` implicitly. `L` is always the outer (leftmost) dimension.

* `K_split` and `K_cluster` may replace `K`, in which case `K = K_split * K_cluster`.
  This indicates explicit support for split-K.
  `K_split` is the number of Exo tasks (Hopper clusters or pre-Hopper CTAs) cooperating on the K dimension.

For `attn_fwd`, the args must be some permutation of `["Batch", "KV_Heads", "Groups", "SeqLen", "O", "lse", "Q", "K", "V"]`

* The number of heads for `Q` (query) and `O` (output) is `KV_Heads * Groups`.
  Head `n` of the query/output is associated with head `floor(n / Groups)` of key/value.

You may write these `.py.json` files manually, or have the Python file generate them automatically.
For the latter choice, you may use the following code snippet:

    cases = [] : List[Dict]

    # ... generate Exo kernels and append dicts (JSON objects) to cases.

    import json
    json.dump(cases, open(__file__ + ".json", "w"))

Known issues: the build script doesn't understand the hidden dependency of the JSON file. Thus, we A. force a rebuild of the C++ file genereted from the JSON each time and B. if the JSON file is deleted, it will not be re-generated unless the original Python file is edited.


# Plot Data


The `run_sporkbench` output JSON file contains a list of plot objects.
Each plot object corresponds to a C++ `GemmPlotInput`, `GemvPlotInput`, or `AttnFwdPlotInput` object (TODO: the list of these is hard-wired in C++), and contains

    {
        "name": str  # Used for file name
        "title": str
        "x_axis":  str  # Name of a size parameter, e.g. M, K, SeqLen
        "gpu": GpuData  # GPU the samples were taken on (same in every plot object)
        "samples": List[SampleData]
    }

where the `GpuData` object (from `cudaGetDeviceProperties` / `cudaDeviceGetAttribute` for device 0) contains

    {
        "name": str  # e.g. "NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3" (SXM5), "NVIDIA H100 NVL"
        "uuid": str  # Same format as nvidia-smi, e.g. "GPU-fb612e04-..."
        "pci_bus_id": str  # e.g. "0000:01:00.0"
        "cc_major": int  # Compute capability
        "cc_minor": int
        "sm_count": int  # e.g. H100 PCIe: 114; H100 SXM5: 132
        "max_sm_clock_khz": int
        "max_memory_clock_khz": int
        "memory_bus_width_bits": int
        "global_memory_bytes": int
        "l2_cache_bytes": int
        "max_smem_per_block_optin_bytes": int
        "cuda_driver_version": int  # e.g. 12030 for CUDA 12.3
        "cuda_runtime_version": int
    }

To tell H100 variants apart, use `name` (the PCIe and SXM5 parts report different names) and `sm_count` (114 vs 132); the clocks also differ.
Power limits (350 W PCIe vs 700 W SXM5) are not recorded, since that would require NVML.
`plot_sporkbench.py` matches this against `known_gpus` (with the datasheet source of its peak TFLOPS) for the "% of peak" axis.

and each `SampleData` object contains

    # GEMM
    {
        "L": int
        "M": int
        "N": int
        "K": int
        "kernels": List[KernelData]
    }
    # GEMV
    {
        "M": int
        "K": int
        "kernels": List[KernelData]
    }
    # AttnFwd (TODO check this works)
    {
        "Batch": int
        "KV_Heads": int
        "Groups": int
        "Hdim": int
        "SeqLen": int
        "kernels": List[KernelData]
    }

and each `KernelData` object contains

    {
        "proc": str
        "K_split": int  # Passed as K_split arg; 1 if K_split not supported
        "supports_split_k": bool
        "is_builtin": bool  # False iff user (build input directory) provided this kernel
        "flops_samples": List[float]
        "flops_iqr": float  # As defined by benchmark methodology (below)
    }

Multiple `KernelData` objects per `SampleData` may be defined for GEMM kernels that support split-k.


# Benchmark Methodology

After the warmup rounds (in which we additionally test output correctness), we do 100 rounds of timed testing.
In each round, we run all kernels (cublas and Exo) in a shuffled order.
This is to prevent systematic error from kernels running earlier having an advantage (lower temperature GPU).
Each sample is taken by

* Memsetting a separate section of memory in an attempt to dirty the L2 cache.

* Recording a CUDA event

* Running the tested kernel

* Recording a second CUDA event, and recording the device-side elapsed between the two events; translate this to FLOPS.

If we assume that the time taken by the device for the memset is considerably longer than the CPU time needed to record the command, then latency caused by the time taken by the CPU to record GPU commands should be minimal.
For each kernel, we sort the samples and plot the performance (in FLOPS) as the mean of the middle 50 samples (IQR).
For Exo, we plot the performance of the best-performing kernel for the problem size (issue: could this give an unfair advantage, with random noise giving Exo more ``chances'' to get lucky?).
The samples from the full 100 runs are still reported in the output JSON.

FLOP counts (1 multiply-add = 2 FLOPs; only tensor FLOPs are counted):

* GEMM: `2 L M N K`. GEMV: `2 M K`.

* Attention forward (attention core, `Q K^T` and `P V`), per batch, with `n = SeqLen` and `d = (query heads) * Hdim`: `4 n^2 d` non-causal; `2 n^2 d` causal, counting only the unmasked half of the score matrix.
  Runs of sporkbench up to `9e32b9f` also counted causal attention as `4 n^2 d` (twice as many FLOPs).


# External Software Used

[cuBLAS](https://developer.nvidia.com/cublas)

[CUTLASS](https://github.com/NVIDIA/cutlass)

[ThunderKittens](https://github.com/HazyResearch/ThunderKittens)
