# GLM-CSA verify on Ascend 950

Set the graph preset before startup and restart after changing it.

```bash
export SGLANG_GLM_CSA_GRAPH_OPT=1
```

This enables shared P128 tables and bounds, short verify graphs, eligible
output masking and Triton Indexer Q fusion. The short graph skips scoring
only when every request fits, including the verification window. Both
compressors still update their caches. Preset 0 (default) leaves optional
fusions off. Preset 2 also enables experimental streaming MQA and TopK.

## Indexer

To select a fused Q projection directly, set just one variable.

```bash
export SGLANG_GLM_CSA_INDEX_Q_IMPL=tilelang
```

Use `tilelang`, `triton` or `off`. An explicit choice takes priority over
the preset and the legacy `SGLANG_GLM_CSA_FUSE_INDEX_Q` flag. The ranked
B16 Q6 path requires BF16 ND weights and K divisible by 128. A TileLang
build failure falls back to Triton. Device launch errors propagate.

The D128 head projection is separately opt-in with
`SGLANG_GLM_CSA_FUSE_D128_WEIGHTS=1`. If diagnosing an AI Core error,
disable this projection first. To isolate Q6 scoring, use the regular
paged scorer with `SGLANG_GLM_CSA_MQA_COMPUTEBOUND=0` and preset 1.

## NEXTN

Preset 1 also enables eligible fixed-width draft metadata, LM head input
fusion and fixed-row gathering. The single-chain proposal skips tree
selection for top-k 1 when the parent buffers fit. The existing
`SGLANG_NPU_ENABLE_MEGA_GATE=1` switch covers eligible draft extend batches.
