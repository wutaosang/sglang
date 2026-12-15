"""GLM-CSA (g123) model entry.

The KDA, MoE, mHC and vision parts are inherited from the GLM-5.3-Flash model;
the full-attention layers are replaced with the basic CSA implementation in
``glm_csa_attention``.

GLM-5.5 also inherits GLM-5.3-Flash's CP-TP group sharing: under prefill CP the
runner shards embeddings and positions through
``Glm5NextForConditionalGeneration.prepare_cp_inputs``, the KDA layers keep
their heads on the TP group and reorder their rows, and the layer boundaries
gather for MoE. The CSA full-attention layers need no rule of their own: built
on the attention-TP group, which CP-TP group sharing makes one rank wide, each
holds every head, owes no attention-TP sum, and stays on this rank's CP shard
for the FFN's entry to gather. Because this model does not run the MLA backend,
``is_mla_cp_enabled`` says no for it even under an interleave CP, so
``layer_boundary/layout.py`` admits the CP-sharded rows by asking whether the
configured model is GLM-CSA (``cp_shards_attn_tp_group``).
"""

from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration


class GlmCsaForConditionalGeneration(Glm5NextForConditionalGeneration):
    pass


EntryClass = [GlmCsaForConditionalGeneration]
