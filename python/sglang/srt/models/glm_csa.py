"""GLM-CSA (g123) model entry.

The KDA, MoE, mHC and vision parts are inherited from the GLM-5.3-Flash model;
the full-attention layers are replaced with the basic CSA implementation in
``glm_csa_attention``.
"""

from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration


class GlmCsaForConditionalGeneration(Glm5NextForConditionalGeneration):
    pass


EntryClass = [GlmCsaForConditionalGeneration]
