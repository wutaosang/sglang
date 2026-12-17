"""GLM-CSA (g123) model entry.

The KDA, MoE, mHC and vision parts are inherited from the GLM-5.3-Flash model;
the full-attention layers are replaced with the basic CSA implementation in
``glm_csa_attention``.
"""

from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration


class GlmCsaForConditionalGeneration(Glm5NextForConditionalGeneration):
    def post_load_weights(self, is_nextn: bool = False, weight_names=None):
        super().post_load_weights(is_nextn=is_nextn, weight_names=weight_names)
        # Pack wq_b to the kernel's NZ layout once the checkpoint is in place,
        # then (optionally) drop the original to hand that HBM to the KV cache.
        from sglang.srt.models.glm_csa_q_prolog_ops import (
            prepare_q_prolog_weights,
        )

        prepare_q_prolog_weights(self)


EntryClass = [GlmCsaForConditionalGeneration]
