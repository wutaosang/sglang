"""GLM-CSA (g123) model entry.

The KDA, MoE, mHC and vision parts are inherited from the GLM-5.3-Flash model;
the full-attention layers are replaced with the basic CSA implementation in
``glm_csa_attention``.
"""

from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration


class GlmCsaForConditionalGeneration(Glm5NextForConditionalGeneration):
    def post_quant_load_weights(self):
        # post_load_weights is bypassed on the normal loader path (load_weights
        # calls the DeepSeek mixin directly), and the quant methods only finish
        # repacking weights in DefaultModelLoader.postprocess_weights. The
        # loader calls this hook right after that step, before the KV cache is
        # sized, so freeing wq_b here turns it into KV capacity.
        from sglang.srt.models.glm_csa_q_prolog_ops import (
            prepare_q_prolog_weights,
        )

        prepare_q_prolog_weights(self)


EntryClass = [GlmCsaForConditionalGeneration]
