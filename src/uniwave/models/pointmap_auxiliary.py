"""Point Map flow plus the existing bounded action auxiliary objective."""
from uniwave.models.auxiliary import DecoderAuxUniWAVE
from uniwave.models.pointmap_model import PointMapUniWAVE
from uniwave.models.pointmap_sequence import deinterleave_pointmap


class PointMapDecoderAuxUniWAVE(PointMapUniWAVE):
    supports_decoder_auxiliary = True
    auxiliary_stages = {"acwm", "idm", "joint"}
    _initialize_auxiliary = DecoderAuxUniWAVE._initialize_auxiliary
    _configure_decoders = DecoderAuxUniWAVE._configure_decoders
    def _auxiliary_contract(self):
        contract = DecoderAuxUniWAVE._auxiliary_contract(self)
        contract["active_stages"] = ["idm", "joint"]
        return contract

    _select_aux_indices = DecoderAuxUniWAVE._select_aux_indices
    _auxiliary_loss = DecoderAuxUniWAVE._auxiliary_loss

    def __init__(self, *args, aux_decoder_mode="joint", aux_max_samples_per_rank=2,
                 aux_decode_batch_size=1, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.enable_pointmap:
            raise ValueError("Point Map auxiliary model requires enable_pointmap=true")
        self._initialize_auxiliary(aux_decoder_mode, aux_max_samples_per_rank, aux_decode_batch_size)

    def _action_stream(self, value):
        return deinterleave_pointmap(value)[1]

    def _configure_decoders(self):
        DecoderAuxUniWAVE._configure_decoders(self)
        if self.stage == "acwm":
            self.action_decoder.requires_grad_(False)

    def configure_trainable_modules(self, trainable_scope="dit"):
        DecoderAuxUniWAVE.configure_trainable_modules(self, trainable_scope)

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        self.action_decoder.eval()
        if self.text_encoder is not None:
            self.text_encoder.eval()
        return self

    def _add_decoder_auxiliary(self, total, metrics, **values):
        if self.stage != "acwm" and self.decoder_loss_weight:
            self._configure_decoders()
            auxiliary, extra = self._auxiliary_loss(**values)
            total = total + self.decoder_loss_weight * auxiliary
            metrics.update(extra)
        return total, metrics
