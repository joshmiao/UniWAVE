"""Partition independent environment calls without changing their inference ABI."""


def model_microbatch_class(model_class, cap=None):
    """Wrap the complete original batch call, including Memory VAE and RNG replies.

    The caller supplies an authenticated configuration. There is no OOM handler,
    adaptive retry, model parameter change, or simulator concurrency change here.
    """
    if cap is None:
        return model_class
    if type(cap) is not int or cap < 1:
        raise ValueError('model_microbatch_cap must be None or a positive integer')

    class MicrobatchedModel(model_class):
        def get_action_batch(self, env_idx_list):
            indices = list(env_idx_list)
            # Validate the whole request before any member can advance its RNG.
            if (not indices or any(type(i) is not int or i < 0 for i in indices)
                    or len(set(indices)) != len(indices)
                    or not set(indices) <= self._batch_identities.keys()):
                raise ValueError('Distinct reset environment indices required')
            result = []
            for start in range(0, len(indices), cap):
                chunk = indices[start:start + cap]
                try:
                    replies = super().get_action_batch(chunk)
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception(
                        'Model microbatch failed cap=%d chunk_start=%d chunk_size=%d requested_model_batch=%d',
                        cap, start, len(chunk), len(indices))
                    raise
                if not isinstance(replies, list) or len(replies) != len(chunk):
                    raise ValueError('Original batch call returned mismatched replies')
                result.extend(replies)
            self.model_microbatch_last_call = dict(
                requested_model_batch=len(indices), model_microbatch_cap=cap,
                effective_model_batches=[min(cap, len(indices)-start)
                                         for start in range(0, len(indices), cap)])
            return result

    return MicrobatchedModel
