"""Typed generated-action rejection; transport and input failures stay separate."""
class PolicyActionError(ValueError):
    policy_failure = True


def generated_action_error(error):
    """Classify decoder-output validation only; observation/CUDA errors are excluded."""
    if not isinstance(error,dict) or error.get('phase')!='action_decoder' or error.get('error_type')!='ValueError':
        return False
    return any(error.get('message','').startswith(prefix) for prefix in (
        'invalid action glyph:', 'Expected finite dual-arm EEF', 'EEF quaternion must be nonzero',
        'Decoded action keyframes disagree with the requested control horizon'))
