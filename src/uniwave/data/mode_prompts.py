"""Exact language contracts shared by Policy, ACWM and IDM."""
from pathlib import Path
import hashlib
import io
import json
from collections.abc import Mapping
import torch
from uniwave.data.robodojo.dataset import PROMPT
from uniwave.models.sequence import canonical_stage

SCHEMA = "uniwave-mixed-mode-prompts-v1"
GENERIC_PROMPTS = {
    "acwm": "Generate future RGB observations conditioned on the current RGB observation, current robot state, and the given future robot actions.",
    "idm": "Recover the robot actions from the observed RGB video, conditioned on the current robot state.",
}


def prompt_contract():
    return {"schema": SCHEMA, "policy_template": PROMPT,
            "generic_prompts": dict(GENERIC_PROMPTS), "context_len": 128,
            "context_dtype": "bfloat16", "mask_dtype": "bool"}


def validate_contract(value):
    if value != prompt_contract():
        raise ValueError("Mode prompt contract differs from the exact strings/template")
    return prompt_contract()


def canonical_prompt(mode, task):
    mode = canonical_stage(mode)
    return PROMPT.format(task=task) if mode in ("joint", "world") else GENERIC_PROMPTS[mode]


def _read_json_pin(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Mode text manifest SHA differs: {path}")
    return json.loads(raw)


def cache_identity(config):
    required = {"directory", "manifest_sha256", "policy_encoder_identity", "policy_encoder_identity_sha256"}
    if not isinstance(config, Mapping) or set(config) != required:
        raise ValueError("Explicit generic and original Policy text cache bindings are required")
    return {"generic_manifest_sha256": config["manifest_sha256"],
            "policy_encoder_identity_sha256": config["policy_encoder_identity_sha256"]}



def read_policy_encoder_identity(config):
    cache_identity(config)
    policy = _read_json_pin(config["policy_encoder_identity"], config["policy_encoder_identity_sha256"])
    if (policy.get("schema") != "uniwave-policy-text-encoder-identity-v1"
            or policy.get("complete") is not True or policy.get("context_len") != 128
            or policy.get("native_prompt") != PROMPT or "prompts" in policy.get("encoder_contract", {})
            or not policy.get("source_policy_manifest", {}).get("path")
            or len(policy.get("source_policy_manifest", {}).get("sha256", "")) != 64):
        raise ValueError("Invalid original Policy encoder identity receipt")
    return policy


def publish_policy_encoder_identity(manifest_path, output):
    """One explicit CPU preparation read; model ranks never parse the large manifest."""
    from uniwave.data.latent_cache import publish_json
    path = Path(manifest_path).resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if (manifest.get("schema") != "uniwave-v2-text-v2" or manifest.get("complete") is not True
            or manifest.get("context_len") != 128 or manifest.get("native_prompt") != PROMPT):
        raise ValueError("Original Policy manifest must be complete and use the original template/length")
    receipt = {"schema": "uniwave-policy-text-encoder-identity-v1",
               "source_policy_manifest": {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()},
               "complete": True, "context_len": 128, "native_prompt": PROMPT,
               "encoder_contract": {k: v for k, v in manifest["contract"].items() if k != "prompts"}}
    output = Path(output)
    if output.exists():
        if json.loads(output.read_text()) != receipt:
            raise ValueError("Refusing to replace a different Policy encoder identity")
        return receipt
    publish_json(output, receipt)
    return receipt


def load_generic_contexts(config):
    cache_identity(config)
    root = Path(config["directory"]).resolve()
    manifest = _read_json_pin(root / "manifest.json", config["manifest_sha256"])
    policy = read_policy_encoder_identity(config)
    if (manifest.get("schema") != "uniwave-v2-text-v2" or manifest.get("complete") is not True
            or manifest.get("context_len") != 128 or manifest.get("native_prompt") != PROMPT):
        raise ValueError("Incomplete or foreign generic T5 cache")
    if manifest.get("mode_prompt_contract") != prompt_contract():
        raise ValueError("Generic T5 manifest lacks the exact mode prompt contract")
    generic_encoder = {k: v for k, v in manifest["contract"].items() if k != "prompts"}
    policy_encoder = policy["encoder_contract"]
    if generic_encoder != policy_encoder:
        raise ValueError("Generic T5 encoder/tokenizer/length/dtype differs from original Policy cache")
    entries = manifest["entries"]
    if len(entries) != 2 or {x["prompt"] for x in entries} != set(GENERIC_PROMPTS.values()):
        raise ValueError("Generic cache must contain exactly the two raw ACWM/IDM prompts")
    result = {}
    for mode, prompt in GENERIC_PROMPTS.items():
        entry = next(x for x in entries if x["prompt"] == prompt)
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Generic T5 payload escapes its bound cache")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Generic T5 payload SHA differs")
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        context, mask = payload["context"], payload["mask"]
        if (context.shape != (128, 4096) or context.dtype != torch.bfloat16
                or mask.shape != (128,) or mask.dtype != torch.bool
                or not torch.isfinite(context).all()):
            raise ValueError("Invalid generic BF16 context/bool mask")
        result[mode] = (context, mask)
    return result


def context_pair(contexts, mode, batch_size):
    mode = canonical_stage(mode)
    if mode not in GENERIC_PROMPTS or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Generic context requires ACWM/IDM and a positive batch size")
    context, mask = contexts[mode]
    return context.unsqueeze(0).expand(batch_size, -1, -1), mask.unsqueeze(0).expand(batch_size, -1)
