"""Fail before launching if another checkout shadows this adapter/protocol."""
from pathlib import Path
import importlib
import importlib.util
import os
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    for name in ("XPolicyLab", "XPolicyLab.policy.UniWAVE.model", "XPolicyLab.utils.process_data", "client_server.ws.model_server"):
        module = importlib.import_module(name)
        origin = Path(module.__file__).resolve()
        if not origin.is_relative_to(root):
            raise RuntimeError(f"{name} resolves outside selected checkout: {origin}")
        print(f"{name}: {origin}")
    if "--uniwave" in sys.argv:
        spec = importlib.util.find_spec("uniwave")
        if spec is None or spec.origin is None:
            raise RuntimeError("Install the public UniWAVE package into this policy environment")
        origin = Path(spec.origin).resolve()
        if os.environ.get("UNIWAVE_ROOT") and not origin.is_relative_to(Path(os.environ["UNIWAVE_ROOT"]).expanduser().resolve()):
            raise RuntimeError(f"uniwave resolves outside UNIWAVE_ROOT: {origin}")
        print(f"uniwave: {origin}")


if __name__ == "__main__":
    main()
