"""Fail fast if the runtime does not match the pinned environment; print provenance."""
import json

from common.runtime import provenance


def main():
    info = provenance()
    print(json.dumps(info, indent=2))
    assert info["packages"]["transformers"] == "4.57.1", info["packages"]
    assert info["packages"]["huggingface_hub"] == "0.36.2", info["packages"]


if __name__ == "__main__":
    main()
