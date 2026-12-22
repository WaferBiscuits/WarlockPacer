import sys

import torch
from safetensors.torch import save_file


def main():
    checkpoint = sys.argv[1]
    target = sys.argv[2]
    manifest = torch.load(checkpoint, weights_only=True, map_location="cpu")
    merged = {
        f"mortal.{key}": value.contiguous() for key, value in manifest["mortal"].items()
    }
    merged.update(
        {f"dqn.{key}": value.contiguous() for key, value in manifest["current_dqn"].items()}
    )
    save_file(merged, target, metadata={"format": "mortal-582500-v4"})
    print(f"saved {target}")


if __name__ == "__main__":
    main()
