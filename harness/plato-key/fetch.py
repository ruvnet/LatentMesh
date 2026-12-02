"""Fetch only the public revisions and files pinned by the experiment protocol."""

import argparse
import json
from pathlib import Path
import shutil
import urllib.request

from huggingface_hub import snapshot_download

from capture import PROTOCOL, digest, verify_model


def main(root):
    root.mkdir(parents=True, exist_ok=True)
    target = root / "counterfact.json"
    if not target.exists() or digest(target) != PROTOCOL["dataset_sha256"]:
        with urllib.request.urlopen(PROTOCOL["dataset_url"], timeout=180) as src:
            tmp = target.with_suffix(".part")
            with tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            if digest(tmp) != PROTOCOL["dataset_sha256"]:
                raise ValueError("Dataset hash mismatch")
            tmp.replace(target)
    for role, model in PROTOCOL["models"].items():
        path = root / role
        snapshot_download(
            model["id"],
            revision=model["revision"],
            local_dir=path,
            allow_patterns=list(model["files"]),
        )
        verify_model(role, path)
    print(json.dumps({"inputs": str(root.resolve()), "verified": True}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    main(p.parse_args().directory)
