"""Extract non-mixer metadata from the verified pinned Safetensors header.

Usage: python tests/fixtures/generate_block_header.py /path/to/header-with-length-prefix
"""

import hashlib
import json
from pathlib import Path
import sys

data = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(data).hexdigest() != (
    "81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5"
):
    raise SystemExit("unexpected source header digest")
header = json.loads(data[8:])
selected = {}
for name, entry in header.items():
    parts = name.split(".")
    layer_tensor = (
        len(parts) >= 4
        and parts[:2] == ["model", "layers"]
        and parts[2].isdigit()
        and parts[3] != "mixer"
    )
    if layer_tensor or name in ("model.embedding.weight", "lm_head.weight"):
        selected[name] = {"dtype": entry["dtype"], "shape": entry["shape"]}
destination = Path(__file__).with_name("olala-block-header.json")
entries = (
    f"  {json.dumps(name)}: {json.dumps(selected[name], sort_keys=True)}"
    for name in sorted(selected)
)
destination.write_text("{\n" + ",\n".join(entries) + "\n}\n", encoding="utf-8")
print(f"Wrote {len(selected)} tensor descriptions to {destination}")
