"""Build one training bank from local native files named in SOURCES.md."""
from pathlib import Path
import argparse

from .grid import parts, grid
from .native import extract_dry, sample_labels
from .packets import check, npz, write


def build_bank(root, source):
    rows = [r for r in parts() if r["role"] == "fit" and grid(r["rock"])["id"] == source]
    check(source in ("BC", "WF") and len(rows) == (1 if source == "BC" else 2), "Fit split")
    out = Path(root) / "fit" / source
    out.mkdir(exist_ok=False, parents=True)
    for row in rows:
        name = row["key"]
        ids = sample_labels(row, range(len(row["z"])))
        dry = extract_dry(row)
        check(ids.shape == dry.shape and dry.dtype.name == "float16", name)
        for key, data in (("ids", ids), ("dry", dry)):
            file = out / (name + "_" + key + ".npz")
            row[key] = [file.name, npz(file, **{key: data})]
    write(out / "index.json", dict(role="fit", specimen=source, records=rows))
    print(f"Saved {len(rows)} training volume(s) to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", required=True, choices=["BC", "WF"])
    options = parser.parse_args()
    build_bank(options.root, options.source)
