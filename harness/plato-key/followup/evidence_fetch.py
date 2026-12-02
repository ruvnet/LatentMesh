"""Resolve native disagreement subjects to DBpedia and extract English Wikipedia leads from a bulk snapshot."""

import argparse
import hashlib
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import gzip
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

SNAPSHOT = "https://huggingface.co/datasets/laion/Wikipedia-Abstract/resolve/181a86de362defd5d5dd2a68dad8fbab5dd5a30c/data/English-00000-of-00001.parquet"
SNAPSHOT_SHA = "a37d9f9c6d9a38b034f574ae13321c56f60b1a3d8e0c33bf7878894285bea807"
PREFIX = "http://dbpedia.org/resource/"


def resolve(ids):
    if any(not re.fullmatch(r"Q[0-9]+", x) for x in ids):
        raise ValueError("Invalid entity ID")
    values = " ".join("<http://www.wikidata.org/entity/" + s + ">" for s in ids)
    q = f"SELECT ?s ?id WHERE {{ VALUES ?id {{ {values} }} ?s <http://www.w3.org/2002/07/owl#sameAs> ?id . FILTER(strstarts(str(?s),'{PREFIX}')) }}"
    url = "https://dbpedia.org/sparql?" + urllib.parse.urlencode(
        dict(query=q, format="application/sparql-results+json")
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                result = json.load(response)["results"]["bindings"]
            return [
                (r["id"]["value"].rsplit("/", 1)[-1], r["s"]["value"]) for r in result
            ]
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def main(args):
    rows = json.loads(gzip.decompress(args.outcomes.read_bytes()))
    cases = {r["case"] for r in rows if r["donor"] != r["receiver"]}
    selected = [r for r in json.loads(args.manifest.read_bytes()) if r["case"] in cases]
    if len(selected) != len(cases) or len(cases) != args.expected_disagreements:
        raise ValueError("Unexpected disagreement cohort")
    ids = sorted(r["subject_id"] for r in selected)
    if args.identities.exists():
        bindings = json.loads(args.identities.read_bytes())
    else:
        bindings = []
        for start in range(0, len(ids), 40):
            bindings.extend(resolve(ids[start : start + 40]))
        args.identities.write_text(json.dumps(sorted(bindings)))
    with args.snapshot.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SNAPSHOT_SHA:
            raise ValueError("Wikipedia snapshot hash mismatch")

    def title(uri):
        return urllib.parse.unquote(uri[len(PREFIX) :]).replace("_", " ")

    mapped = {
        title(uri): qid
        for qid, uri in bindings
        if qid in ids and uri.startswith(PREFIX)
    }
    # Ambiguous title bindings cannot establish entity identity.
    for name in list(mapped):
        if (
            len(
                {
                    qid
                    for qid, uri in bindings
                    if uri.startswith(PREFIX) and title(uri) == name
                }
            )
            != 1
        ):
            del mapped[name]
    variants = {
        v: k for k in mapped for v in (k, k.replace(" ", "_"), "Wikipedia: " + k)
    }
    wanted = pa.array(list(variants))
    leads = {}
    for batch in pq.ParquetFile(args.snapshot).iter_batches(
        batch_size=8192, columns=["Title", "URL", "Abstract"]
    ):
        mask = pc.is_in(batch.column(0), value_set=wanted)
        for row in batch.filter(mask).to_pylist():
            name = variants[row["Title"]]
            url = row["URL"]
            if (
                urllib.parse.unquote(urllib.parse.urlparse(url).path)
                .removeprefix("/wiki/")
                .replace("_", " ")
                != name
            ):
                continue
            if row["Abstract"]:
                leads.setdefault(mapped[name], []).append((url, row["Abstract"]))
    docs = [
        dict(
            case=r["case"],
            subject=r["subject"],
            qid=r["subject_id"],
            documents=sorted(leads.get(r["subject_id"], [])),
        )
        for r in selected
    ]
    args.output.write_text(json.dumps(docs, ensure_ascii=False))
    print(
        "Matched abstract subjects",
        sum(bool(r["documents"]) for r in docs),
        "/",
        len(selected),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["manifest", "outcomes", "snapshot", "identities", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--expected-disagreements", type=int, default=439)
    main(p.parse_args())
