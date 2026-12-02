"""Prepare untouched English factual cloze subjects for the selective recall test.

The Google PAIR T-REx sample provides independent prompts, Wikidata subject IDs
and aliases. Original LAMA links the earlier CounterFact subject labels to IDs.
Both raw inputs and all four historical subject manifests are pinned by digest.
No predictions or prior evaluation labels are consumed by the partitioner.
"""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from transformers import AutoTokenizer

from capture import digest, token_info, verify_model

SOURCE_URL = "https://storage.googleapis.com/tda-resources/2410.17413/public/trex_facts_sample.jsonl"
SOURCE_SHA = "749cfec8ce4d492fff42b7f09b4e39919c5ac8df29eea8b4e24a8c09a07bdd08"
LAMA_URL = "https://dl.fbaipublicfiles.com/LAMA/data.zip"
LAMA_SHA = "70f8e520b9beafc5a05261c022c81d38c0e8a8f3594850872e5349bcdd2caf92"
PRIOR = {
    "train": "fef07de53dad06131ab83f1634a7f059d435d583be0e3b4f049534dbf23f7a6e",
    "validation": "68715789b0f87bd55ca8005ff821bc75b3fbd3fc8e22ae0bf495585a65ce4e3b",
    "test": "cafc66bb1686a8a1eb4fd3e3afde37ca55df620c034e270677cb78f84a897532",
    "reserve": "f03703b32384e1c691a4a9ec5000d07cfbcc6621c13489063a6a3724338a2380",
}
TEST_N = 2048


def normalized(label):
    text = unicodedata.normalize("NFKD", label.casefold())
    return "".join(c for c in text if c.isalnum())


def fixed_order(value):
    return hashlib.sha256(("LatentMesh/selective-recall/v1/" + value).encode()).digest()


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Input hash mismatch: {path}")


def historical(args):
    names = set()
    for split, sha in PRIOR.items():
        path = args.prior / (split + ".json")
        pinned(path, sha)
        names.update(normalized(r["subject"]) for r in json.loads(path.read_bytes()))
    banned_ids, resolved = set(), set()
    with ZipFile(args.lama) as archive:
        for member in archive.namelist():
            if not re.fullmatch(r"data/TREx/P\d+\.jsonl", member):
                continue
            with archive.open(member) as facts:
                for line in facts:
                    fact = json.loads(line)
                    label = normalized(fact["sub_label"])
                    if label in names:
                        banned_ids.add(fact["sub_uri"])
                        resolved.add(label)
    return names, banned_ids, resolved


def entity_id(fact):
    qid = fact["entity0_uri"].rsplit("/", 1)[-1]
    if not re.fullmatch(r"Q\d+", qid):
        raise ValueError(f"Invalid Wikidata ID: {qid}")
    return qid


def eligible(facts, names, banned_ids, tokenizers):
    aliases = defaultdict(set)
    answers = defaultdict(set)
    for fact in facts:
        qid = entity_id(fact)
        aliases[qid].update(
            normalized(s)
            for s in fact["entity0"] + fact["entity0_alias"]
            if normalized(s)
        )
        answers[qid, fact["predicate_uri"]].add(fact["entity1_uri"])
    excluded = banned_ids | {q for q, variants in aliases.items() if variants & names}
    used, used_aliases = set(), set()
    rows = []
    for fact in sorted(facts, key=lambda f: fixed_order("fact/" + f["fact_id"])):
        qid = entity_id(fact)
        if qid in excluded or qid in used or aliases[qid] & used_aliases:
            continue
        if len(answers[qid, fact["predicate_uri"]]) != 1:
            continue
        subject, answer = fact["entity0"][0], fact["entity1"][0]
        prompt = fact["prompt1"]
        if not subject or prompt.count(subject) != 1 or "{" in prompt or "}" in prompt:
            continue
        if not answer or answer != answer.strip():
            continue
        if re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", prompt, re.IGNORECASE):
            continue
        row = dict(
            case=-1 - int(fact["fact_id"]),
            fact_id=fact["fact_id"],
            subject_id=qid,
            subject=subject,
            template=prompt.replace(subject, "{}"),
            answer=answer,
            relation=fact["predicate_uri"].rsplit("/", 1)[-1],
        )
        info = [token_info(t, row) for t in tokenizers]
        if not all(info):
            continue
        row.update(zip(("donor", "receiver"), info))
        rows.append(row)
        used.add(qid)
        used_aliases.update(aliases[qid])
    return sorted(rows, key=lambda r: fixed_order("partition/" + r["subject_id"]))


def prepare(args):
    pinned(args.source, SOURCE_SHA)
    pinned(args.lama, LAMA_SHA)
    names, qids, resolved = historical(args)
    tokenizers = []
    for role in ("donor", "receiver"):
        path = getattr(args, role)
        verify_model(role, path)
        tokenizers.append(AutoTokenizer.from_pretrained(path, local_files_only=True))
    facts = [json.loads(line) for line in args.source.read_bytes().splitlines()]
    rows = eligible(facts, names, qids, tokenizers)
    if len(rows) < TEST_N:
        raise ValueError(f"Found {len(rows)} eligible rows, need {TEST_N}")
    args.work.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        source=SOURCE_URL,
        source_sha256=SOURCE_SHA,
        identity_source=LAMA_URL,
        identity_sha256=LAMA_SHA,
        prior_sha256=PRIOR,
        historical_normalized_names=len(names),
        resolved_historical_names=len(resolved),
        excluded_historical_qids=len(qids),
        eligible=len(rows),
        partitions={},
    )
    for split, selected in [("test", rows[:TEST_N]), ("development", rows[TEST_N:])]:
        path = args.work / (split + ".json")
        path.write_text(json.dumps(selected, ensure_ascii=True, sort_keys=True) + "\n")
        receipt["partitions"][split] = dict(
            n=len(selected),
            sha256=digest(path),
            relations=dict(sorted(Counter(r["relation"] for r in selected).items())),
        )
    (args.work / "fresh-manifest.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "lama", "prior", "donor", "receiver", "work"):
        p.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(prepare(p.parse_args()), sort_keys=True))
