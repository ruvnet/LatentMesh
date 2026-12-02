"""Send or receive a single observe-only factual key with the qualified compact codec."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from compact_key import CompactBasis
from prompt_tokens import prompt_key_tokens

HERE = Path(__file__).resolve().parent


def subject_row(tokenizer, role, prompt, subject, occurrence=None):
    if (
        not isinstance(prompt, str)
        or not isinstance(subject, str)
        or not subject.strip()
    ):
        raise ValueError("A prompt and nonempty subject are required")
    offsets = []
    start = prompt.find(subject)
    while start >= 0:
        offsets.append(start)
        start = prompt.find(subject, start + 1)
    if not offsets:
        raise ValueError("Subject does not occur in the prompt")
    if occurrence is None and len(offsets) > 1:
        raise ValueError("Ambiguous subject; provide its 1-based --occurrence")
    choice = 1 if occurrence is None else occurrence
    if not isinstance(choice, int) or not 1 <= choice <= len(offsets):
        raise ValueError("Subject occurrence is outside the prompt")
    info = prompt_key_tokens(tokenizer, prompt, offsets[choice - 1] + len(subject))
    if info is None:
        raise ValueError("The chosen subject does not end at a tokenizer boundary")
    if len(info["ids"]) > tokenizer.model_max_length:
        raise ValueError("Prompt exceeds the local checkpoint's context limit")
    return {role: info}


def load_codec(basis_path):
    evidence = json.loads((HERE / "receipts/compact-steering.json").read_bytes())
    selection_raw = (HERE / "receipts/selection.json").read_bytes()
    selection_sha = hashlib.sha256(selection_raw).hexdigest()
    selection = json.loads(selection_raw)
    if (
        selection_sha != evidence["selection_sha256"]
        or hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()
        != selection["protocol_sha256"]
        or evidence["selected_codec"] != "q4_rank128"
        or not evidence["candidate_results"]["q4_rank128"]["qualified"]
    ):
        raise ValueError("Steering selection differs from the qualified experiment")
    basis = CompactBasis.load(basis_path, selection_sha)
    if basis.sha256 != evidence["basis_sha256"]:
        raise ValueError("Fitted basis differs from the qualified steering tables")
    return basis.codec(128, 4), selection["chosen"]


def frame_io(wire, operation, data):
    p = subprocess.run(
        [Path(wire).resolve(), operation], input=data, capture_output=True
    )
    if p.returncode != 0:
        raise ValueError(
            f"Air {operation} failed, invalid frame or unsupported helper (status {p.returncode})"
        )
    return p.stdout


def encode_frame(donor, codec, tokenizer, wire, prompt, subject, occurrence=None):
    row = subject_row(tokenizer, "donor", prompt, subject, occurrence)
    state = donor.batch([row])[0]
    frame = frame_io(wire, "pack", codec.encode(state))
    if len(frame) != codec.packet_bytes + 16:
        raise ValueError("Unexpected encoded length from Air helper")
    return frame


def read_state(codec, wire, frame):
    if len(frame) != codec.packet_bytes + 16:
        raise ValueError("Unexpected compact steering Air frame size")
    return codec.decode(frame_io(wire, "unpack", frame))


def predict_token(receiver, tokenizer, state, layer, prompt, subject, occurrence=None):
    row = subject_row(tokenizer, "receiver", prompt, subject, occurrence)
    prediction, _ = receiver.run([row], injection=(layer, state[None, :]))
    token_id = int(prediction[0])
    return {
        "token_id": token_id,
        "token": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
    }


def write_frame(path, data):
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main(args):
    from transformers import AutoTokenizer

    if args.threads < 1:
        raise ValueError("Thread count must be positive")
    codec, (donor_layer, receiver_layer) = load_codec(args.basis)
    if args.mode == "encode":
        from perf_donor import KeyOnlyDonor

        donor = KeyOnlyDonor(args.checkpoint, donor_layer, args.threads)
        tokenizer = AutoTokenizer.from_pretrained(
            args.checkpoint, local_files_only=True, use_fast=True
        )
        frame = encode_frame(
            donor,
            codec,
            tokenizer,
            args.wire,
            args.prompt,
            args.subject,
            args.occurrence,
        )
        write_frame(args.packet, frame)
        result = {}
    else:
        from capture import Runner, verify_model

        with args.packet.open("rb") as stream:
            frame = stream.read(codec.packet_bytes + 17)
        state = read_state(codec, args.wire, frame)
        verify_model("receiver", args.checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(
            args.checkpoint, local_files_only=True, use_fast=True
        )
        receiver = Runner("receiver", args.checkpoint, args.threads)
        result = predict_token(
            receiver,
            tokenizer,
            state,
            receiver_layer,
            args.prompt,
            args.subject,
            args.occurrence,
        )
    result.update(
        codec="q4_rank128",
        codec_tag=codec.tag.hex(),
        packet_sha256=hashlib.sha256(frame).hexdigest(),
        application_bytes=codec.packet_bytes,
        air_bytes=len(frame),
        frames=1,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["encode", "decode"])
    for name in ("checkpoint", "basis", "wire", "packet"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--occurrence", type=int)
    p.add_argument("--threads", type=int, default=1)
    try:
        main(p.parse_args())
    except (ValueError, OSError) as exc:
        p.exit(2, f"{exc}\n")
