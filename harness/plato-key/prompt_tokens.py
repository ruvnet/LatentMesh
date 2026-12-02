"""Locate the residual associated with the final character of a subject."""


def prompt_key_tokens(tokenizer, prompt, subject_end):
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    # A token which spans the subject and a later character cannot be patched here.
    positions = [
        i for i, (a, b) in enumerate(encoded.offset_mapping) if a < subject_end == b
    ]
    if not positions:
        return None
    return dict(ids=encoded.input_ids, pos=positions[-1])
