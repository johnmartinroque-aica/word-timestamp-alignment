"""Write word-level timestamps for every sentence MP3 to a JSON file.

The transcript comes from each filename (the-red-light-is-on.mp3), so the audio
is force-aligned to known text with a CTC model instead of being transcribed.
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

SAMPLE_RATE = 16000
MODEL_NAME = "facebook/wav2vec2-base-960h"
# Spellings that can't be recovered from a lowercase, hyphenated filename.
WORD_FIXES = {"i": "I", "ships": "ship's", "sunday": "Sunday"}


def words_from_stem(stem):
    words = [WORD_FIXES.get(word, word) for word in stem.split("-")]
    words[0] = words[0][0].upper() + words[0][1:]
    return words


def viterbi(log_probs, tokens, blank):
    """Return the (first, last) frame of each token on the best CTC path."""
    n_frames, n_tokens = log_probs.shape[0], len(tokens)
    scores = np.full((n_frames + 1, n_tokens + 1), -np.inf)
    scores[0, 0] = 0.0
    for t in range(n_frames):
        frame = log_probs[t]
        scores[t + 1, 0] = scores[t, 0] + frame[blank]
        for j in range(1, n_tokens + 1):
            stay = scores[t, j] + max(frame[blank], frame[tokens[j - 1]])
            advance = scores[t, j - 1] + frame[tokens[j - 1]]
            scores[t + 1, j] = max(stay, advance)

    spans = [None] * n_tokens
    j = n_tokens
    for t in range(n_frames - 1, -1, -1):
        if j == 0:
            break
        frame = log_probs[t]
        token = tokens[j - 1]
        advance = scores[t, j - 1] + frame[token]
        if advance >= scores[t, j] + max(frame[blank], frame[token]):
            spans[j - 1] = (t, spans[j - 1][1] if spans[j - 1] else t)
            j -= 1
        elif frame[token] >= frame[blank] and spans[j - 1] is None:
            spans[j - 1] = (t, t)
    return spans


def load_model():
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME).eval()
    return model, processor


def align(model, processor, path):
    words = words_from_stem(path.stem)
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        logits = model(inputs.input_values).logits[0]
    log_probs = logits.log_softmax(dim=-1).numpy()

    vocab = processor.tokenizer.get_vocab()
    # The model emits "|" where the audio moves on to the next word, so those
    # frames mark word boundaries more reliably than the letters, which peak late.
    tokens, separators = [], []
    for index, word in enumerate(words):
        if index:
            separators.append(len(tokens))
            tokens.append(vocab["|"])
        tokens.extend(vocab[char] for char in word.upper())
    separators.append(len(tokens))
    tokens.append(vocab["|"])

    spans = viterbi(log_probs, tokens, processor.tokenizer.pad_token_id)
    seconds_per_frame = len(audio) / SAMPLE_RATE / log_probs.shape[0]
    boundaries = [spans[0][0]] + [spans[i][0] for i in separators[:-1]]
    boundaries.append(spans[separators[-1]][1] + 1)
    return [
        {
            "word": word,
            "start": round(boundaries[index] * seconds_per_frame, 2),
            "end": round(boundaries[index + 1] * seconds_per_frame, 2),
        }
        for index, word in enumerate(words)
    ]


def format_json(results):
    """Format as indented JSON with one word object per line."""
    sentences = []
    for stem, words in results.items():
        rows = ",\n".join(
            "    " + json.dumps(word).replace("{", "{ ").replace("}", " }")
            for word in words
        )
        sentences.append(f"  {json.dumps(stem)}: [\n{rows}\n  ]")
    return "{\n" + ",\n".join(sentences) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sentences"))
    parser.add_argument("--output", type=Path, default=None)
    manifest = parser.add_argument_group(
        "manifest mode", "align the clips listed in an ATLAS audio manifest (see manifest_align.py)"
    )
    manifest.add_argument("--manifest", type=Path, help="manifest.json whose clips to align")
    manifest.add_argument("--root", type=Path, help="folder the clip paths are relative to "
                          "(default: the folder above the manifest's folder)")
    manifest.add_argument("--kinds", help="comma-separated kinds, e.g. twister,word-example")
    manifest.add_argument("--match", action="append", metavar="GLOB",
                          help="only clip paths matching this pattern; repeat for several")
    manifest.add_argument("--merge", action="store_true",
                          help="keep clips already in --output that this run doesn't align")
    manifest.add_argument("--out-dir", type=Path,
                          help="instead of --output, write one <folder>.json per clip folder here")
    args = parser.parse_args()

    if args.out_dir and not args.manifest:
        parser.error("--out-dir works only with --manifest")
    if args.manifest:
        if (args.output is None) == (args.out_dir is None):
            parser.error("--manifest needs exactly one of --output and --out-dir")
        if args.out_dir and args.merge:
            parser.error("--merge works only with --output")
        from manifest_align import run

        kinds = [k for k in args.kinds.split(",") if k.strip()] if args.kinds else None
        run(args.manifest, args.root, args.output, kinds, args.match, args.merge, out_dir=args.out_dir)
        return
    if args.output is None:
        args.output = Path("word_timestamps.json")

    model, processor = load_model()

    results = {}
    for path in sorted(args.input.rglob("*.mp3")):
        results[path.stem] = align(model, processor, path)
        print(f"{path.stem}: {len(results[path.stem])} words")

    args.output.write_text(format_json(results), encoding="utf-8")
    print(f"Wrote {len(results)} sentences to {args.output}")


if __name__ == "__main__":
    main()
