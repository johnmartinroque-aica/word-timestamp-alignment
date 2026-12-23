"""Align the clips listed in an ATLAS audio manifest and write karaoke timestamps.

The text of each clip is the manifest's "textSent" (the exact text sent to TTS),
never the filename. Results are keyed by the manifest's clip path, and every
display token carries character offsets into textSent so a front end can
highlight by position.
"""
import fnmatch
import json
import math
import re
from pathlib import Path

import librosa
import numpy as np
import torch

SAMPLE_RATE = 16000
SECONDS_PER_FRAME = 320 / SAMPLE_RATE  # wav2vec2's convolutional stride is 320 samples.

# Energy is measured on a finer grid than the model's 20 ms frames, so the edges
# of pauses land within about 5 ms.
ENERGY_HOP = 80  # samples (5 ms)
ENERGY_WINDOW = 400  # samples (25 ms)
SILENCE_DB = -40.0  # quieter than this, relative to the clip's loudest window, is silence
MIN_PAUSE = 0.1  # shorter silent stretches (stop closures, for example) belong to the speech
EDGE_EXTEND = 0.25  # the first/last word may grow at most this far into non-silent audio

# Flags for checking by ear.
MIN_CLIP_LOGPROB = -0.12  # average log-probability per frame along the aligned path
MIN_WORD_LOGPROB = -2.5  # average log-probability of a word's letter frames
MIN_WORD_SECONDS = 0.04

# How a token is spoken when that can't be worked out from its spelling. Keys are
# lowercase, without surrounding punctuation; values are what the model should hear.
SPOKEN_FORMS = {
    "&": "and",
    "mr.": "mister",
    "mrs.": "missus",
    "dr.": "doctor",
    "st.": "saint",
}

ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = ((10**9, "billion"), (10**6, "million"), (1000, "thousand"))
ORDINAL_ENDINGS = {
    "one": "first", "two": "second", "three": "third", "five": "fifth",
    "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}
VOCAB = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ'")


class ClipError(Exception):
    """A clip that can't be aligned; the message says why."""


def number_words(n):
    """Spell out a non-negative integer the way US English TTS reads it: 105 -> one hundred five."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + number_words(rest))
    for size, name in SCALES:
        if n >= size:
            rest = n % size
            return number_words(n // size) + " " + name + ("" if rest == 0 else " " + number_words(rest))
    raise ValueError(n)


def ordinal_words(n):
    words = number_words(n).split()
    last = words[-1]
    if last in ORDINAL_ENDINGS:
        words[-1] = ORDINAL_ENDINGS[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def spell_number(text):
    """Return the spoken form of a numeric string, or None if it isn't one."""
    if re.fullmatch(r"\d{1,3}(,\d{3})+|\d+", text):
        return number_words(int(text.replace(",", "")))
    match = re.fullmatch(r"(\d+)\.(\d+)", text)
    if match:
        return number_words(int(match[1])) + " point " + " ".join(ONES[int(d)] for d in match[2])
    match = re.fullmatch(r"(\d+)(st|nd|rd|th)", text, re.IGNORECASE)
    if match:
        return ordinal_words(int(match[1]))
    match = re.fullmatch(r"(\d+)%", text)
    if match:
        return number_words(int(match[1])) + " percent"
    return None


def tokenize(text):
    """Split textSent into display tokens: (text, start, end) with punctuation kept."""
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def strip_punctuation(text):
    """Remove leading and trailing punctuation, keeping inner apostrophes and dots."""
    return re.sub(r"^[^\w%&]+|[^\w%&]+$", "", text)


def spoken_words(token):
    """Return the words the model should hear for one display token, in its vocabulary.

    Raises ClipError for characters the model can't represent.
    """
    token = token.replace("\u2019", "'").replace("\u2018", "'")
    override = SPOKEN_FORMS.get(token.lower()) or SPOKEN_FORMS.get(strip_punctuation(token).lower())
    if override:
        return override.upper().split()

    words = []
    for piece in re.split(r"[-\u2013\u2014/]+", token):
        core = strip_punctuation(piece)
        if not core:
            continue
        spoken = spell_number(core)
        if spoken is None:
            if core.lower() in SPOKEN_FORMS:
                spoken = SPOKEN_FORMS[core.lower()]
            else:
                spoken = core
        for word in spoken.upper().split():
            bad = sorted(set(word) - VOCAB)
            if bad:
                raise ClipError(
                    f"characters outside the vocabulary in {token!r}: {''.join(bad)!r} "
                    "(add the token to SPOKEN_FORMS in manifest_align.py)"
                )
            words.append(word)
    return words


def ctc_viterbi(log_probs, tokens, blank):
    """Best CTC path for the known tokens.

    Returns (frames, score): frames[i] lists the frames where token i is emitted
    (not blank), and score is the path's total log-probability.
    """
    n_frames, n_tokens = log_probs.shape[0], len(tokens)
    if n_frames < n_tokens:
        raise ClipError(f"alignment failed: {n_tokens} letters but only {n_frames} audio frames")
    token_lp = log_probs[:, tokens]
    blank_lp = log_probs[:, blank]
    stay_lp = np.maximum(token_lp, blank_lp[:, None])

    score = np.full(n_tokens + 1, -np.inf)
    score[0] = 0.0
    advanced = np.zeros((n_frames, n_tokens + 1), dtype=bool)
    for t in range(n_frames):
        stay = score[1:] + stay_lp[t]
        advance = score[:-1] + token_lp[t]
        step = advance > stay
        advanced[t, 1:] = step
        score[1:] = np.where(step, advance, stay)
        score[0] += blank_lp[t]
    total = score[n_tokens]
    if not np.isfinite(total):
        raise ClipError("alignment failed: no path through the audio for this text")

    frames = [[] for _ in tokens]
    j = n_tokens
    for t in range(n_frames - 1, -1, -1):
        if j == 0:
            break
        if advanced[t, j]:
            frames[j - 1].append(t)
            j -= 1
        elif token_lp[t, j - 1] >= blank_lp[t]:
            frames[j - 1].append(t)
    for f in frames:
        f.reverse()
    return frames, float(total)


def silence_mask(audio):
    """Return (silent, seconds per entry): True where the audio is a real pause."""
    rms = librosa.feature.rms(y=audio, frame_length=ENERGY_WINDOW, hop_length=ENERGY_HOP)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-10) / max(rms.max(), 1e-10))
    silent = db < SILENCE_DB
    step = ENERGY_HOP / SAMPLE_RATE
    min_run = int(round(MIN_PAUSE / step))
    # Short quiet stretches inside speech are stop closures, not pauses. Stretches
    # touching the start or end of the clip are always silence.
    i = 0
    while i < len(silent):
        if silent[i]:
            j = i
            while j < len(silent) and silent[j]:
                j += 1
            if j - i < min_run and i > 0 and j < len(silent):
                silent[i:j] = False
            i = j
        else:
            i += 1
    return silent, step


def refine_spans(cores, silent, step, duration):
    """Turn letter-frame spans into word spans that leave pauses out.

    Each word starts at its first letter frame and ends at its last, trimmed where
    those frames sit in silence. Between two words, a pause leaves a gap; without
    one, the words meet halfway between their letters.
    """
    def is_silent(time):
        index = int(time / step)
        return 0 <= index < len(silent) and silent[index]

    spans = []
    for start, end in cores:
        s, e = start, end
        while s + step <= e and is_silent(s):
            s += step
        while e - step >= s and is_silent(e - step):
            e -= step
        if e - s < step:  # the letters are all in silence; trust the model
            s, e = start, end
        spans.append([s, e])

    for left, right in zip(spans, spans[1:]):
        gap_start, gap_end = left[1], right[0]
        quiet = [t for t in np.arange(gap_start, gap_end, step) if is_silent(t)]
        if quiet:
            left[1] = quiet[0]
            right[0] = min(quiet[-1] + step, gap_end)
        else:
            middle = (gap_start + gap_end) / 2
            left[1] = right[0] = middle

    first, last = spans[0], spans[-1]
    limit = max(0.0, first[0] - EDGE_EXTEND)
    while first[0] - step >= limit and not is_silent(first[0] - step):
        first[0] -= step
    limit = min(duration, last[1] + EDGE_EXTEND)
    while last[1] + step <= limit and not is_silent(last[1]):
        last[1] += step
    return spans


def utf16_offsets(text):
    """Map each code-point index to its UTF-16 index, which is what JavaScript strings use."""
    offsets, position = [], 0
    for char in text:
        offsets.append(position)
        position += 2 if ord(char) > 0xFFFF else 1
    offsets.append(position)
    return offsets


def align_text(model, processor, audio_path, text):
    """Align known text to one file. Returns (entry, warnings)."""
    tokens = tokenize(text)
    groups = []  # (display token, its spoken words)
    for token in tokens:
        words = spoken_words(token[0])
        if words:  # punctuation-only tokens such as "-" aren't spoken
            groups.append((token, words))
    if not groups:
        raise ClipError("textSent has no words to align")

    try:
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    except Exception as error:
        raise ClipError(f"could not decode audio: {error}") from error
    duration = len(audio) / SAMPLE_RATE
    if duration == 0:
        raise ClipError("audio is empty")

    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        logits = model(inputs.input_values).logits[0]
    log_probs = logits.log_softmax(dim=-1).numpy()

    vocab = processor.tokenizer.get_vocab()
    ids, word_ranges = [], []  # word_ranges: (first id index, last id index) per spoken word
    for _, words in groups:
        for word in words:
            if ids:
                ids.append(vocab["|"])
            first = len(ids)
            ids.extend(vocab[char] for char in word)
            word_ranges.append((first, len(ids) - 1))
    # The model emits "|" after the last word too; without it, those frames would
    # be forced onto the last letters and stretch the last word.
    ids.append(vocab["|"])

    frames, score = ctc_viterbi(log_probs, ids, processor.tokenizer.pad_token_id)
    clip_logprob = score / log_probs.shape[0]

    cores, word_logprobs = [], []
    for first, last in word_ranges:
        letter_frames = [t for i in range(first, last + 1) for t in frames[i]]
        cores.append((letter_frames[0] * SECONDS_PER_FRAME, (letter_frames[-1] + 1) * SECONDS_PER_FRAME))
        word_logprobs.append(
            float(np.mean([log_probs[t, ids[i]] for i in range(first, last + 1) for t in frames[i]]))
        )

    silent, step = silence_mask(audio)
    spans = refine_spans(cores, silent, step, duration)

    offsets = utf16_offsets(text)
    entries, warnings = [], []
    position, previous_end = 0, 0.0
    for (display, char_start, char_end), words in groups:
        group_spans = spans[position:position + len(words)]
        group_logprob = min(word_logprobs[position:position + len(words)])
        position += len(words)
        start = min(max(group_spans[0][0], previous_end, 0.0), duration)
        end = min(max(group_spans[-1][1], start), duration)
        start, end = round(start, 3), round(end, 3)
        previous_end = end
        entries.append({
            "text": display,
            "start": start,
            "end": end,
            "charStart": offsets[char_start],
            "charEnd": offsets[char_end],
        })
        if end - start < MIN_WORD_SECONDS:
            warnings.append(f"{display!r} lasts {1000 * (end - start):.0f} ms")
        if group_logprob < MIN_WORD_LOGPROB:
            warnings.append(f"{display!r} letter log-prob {group_logprob:.2f}")
    if clip_logprob < MIN_CLIP_LOGPROB:
        warnings.insert(0, f"average log-prob per frame {clip_logprob:.3f}")

    entry = {"text": text, "duration": round(duration, 3), "words": entries}
    return entry, warnings


def normalize_kind(kind):
    return re.sub(r"[-_\s]+", " ", kind.strip().lower())


def select_clips(manifest, kinds=None, patterns=None):
    """Return (clip path, entry) pairs chosen by kind and glob pattern, in manifest order."""
    clips = manifest["clips"]
    if kinds:
        wanted = {normalize_kind(k) for k in kinds}
        known = {normalize_kind(e["kind"]) for e in clips.values() if e.get("kind")}
        unknown = wanted - known
        if unknown:
            raise SystemExit(
                f"Unknown kind(s): {', '.join(sorted(unknown))}. "
                f"Kinds in this manifest: {', '.join(sorted(known))}"
            )
    chosen = []
    for path, entry in clips.items():
        if kinds and normalize_kind(entry.get("kind") or "") not in wanted:
            continue
        if patterns and not any(fnmatch.fnmatchcase(path, p) for p in patterns):
            continue
        chosen.append((path, entry))
    return chosen


def format_json(results):
    """Indented JSON with one word object per line."""
    clips = []
    for path, entry in results.items():
        rows = ",\n".join(
            "      " + json.dumps(word, ensure_ascii=False).replace("{", "{ ").replace("}", " }")
            for word in entry["words"]
        )
        clips.append(
            f"  {json.dumps(path, ensure_ascii=False)}: {{\n"
            f"    \"text\": {json.dumps(entry['text'], ensure_ascii=False)},\n"
            f"    \"duration\": {json.dumps(entry['duration'])},\n"
            f"    \"words\": [\n{rows}\n    ]\n  }}"
        )
    return "{\n" + ",\n".join(clips) + "\n}\n"


def run(manifest_path, root, output, kinds=None, patterns=None, merge=False, model_and_processor=None):
    manifest_path, output = Path(manifest_path), Path(output)
    root = Path(root) if root else manifest_path.resolve().parent.parent
    if output.resolve() == manifest_path.resolve() or output.suffix.lower() == ".mp3":
        raise SystemExit(f"Refusing to write to {output}: choose a separate .json file.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chosen = select_clips(manifest, kinds, patterns)
    if not chosen:
        raise SystemExit("No clips match the given --kinds/--match.")
    print(f"Root: {root}\nAligning {len(chosen)} clip(s)")

    if model_and_processor is None:
        from align_words import load_model
        model_and_processor = load_model()
    model, processor = model_and_processor

    results = {}
    if merge and output.exists():
        results = json.loads(output.read_text(encoding="utf-8"))
    failures, flagged = [], []
    root_resolved = root.resolve()
    for index, (clip, entry) in enumerate(chosen, 1):
        try:
            text = entry.get("textSent")
            if not text:
                raise ClipError("no textSent in the manifest")
            audio_path = (root / clip).resolve()
            if root_resolved not in audio_path.parents:
                raise ClipError("path is outside --root")
            if not audio_path.is_file():
                raise ClipError(f"file not found: {audio_path}")
            results[clip], warnings = align_text(model, processor, audio_path, text)
            if warnings:
                flagged.append((clip, warnings))
            print(f"[{index}/{len(chosen)}] {clip}")
        except ClipError as error:
            failures.append((clip, str(error)))
            print(f"[{index}/{len(chosen)}] FAILED {clip}: {error}")
        except Exception as error:  # keep going whatever happens to one file
            failures.append((clip, f"{type(error).__name__}: {error}"))
            print(f"[{index}/{len(chosen)}] FAILED {clip}: {type(error).__name__}: {error}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(format_json(results), encoding="utf-8")
    aligned = len(chosen) - len(failures)
    print(f"\nWrote {len(results)} clip(s) to {output} ({aligned} aligned this run)")

    if flagged:
        print(f"\nLow confidence, check by ear ({len(flagged)}):")
        for clip, warnings in flagged:
            print(f"  {clip}\n    " + "; ".join(warnings))
    if failures:
        print(f"\nFailed ({len(failures)}):")
        for clip, reason in failures:
            print(f"  {clip}\n    {reason}")
    return results, failures, flagged
