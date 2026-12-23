# Word Timestamp Alignment

Generates word-level timestamps for spoken sentence MP3s and saves them to a single JSON file.

Each sentence's text comes from its filename, so `the-red-light-is-on.mp3` is aligned to "The red light is on". Because the text is already known, the script uses forced alignment with [`facebook/wav2vec2-base-960h`](https://huggingface.co/facebook/wav2vec2-base-960h) rather than transcribing the audio.

The repository includes 18 sample sentences for English pronunciation practice, grouped by sound contrast (R vs L, B vs V, TH sounds and others), along with their generated timestamps.

## Requirements

- Python 3.12 (the version this was tested on)
- [FFmpeg](https://ffmpeg.org/) on your `PATH`, recommended for decoding MP3s

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Desktop app

```bash
python gui.py
```

1. Choose **Add files...** or **Add folder...** to select your audio. Folders are searched recursively for `.mp3` files.
2. Choose **Process**. The JSON appears in the window as each file finishes.
3. Choose **Copy JSON** to copy all of it, or select part of the text and press Ctrl+C.

The app doesn't save a file. Any files it can't process are listed when it finishes, and the rest are still aligned.

### Command line

Run with the default paths, which read from `sentences/` and write to `word_timestamps.json`:

```bash
python align_words.py
```

Or choose your own paths:

```bash
python align_words.py --input path/to/audio --output path/to/output.json
```

| Option     | Default                | Description                                       |
| ---------- | ---------------------- | ------------------------------------------------- |
| `--input`  | `sentences`            | Folder searched recursively for `.mp3` files      |
| `--output` | `word_timestamps.json` | JSON file to write; an existing file is replaced  |

The model is downloaded from Hugging Face on the first run and cached after that.

### Manifest mode (karaoke timestamps for ATLAS)

This mode aligns the clips listed in an ATLAS audio `manifest.json` and writes timestamps for highlighting the word being spoken:

```bash
python align_words.py --manifest D:\AICA\ATLAS\audio\manifest.json --root D:\AICA\ATLAS --output D:\AICA\ATLAS\audio\word-timestamps.json --kinds twister,word-example,lesson-sentence
```

| Option       | Description                                                                                                                                                                                |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--manifest` | Manifest to read. Each entry in its `"clips"` object gives a clip path, a `kind` and `textSent`.                                                                                           |
| `--root`     | Folder the clip paths are relative to. Defaults to the folder above the manifest's folder.                                                                                                 |
| `--output`   | JSON file to write. Required in this mode.                                                                                                                                                 |
| `--kinds`    | Kinds to align, separated by commas. Leave it out to align every clip. Hyphens, underscores and spaces are treated alike, so `word-example` matches the manifest's `word example`. An unknown kind stops the run and lists the kinds the manifest has. |
| `--match`    | Align only clip paths that match this glob, such as `*/twisters/*`. Repeat it to add more patterns. Combined with `--kinds`, a clip must pass both.                                         |
| `--merge`    | Keep clips that are already in `--output` and that this run doesn't align. Without it, the file is replaced.                                                                               |

The kinds in the current manifest are `twister`, `word example`, `lesson sentence`, `word`, `word page word`, `lesson word` and `sound example`.

The text always comes from `textSent`, which is the exact text sent to TTS, and never from the filename. ATLAS filenames are lossy slugs: lowercase, without punctuation, with apostrophes turned into hyphens, and with long sentences shortened. MP3s and the manifest are only read. The script refuses to write to the manifest or to an `.mp3`.

If a clip fails, the run carries on. Failures are listed at the end with the reason, such as a missing file, no `textSent` (some hand-replaced clips have none), characters the model can't represent, or a failed alignment. Clips that may be misaligned are listed separately so you can check them by ear. A clip is listed if its average log-probability per frame is below `MIN_CLIP_LOGPROB`, if any word's letter frames score below `MIN_WORD_LOGPROB`, or if any word is shorter than 40 ms. All of these settings are at the top of `manifest_align.py`.

#### Manifest-mode output

The keys are the manifest's clip paths, so clips with the same filename in different voice or word folders stay separate:

```json
{
  "public/audio/tts/v1/CnZQyXA32iJumppXxZqn/word-examples/price/the-price-is-100-yen.mp3": {
    "text": "The price is 100 yen.",
    "duration": 2.48,
    "words": [
      { "text": "The", "start": 0.105, "end": 0.28, "charStart": 0, "charEnd": 3 },
      { "text": "price", "start": 0.28, "end": 0.83, "charStart": 4, "charEnd": 9 },
      { "text": "is", "start": 0.83, "end": 1.15, "charStart": 10, "charEnd": 12 },
      { "text": "100", "start": 1.15, "end": 1.85, "charStart": 13, "charEnd": 16 },
      { "text": "yen.", "start": 1.85, "end": 2.295, "charStart": 17, "charEnd": 21 }
    ]
  }
}
```

- **Tokens** are the whitespace-separated pieces of `textSent`, punctuation and quotes included (`boy,`, `"Stop".`). `charStart`/`charEnd` are offsets into `text`, so `text.slice(charStart, charEnd)` in JavaScript returns the token. They count UTF-16 code units, as JavaScript strings do. Repeated words have different offsets.
- **Times** are in seconds, rounded to 3 decimal places. Spans never overlap and stay within `duration`. A pause of 100 ms or more (`MIN_PAUSE`) is a gap that belongs to no word. Shorter quiet stretches, such as the closure before a `t` or `b`, stay part of the speech so the highlight doesn't flicker. Where there is no pause, neighboring words meet halfway between their letters.
- **Numbers** are spelled out for alignment only. `100` is aligned as "one hundred" and `2` as "two", but the token still shows `100`. A token spoken as several words gets one span that covers all of them. Comma-grouped integers (`1,250`), decimals (`3.5`), ordinals (`21st`) and percentages (`50%`) are also handled.
- **Hyphenated tokens** (`well-known`) are aligned as two words with one span. Curly apostrophes count as `'`.
- **`SPOKEN_FORMS`** in `manifest_align.py` sets how a token is spoken when its spelling doesn't show it, such as `Mr.` becoming "mister" or a number TTS reads another way (`"1990": "nineteen ninety"`). Any other character outside A–Z and the apostrophe makes the clip fail with a message that names it.

## Output

The JSON maps each filename, without its extension, to a list of words. `start` and `end` are in seconds, rounded to two decimal places.

```json
{
  "bring-a-vest-to-the-beach": [
    { "word": "Bring", "start": 0.14, "end": 0.34 },
    { "word": "a", "start": 0.34, "end": 0.43 },
    { "word": "vest", "start": 0.43, "end": 0.79 },
    { "word": "to", "start": 0.79, "end": 0.95 },
    { "word": "the", "start": 0.95, "end": 1.09 },
    { "word": "beach", "start": 1.09, "end": 1.54 }
  ]
}
```

## Adding your own audio

Name each file after its transcript, in lowercase with words separated by hyphens:

```text
sentences/
└── R vs L/
    └── the-red-light-is-on.mp3
```

Keep these rules in mind:

- **Use only English letters and apostrophes in words.** The model has no token for digits or other characters, so a name like `room-101.mp3` stops the script with a `KeyError`. Write numbers out as words.
- **Use a unique filename for every sentence.** Subfolders only organize the files and don't appear in the output, so two files with the same name overwrite each other's results, even in different folders.
- **Add special spellings to `WORD_FIXES`.** Filenames can't carry capitals or apostrophes reliably, so this dictionary in `align_words.py` restores them. For example, it turns `ships` into `ship's` and `sunday` into `Sunday`.
- **Use recordings that match the filename.** The model is trained on English speech, and the script assumes the audio says exactly what the filename says.

## How it works

1. The filename is converted into a list of words.
2. The audio is resampled to 16 kHz mono and passed through the model, giving a probability for each character at each time frame.
3. A Viterbi search finds the most likely path through those frames for the known text.
4. Frames where the model detects a word separator become the word boundaries, and are then converted to seconds.

Each word ends exactly where the next one begins, so any short pause between words is included in one of the neighboring words.

Manifest mode (`manifest_align.py`) uses the same model and Viterbi search, with these differences:

1. Each word spans from the first frame of its first letter to the last frame of its last letter, not from separator to separator.
2. The audio's loudness is measured every 5 ms. Stretches quieter than `SILENCE_DB` (-40 dB relative to the loudest point) for at least `MIN_PAUSE` count as pauses. Word edges that fall in a pause are trimmed back to the speech. Edges that meet a pause between two words stop where the pause begins and resume where it ends.
3. The first and last words can extend up to `EDGE_EXTEND` (0.25 s) into audio that isn't silent. This covers onsets and final consonant releases that the model's peaky letter frames tend to miss.
