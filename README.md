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
