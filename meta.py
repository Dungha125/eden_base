import os
import re
import uuid
from typing import Dict, List

audio_dir = r"E:\paper\StreamTTS\eden_base\dataset_vi_2k\wavs"
dataset_dir = os.path.dirname(audio_dir)
old_meta = os.path.join(dataset_dir, "metadata.csv")
backup_meta = os.path.join(dataset_dir, "metadata_prev_numeric.csv")

_LJS_PREFIX = "LJ001"


def _parse_meta_line(line: str) -> tuple[int, str]:
    items = line.strip().split("|")
    left = items[0]
    text = items[-1]
    left_stem = os.path.splitext(left)[0]  # supports both "123" and "123.wav"
    return int(left_stem), text


def _wav_old_index(filename: str) -> int:
    stem = os.path.splitext(filename)[0]
    if stem.startswith(_LJS_PREFIX + "-"):
        m = re.match(rf"^{re.escape(_LJS_PREFIX)}-(\d+)$", stem)
        if m:
            return int(m.group(1)) - 1  # LJ001-0001 -> 0
    try:
        return int(stem)
    except ValueError:
        return 10**18


def _ljs_stem(old_index: int) -> str:
    # LJSpeech uses 0001..; keep your dataset aligned with phones/mels by exact ID matching.
    return f"{_LJS_PREFIX}-{old_index + 1:04d}"


def main():
    # Read old metadata: map old_index -> text
    if not os.path.exists(old_meta):
        raise FileNotFoundError(f"Missing metadata: {old_meta}")

    index_to_text: Dict[int, str] = {}
    with open(old_meta, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            old_idx, text = _parse_meta_line(line)
            index_to_text[old_idx] = text

    # Collect wavs and sort by the underlying old index.
    wav_files: List[str] = [f for f in os.listdir(audio_dir) if f.lower().endswith(".wav")]
    if not wav_files:
        raise RuntimeError(f"No wav files found in {audio_dir}")
    wav_files = sorted(wav_files, key=_wav_old_index)

    # If it already looks like LJSpeech format, just regenerate metadata.csv.
    all_ljs = all(os.path.splitext(f)[0].startswith(_LJS_PREFIX + "-") for f in wav_files)
    if not all_ljs:
        # Two-phase rename to avoid collisions (e.g. "10.wav" -> "2.wav").
        temps = []
        for file in wav_files:
            old_path = os.path.join(audio_dir, file)
            tmp_name = f".rename_tmp_{uuid.uuid4().hex}_{file}"
            tmp_path = os.path.join(audio_dir, tmp_name)
            os.rename(old_path, tmp_path)
            temps.append((tmp_path, file))

        for file_i, (tmp_path, original_name) in enumerate(temps):
            old_index = _wav_old_index(original_name)
            new_stem = _ljs_stem(old_index)
            new_path = os.path.join(audio_dir, f"{new_stem}.wav")
            os.rename(tmp_path, new_path)

    # Regenerate metadata.csv in LJSpeech format: "ID|text" (ID matches wav stem).
    # Backup only once.
    if os.path.exists(old_meta) and not os.path.exists(backup_meta):
        os.rename(old_meta, backup_meta)

    # Use the current wav filenames to drive ordering.
    new_wavs = [f for f in os.listdir(audio_dir) if f.lower().endswith(".wav")]
    new_wavs = sorted(new_wavs, key=_wav_old_index)

    new_meta_path = os.path.join(dataset_dir, "metadata.csv")
    with open(new_meta_path, "w", encoding="utf-8") as f:
        for wav in new_wavs:
            old_index = _wav_old_index(wav)
            wav_stem = os.path.splitext(wav)[0]
            ljs_stem = wav_stem if wav_stem.startswith(_LJS_PREFIX + "-") else _ljs_stem(old_index)
            if old_index not in index_to_text:
                raise KeyError(f"Missing text for index {old_index} (from {wav})")
            text = index_to_text[old_index]
            f.write(f"{ljs_stem}|{text}\n")

    print("Done: converted to LJSpeech-style metadata.csv + wav IDs")


if __name__ == "__main__":
    main()