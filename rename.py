import os
import uuid

audio_dir = "E:/paper/StreamTTS/eden_base/dataset_vi_2k/audio"

def _wav_index(filename: str) -> int:
    # Expected: "<number>.wav". If it doesn't match, treat as very large so it sorts last.
    stem = os.path.splitext(filename)[0]
    try:
        return int(stem)
    except ValueError:
        return 10**18

wav_files = [f for f in os.listdir(audio_dir) if f.lower().endswith(".wav")]
wav_files = sorted(wav_files, key=_wav_index)

# Two-phase rename to avoid collisions (e.g. "10.wav" -> "2.wav" while "2.wav" still exists).
temps = []
for file in wav_files:
    old_path = os.path.join(audio_dir, file)
    tmp_name = f".rename_tmp_{uuid.uuid4().hex}_{file}"
    tmp_path = os.path.join(audio_dir, tmp_name)
    os.rename(old_path, tmp_path)
    temps.append((tmp_path, file))

for i, (tmp_path, _original_name) in enumerate(temps):
    new_name = f"{i}.wav"
    new_path = os.path.join(audio_dir, new_name)
    os.rename(tmp_path, new_path)

print("Renamed audio files")