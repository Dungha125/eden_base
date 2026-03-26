from datasets import load_dataset, Audio
import os
import soundfile as sf
import io
from huggingface_hub import HfFolder

DATASET_NAME = "doannv/speech-synthesis"
SUBSET = "female_northern_01_vi"
NUM_SAMPLES = 2000
OUTPUT_DIR = "dataset_vi_2k"

HF_TOKEN = os.environ.get("HF_TOKEN") or HfFolder.get_token()  # do not hardcode tokens in repo
if not HF_TOKEN:
    raise EnvironmentError(
        f"Dataset '{DATASET_NAME}' is gated on Hugging Face. "
        "Authenticate first (either):\n"
        "1) Run `huggingface-cli login` in your terminal, then re-run this script.\n"
        "2) Or set environment variable `HF_TOKEN` to a valid token.\n"
        "For example (PowerShell): $env:HF_TOKEN='your_token_here'"
    )

print("Loading dataset...")

load_kwargs = {"token": HF_TOKEN}
try:
    ds = load_dataset(
        DATASET_NAME,
        name=SUBSET,
        split=f"40k[:{NUM_SAMPLES}]",
        **load_kwargs,
    )
except TypeError:
    # Backward compatibility for older `datasets` versions.
    ds = load_dataset(
        DATASET_NAME,
        name=SUBSET,
        split=f"40k[:{NUM_SAMPLES}]",
        use_auth_token=HF_TOKEN,
    )

# Disable decoding: we will read audio bytes and decode ourselves.
ds = ds.cast_column("audio", Audio(decode=False))

os.makedirs(f"{OUTPUT_DIR}/audio", exist_ok=True)

with open(f"{OUTPUT_DIR}/metadata.csv", "w", encoding="utf-8") as f:
    for i, sample in enumerate(ds):
        audio = sample["audio"]
        text = sample["text"]

        # 🔥 đọc từ bytes thay vì path
        audio_bytes = audio["bytes"]
        data, sr = sf.read(io.BytesIO(audio_bytes))

        path = f"{OUTPUT_DIR}/audio/{i}.wav"
        sf.write(path, data, sr)

        f.write(f"{i}.wav|{text}\n")

        if i % 100 == 0:
            print(f"Processed {i}")

print("Done")

# python -c "from huggingface_hub import login; login()"
# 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
