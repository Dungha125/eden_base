"""
@author: edenmyn
@email: edenmyn
@time: 2022/10/1 10:00
@DESC: 

"""
from utils.display import *
from utils.dsp import *
from utils import hparams as hp
from multiprocessing import Pool, cpu_count
from utils.paths import Paths
import pickle
from text.en_util import text_to_sequence
from utils.files import get_files
from pathlib import Path
import argparse
from energy_weight_processor import prepare_energy_weight


paths = Paths(hp.data_path, speaker="ljs")


def convert_file(path: Path):
    y = load_wav(path)
    peak = np.abs(y).max()
    y /= peak
    mel = melspectrogram(y, np=True)
    quant = float_2_label(y, bits=16)
    return mel.astype(np.float32), quant.astype(np.int64)


def process_wav(path: Path):
    wav_id = path.stem
    m, x = convert_file(path)
    np.save(paths.mel/f'{wav_id}.npy', m, allow_pickle=False)
    np.save(paths.quant/f'{wav_id}.npy', x, allow_pickle=False)
    return wav_id, m.shape[-1]


def main(wav_path, n_workers=4, append: bool = False):
    # 0. wav processing
    simple_table([
        ('Sample Rate', hp.sample_rate),
        ('Bit Depth', hp.bits),
        ('Hop Length', hp.hop_length),
        ('CPU Usage', f'{n_workers}/{cpu_count()}')
    ])
    dataset_pkl_path = paths.data / 'dataset.pkl'
    existing_dataset = []
    existing_ids = set()
    if append and dataset_pkl_path.exists():
        with open(dataset_pkl_path, 'rb') as f:
            existing_dataset = pickle.load(f)
        existing_ids = {item_id for item_id, _len in existing_dataset}
        log.info(f"append mode: loaded {len(existing_dataset)} existing items")
    else:
        log.info("fresh mode: will overwrite dataset.pkl")

    print("wav processing........")
    wav_files = get_files(wav_path, ".wav")
    # Avoid overwriting by skipping already existing IDs.
    wav_files = [wf for wf in wav_files if wf.stem not in existing_ids]
    pool = Pool(processes=n_workers)
    new_items = []
    for i, (item_id, length) in enumerate(pool.imap_unordered(process_wav, wav_files), 1):
        new_items += [(item_id, length)]
        existing_ids.add(item_id)
        bar = progbar(i, len(wav_files))
        message = f'{bar} {i}/{len(wav_files)} '
        stream(message)
    pool.close()

    dataset = (existing_dataset if append else []) + new_items
    with open(dataset_pkl_path, 'wb') as f:
        pickle.dump(dataset, f)

    # 1. phone processing
    log.info(f"data path is {paths.data}, token type:{hp.token_type}")
    print("wav processing........")
    csv_files = get_files(wav_path, ".csv")
    # Prefer `metadata.csv` when multiple csv exist (e.g. dataset_vi_2k has both
    # `metadata.csv` and `metadata_prev_numeric.csv`).
    meta_candidates = [p for p in csv_files if p.name.lower() == "metadata.csv"]
    meta_file = meta_candidates[0] if len(meta_candidates) > 0 else csv_files[0]
    with open(meta_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            line = line.strip()
            items = line.split("|")
            raw_id = items[0].replace("\ufeff", "").strip()  # strip BOM if present
            # Support both "LJ001-0001" and "0.wav" style IDs.
            id = Path(raw_id).stem
            text = items[-1]

            # Optional per-line language tag:
            #   id.wav|en|text   or   id.wav|vi|text
            # Fallback to hp.lang if not provided.
            line_lang = None
            if len(items) >= 3:
                maybe_lang = items[1].strip().lower()
                if maybe_lang in ("en", "vi"):
                    line_lang = maybe_lang
            if line_lang is None:
                line_lang = getattr(hp, "lang", None)

            # In append mode, do not blindly skip existing ids:
            # if phone file is missing (e.g., previous run failed mid-way),
            # we must regenerate it to avoid FileNotFoundError later.
            if append and id in existing_ids:
                phone_path = paths.phone / f"{id}.npy"
                if phone_path.exists():
                    continue

            cleaner_names = ["english_cleaners"]
            if line_lang and str(line_lang).lower() == "vi":
                cleaner_names = ["transliteration_cleaners"]
            if hp.token_type == "char":
                phone = np.array(
                    text_to_sequence(
                        text,
                        token_type="char",
                        cleaner_names=cleaner_names,
                        lang=line_lang,
                    )
                )
            else:
                phone = np.array(
                    text_to_sequence(
                        text,
                        token_type="ph",
                        cleaner_names=cleaner_names,
                        lang=line_lang,
                    )
                )
            np.save(paths.phone / f"{id}.npy", phone, allow_pickle=False)
            bar = progbar(i, len(lines))
            message = f'{bar} {i}/{len(lines)} '
            stream(message)
    pool.close()

    # 2. energy_weight prepare
    print("prepare energy weight........")
    pool = Pool(processes=n_workers)
    full_dataset = (existing_dataset + new_items) if append else dataset
    # Repair mode: only run energy weight for ids that are missing energy_mask,
    # and have both mel & phone already present.
    energy_dataset = []
    for item_id, mel_len in full_dataset:
        mel_path = paths.mel / f"{item_id}.npy"
        phone_path = paths.phone / f"{item_id}.npy"
        energy_path = paths.energy_mask / f"{item_id}.npy"
        if energy_path.exists():
            continue
        if not mel_path.exists() or not phone_path.exists():
            continue
        energy_dataset.append((item_id, mel_len))

    for i, item_id in enumerate(pool.imap_unordered(prepare_energy_weight, energy_dataset), 1):
        bar = progbar(i, len(energy_dataset) if len(energy_dataset) else 1)
        message = f'{bar} {i}/{len(energy_dataset)} '
        stream(message)
    pool.close()
    print(f'\n\nCompleted. total number of training items is {len(dataset)} \n')


if __name__ == "__main__":
    # make sure the speaker is "ljs" if dataset "LJSpeech"
    assert hp.speaker == "ljs"
    # set the path to the LJSpeech dataset
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p", "--wav_path", type=str, required=False, help="path to ljspeech dataset"
    )
    parser.add_argument("-n", "--n_workers", type=int, default=4)
    parser.add_argument("--lang", type=str, default="en", help="language tag prefix: en|vi")
    parser.add_argument("--append", action="store_true", help="append to existing data/ljs/dataset.pkl")
    args = parser.parse_args()
    hp.lang = args.lang
    main(args.wav_path, n_workers=args.n_workers, append=args.append)

