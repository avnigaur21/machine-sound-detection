"""Create only the permitted DCASE2024 eval_train waveform cache.

This deliberately does not touch eval_test, which is excluded from the research
protocol. It reuses the repository's normal padding and WAV loading helpers.
"""
import os
import sys
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())

from dataset import find_max_size, get_data_from_dir


DATA_DIR = os.environ.get("DCASE_DATA_DIR", "./DCASE2024_dataset")
TARGET_DIR = os.environ.get("DCASE_CACHE_DIR", "./DCASE2024_processed")
os.makedirs(TARGET_DIR, exist_ok=True)
wav_path = os.path.join(TARGET_DIR, "eval_train_wav.npy")
if os.path.isfile(wav_path):
    print("already present", wav_path)
    raise SystemExit(0)

pad_size = find_max_size(DATA_DIR)
items = get_data_from_dir(
    DATA_DIR, "eval_data", "train", pad_size, "DCASE2024", None, None, wav_path
)
names = (
    "eval_train_wav",
    "eval_train_anomaly_label",
    "eval_train_machine_id_label",
    "eval_train_source_label",
    "eval_train_attribute_label",
    "eval_train_file_names",
)
for name, value in zip(names, items):
    if name.endswith("_wav"):
        continue
    np.save(os.path.join(TARGET_DIR, name + ".npy"), value)
print("created", wav_path, os.path.getsize(wav_path))
