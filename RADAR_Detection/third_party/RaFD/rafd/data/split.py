"""RADIATE folder split + frame enumeration (matches radiate_sdk vehicle_detection/train.py)."""
import json
import os

GOOD = "train_good_weather"
BAD = "train_good_and_bad_weather"
TEST = "test"


def list_folders(root, which):
    """which in {'good_weather','good_and_bad_weather','test'} -> sorted folder names."""
    out = []
    for name in sorted(os.listdir(root)):
        meta_path = os.path.join(root, name, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        s = json.load(open(meta_path))["set"]
        if which == "test":
            if s == TEST:
                out.append(name)
        elif which == "good_weather":
            if s == GOOD:
                out.append(name)
        elif which == "good_and_bad_weather":
            if s in (GOOD, BAD):
                out.append(name)
        elif which == "bad_only":
            # DEBUG split, not part of the benchmark: the 12 `train_good_and_bad_weather` folders
            # ALONE (9760 frames, itself a mix of 6 clear + 6 adverse). Used to test whether the
            # published "good+bad" column was trained on this set instead of good ∪ bad, which
            # would explain why every published method scores lower there than on good weather.
            if s == BAD:
                out.append(name)
        else:
            raise ValueError(which)
    return out


def cartesian_frames(root, folder):
    """Sorted list of Navtech_Cartesian png filenames for a folder (positional index == bbox idx)."""
    d = os.path.join(root, folder, "Navtech_Cartesian")
    files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    return files


def load_annotation(root, folder):
    with open(os.path.join(root, folder, "annotations", "annotations.json")) as f:
        return json.load(f)
