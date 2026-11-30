"""Place and verify the model files that cannot be shipped with the code.

The pipeline needs six files inside the MS3D checkout. Four are the MS3D author's
Waymo PV-RCNN++ models (two head configs + two checkpoints), two are our Boreas
fine-tuned checkpoints. All six derive from the Waymo Open Dataset, so none is
redistributable; how to request them is in ``third_party/README.md``. This module
only copies the Waymo files to the names the pipeline expects and checks SHA-256.

  python -m lidar_gt.model_zoo install <waymo_dir>   # the author's `waymo` folder
  python -m lidar_gt.model_zoo check                 # verify all six files
"""
from __future__ import annotations
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import List, NamedTuple, Optional

_ZOO = "model_zoo/waymo_pretrained"
_FT = "output/target_custom/boreas_gtft_v3_rot45_pv_rcnn_plusplus_{h}_4f/gtft_v3_rot45/ckpt/checkpoint_epoch_10.pth"


class ModelFile(NamedTuple):
    dest: str                # path under the MS3D root, as the *_ms3d.yaml configs reference it
    sha256: str
    source: Optional[str]    # name inside the author's `waymo` folder; None = our fine-tuned checkpoint


FILES = [
    ModelFile(f"{_ZOO}/cfgs/waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls.yaml",
              "d2a07a27ce24c29c51a7c35eadf6f4fa975365d4612212422cd448b66d5a9157",
              "cfgs/waymo_uda_pv_rcnn_plusplus_resnet_anchorhead_4xyzt_allcls.yaml"),
    ModelFile(f"{_ZOO}/cfgs/waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls.yaml",
              "f9694dfcebc6d30552cbb14a31e150bbc62c4757543ba15cbab78c778d0f4520",
              "cfgs/waymo_uda_pv_rcnn_plusplus_resnet_centerhead_4xyzt_allcls.yaml"),
    ModelFile(f"{_ZOO}/waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls.pth",
              "5ce8fd904b0bb39257d12e423f1a077d660795ee35e3533d428256a50c13d949",
              "waymo_uda_pv_rcnn_plusplus_resnet_anchorhead_4xyzt_allcls.pth"),
    ModelFile(f"{_ZOO}/waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls.pth",
              "18d15fa88de4ed5399942ae0632c2355f9df30daf38aa7d7038b37d8e5687605",
              "waymo_uda_pv_rcnn_plusplus_resnet_centerhead_4xyzt_allcls.pth"),
    ModelFile(_FT.format(h="anchorhead"),
              "714cf21b656e80018b1f1d862fc9420750245fe8928c06930e92fa39b68c4f6f", None),
    ModelFile(_FT.format(h="centerhead"),
              "153059677911c338d8eddd5a67dfaf8f5860d7c4d3e5c2046b4775c9d9147269", None),
]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _problem(path: Path, want: str) -> Optional[str]:
    """None if `path` is a readable file with the expected hash, else what is wrong."""
    if not path.is_file():                     # also a dangling symlink or a directory
        return "missing"
    return None if sha256(path) == want else "wrong checksum"


def check(ms3d_root: str, files: Optional[List[ModelFile]] = None) -> List[str]:
    """One line per file that is missing or has the wrong checksum; [] = all good."""
    out = []
    for f in FILES if files is None else files:
        p = _problem(Path(ms3d_root) / f.dest, f.sha256)
        if p:
            who = "the MS3D author's Waymo models" if f.source else "our fine-tuned checkpoints"
            out.append(f"{p}: {f.dest}  ({who})")
    return out


def install(waymo_dir: str, ms3d_root: str, files: Optional[List[ModelFile]] = None) -> List[str]:
    """Copy the Waymo files into the MS3D checkout under the names the pipeline
    expects. Every source is checksummed before anything is written, and a
    destination that already holds different content is never overwritten.
    Returns the destinations written."""
    src_root, dst_root = Path(waymo_dir), Path(ms3d_root)
    if not src_root.is_dir():
        raise FileNotFoundError(f"{waymo_dir} is not a directory")
    if not dst_root.is_dir():
        raise FileNotFoundError(f"MS3D checkout {ms3d_root} not found — run `git submodule update --init`")
    todo, errors = [], []
    for f in (f for f in (FILES if files is None else files) if f.source):
        src, dst = src_root / f.source, dst_root / f.dest
        p = _problem(src, f.sha256)
        if p:
            errors.append(f"source {p}: {src}")
        elif os.path.lexists(dst):
            if _problem(dst, f.sha256):
                errors.append(f"refusing to overwrite {dst}: it exists with different content")
        else:
            todo.append((src, dst))
    if errors:
        raise ValueError("nothing was installed:\n  " + "\n  ".join(errors))
    for src, dst in todo:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return [str(dst) for _, dst in todo]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lidar_gt.model_zoo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ms3d-root", default="LIDAR_Groundtruth/third_party/MS3D")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("install").add_argument("waymo_dir")
    sub.add_parser("check")
    a = ap.parse_args(argv)
    if a.cmd == "install":
        try:
            for d in install(a.waymo_dir, a.ms3d_root):
                print(f"installed {d}")
        except (FileNotFoundError, ValueError) as e:
            print(e, file=sys.stderr)
            return 1
    problems = check(a.ms3d_root)
    for p in problems:
        print(p, file=sys.stderr)
    if not problems:
        print(f"all {len(FILES)} model files present and verified")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
