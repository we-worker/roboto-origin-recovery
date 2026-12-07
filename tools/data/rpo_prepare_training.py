"""Recreate the ROBOTO ORIGIN training sets from locally retargeted LAFAN1."""
import argparse
import json
from pathlib import Path

import numpy as np

MANIFESTS = Path(__file__).resolve().parents[2] / "manifests/rpo"
POSE = ("joint_pos", "body_pos_w", "body_quat_w")
VELOCITY = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")


def link_clip(source, output):
    if output.is_symlink() and output.resolve() == source.resolve():
        return
    output.symlink_to(source.resolve())


def prepare(data_root):
    full = data_root / "roboto-origin-lafan1"
    full_clips = sorted(full.glob("*.npz"))
    if len(full_clips) != 77:
        raise ValueError(f"Expected 77 LAFAN1 clips in {full}, found {len(full_clips)}")
    early = data_root / "roboto-origin-recovery-train"
    g1 = data_root / "roboto-origin-g1-getup"
    for output, name in ((early, "recovery-train"), (g1, "g1-getup")):
        output.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((MANIFESTS / f"{name}.json").read_text())
        for clip in manifest["clips"]:
            target = output / clip["file"]
            if name == "recovery-train":
                source = full / clip["source"]
                if "frames" not in clip:
                    link_clip(source, target)
                    continue
                start, end = clip["frames"]
                frames = slice(start, end + 1)
                hold = 0
            else:
                source = full / Path(clip["original_bvh"]).with_suffix(".npz")
                start, end, hold = (clip[key] for key in ("start_frame", "end_frame_exclusive", "hold_frames"))
                frames = np.minimum(np.arange(start, end + hold), end - 1)
            with np.load(source) as motion:
                arrays = {key: motion[key][frames] if key in POSE + VELOCITY else motion[key]
                          for key in motion.files}
            if hold:
                for key in VELOCITY:
                    arrays[key][-hold:] = 0
                positions = arrays["body_pos_w"]
                positions[..., :2] -= positions[:1, :1, :2].copy()
            partial = target.with_suffix(".npz.part")
            with partial.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            partial.replace(target)
    for extras, name in ((early, "roboto-origin-lafan1-train"), (g1, "roboto-origin-final-train")):
        joint_set = data_root / name
        joint_set.mkdir(parents=True, exist_ok=True)
        for source in [*full_clips, *sorted(extras.glob("getup_*.npz"))]:
            link_clip(source, joint_set / source.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    prepare(parser.parse_args().data_root)
