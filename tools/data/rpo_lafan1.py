"""Convert original LAFAN1 BVH files to 50 Hz ROBOTO ORIGIN tracking motions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.spatial import ConvexHull

from prep_motions import convert, resample

REPO = Path(__file__).resolve().parents[2]


def configure_gmr(path):
    sys.path[:0] = [str(path), str(path / ".deps")]


FPS = 50


def convert_clip(source, destination, gmr):
    configure_gmr(gmr)
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    with source.open() as stream:
        for line in stream:
            if line.lstrip().startswith('Frames:'):
                source_frames = int(line.split(':', 1)[1])
                source_fps = round(1 / float(next(stream).split(':', 1)[1]))
                break
        else:
            raise ValueError(f'Missing frame count in {source.name}')
    frames, height = load_bvh_file(str(source), 'lafan1')
    if len(frames) != source_frames or source_fps != 30:
        raise ValueError(f'Unexpected frame count or frame rate in {source.name}')
    solver = GeneralMotionRetargeting('bvh_lafan1', 'rpo', height, verbose=False)
    model = solver.model
    data = mj.MjData(model)
    assert (model.nq, model.nbody) == (30, 25)
    joint_ids = np.argsort(model.jnt_qposadr)[1:]
    joints = np.array([model.joint(int(i)).name for i in joint_ids])
    bodies = np.array([model.body(i).name for i in range(1, model.nbody)])
    assert bodies[0] == 'base_link'
    qpos = resample(np.stack([solver.retarget(frame).copy() for frame in frames]), source_fps, FPS)
    dots = np.sum(qpos[1:, 3:7] * qpos[:-1, 3:7], axis=1)
    qpos[1:, 3:7] *= np.cumprod(np.where(dots < 0, -1, 1))[:, None]
    qpos[:, :2] -= qpos[0, :2].copy()
    lower, upper = model.jnt_range[joint_ids].T
    overshoot = max(float(np.max(lower - qpos[:, 7:])), float(np.max(qpos[:, 7:] - upper)), 0.)
    if overshoot > .001:
        raise ValueError(f'Joint limit exceeded by {overshoot:.6f} rad')
    np.clip(qpos[:, 7:], lower, upper, out=qpos[:, 7:])

    hulls = {}
    for geom in np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_MESH):
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        hulls[geom] = vertices[ConvexHull(vertices).vertices]
    floor = np.empty(len(qpos))
    for index, pose in enumerate(qpos):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        floor[index] = min(data.geom_xpos[g, 2] + np.min(v @ data.geom_xmat[g, 6:]) for g, v in hulls.items())
    envelope = maximum_filter1d(np.maximum(0, .001 - floor), size=9, mode='nearest')
    lift = uniform_filter1d(envelope, size=9, mode='nearest')
    assert np.min(floor + lift) >= .00099
    qpos[:, 2] += lift
    motion = convert(qpos, model, FPS)
    assert motion['joint_pos'].shape == (len(qpos), 23)
    assert motion['body_quat_w'].shape == (len(qpos), 24, 4)
    assert all(np.isfinite(value).all() for value in motion.values())
    np.testing.assert_allclose(np.linalg.norm(motion['body_quat_w'], axis=-1), 1, atol=1e-6)
    motion.update(joint_names=joints, dof_names=joints, body_names=bodies)
    result = destination / (source.stem + '.npz')
    partial = result.with_suffix('.npz.part')
    with partial.open('wb') as stream:
        np.savez_compressed(stream, **motion)
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    partial.replace(result)
    return dict(file=result.name, source_file=source.name, source_sha256=digest,
                source_frames=source_frames, source_fps=source_fps, frames=len(qpos), fps=FPS,
                duration_s=(len(qpos) - 1) / FPS, maximum_floor_lift_m=round(float(lift.max()), 4),
                peak_abs_joint_velocity_rad_s=round(float(np.abs(motion['joint_vel']).max()), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--gmr', type=Path, default=REPO.parent / 'GMR-RoboParty')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    sources = sorted(args.source.glob('*.bvh'))
    if not sources:
        parser.error(f'No BVH files in {args.source}')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if not (args.gmr / 'assets/rpo/rpo.xml').is_file():
        parser.error(f'No ROBOTO ORIGIN MJCF in {args.gmr}')
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        'robot': 'RoboParty ROBOTO ORIGIN', 'robot_id': 'rpo',
        'gmr_config': 'general_motion_retargeting/ik_configs/bvh_lafan1_to_rpo.json',
        'robot_model': 'assets/rpo/rpo.xml',
        'schema': 'MuJoCo MJCF joint and body order, root at body 0, wxyz quaternions, SI units',
        'ground_adjustment': 'Per-frame support-envelope lift using the official robot meshes.',
    }
    entries = {entry['source_file']: entry for entry in manifest.get('clips', [])}
    pending = []
    for source in sources:
        entry = entries.get(source.name)
        if entry and (args.out / entry['file']).is_file():
            with source.open('rb') as stream:
                if entry['source_sha256'] == hashlib.file_digest(stream, 'sha256').hexdigest():
                    continue
        pending.append(source)
    print(f'{len(sources) - len(pending)}/{len(sources)} verified, {len(pending)} pending', flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(convert_clip, source, args.out, args.gmr.resolve()): source for source in pending}
        for job in as_completed(futures):
            source = futures[job]
            try:
                entry = job.result()
            except Exception as error:
                print(f'{source.name}: {error}', file=sys.stderr, flush=True)
                failures.append(source.name)
                continue
            entries[source.name] = entry
            manifest['clips'] = [entries[name] for name in sorted(entries)]
            scratch = manifest_path.with_suffix('.json.part')
            scratch.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            scratch.replace(manifest_path)
            print(f'{source.name}: {entry["frames"]} frames', flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} conversion errors: {", ".join(failures)}')
    print(f'{len(sources)}/{len(sources)} complete', flush=True)


if __name__ == '__main__':
    main()
