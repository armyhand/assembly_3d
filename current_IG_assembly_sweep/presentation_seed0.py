"""Replay recorded seed-0 contact exploration without modifying the original source."""
import argparse
import ast
import copy
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(os.path.abspath(__file__)).parent
SOURCE = HERE / 'current_IG_assembly_sweep.py'
WORKSPACE = HERE.parent
os.environ.setdefault('MPLCONFIGDIR', str(WORKSPACE / '.matplotlib'))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
sys.path.insert(0, str(WORKSPACE / '.animation_deps'))

import numpy as np
from scipy.spatial.transform import Rotation

TRACE = HERE / 'seed0_presentation_trace.json.gz'


def load_model():
    spec = importlib.util.spec_from_file_location('presentation_original_model', str(SOURCE))
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


def digest():
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def defaults():
    result = {}
    for node in ast.walk(ast.parse(SOURCE.read_text(encoding='utf-8-sig'))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == 'add_argument' and node.args and isinstance(node.args[0], ast.Str):
                for keyword in node.keywords:
                    if keyword.arg == 'default':
                        result[node.args[0].s] = ast.literal_eval(keyword.value)
    return result


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def snapshot(belief, located):
    keys = ['kind', 'pose', 'male', 'assembled', 'confirmed', 'section_confirmed',
            'surface_cost', 'score', 'rank', 'track', 'depth_unresolved', 'covariance']
    return copy.deepcopy(dict(
        points=belief.points, labels=belief.labels,
        estimates=[{key: item[key] for key in keys if key in item} for item in belief.estimates],
        tracks=[dict(center=track['center'], count=track['count'],
                     scores=[candidate['score'] for candidate in track['candidates']])
                for track in belief.tracks], completed=sorted(belief.completed), located=int(located),
        uncertainty=belief.last_uncertainty or dict(overall=1.0)))


def record(model, destination):
    started, source_hash, settings = time.monotonic(), digest(), defaults()
    trace = dict(version=1, source_sha256=source_hash, seed=0,
                 solid_count=settings['--solid-count'], budget=settings['--budget'], actions=[])
    active, originals = dict(action=None), []

    def patch(owner, name, replacement):
        originals.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def add_segment(command, phase, path, samples):
        path = np.asarray(path, float).reshape(-1, 6).copy()
        if not len(path):
            return
        contacts, cursor = [], 0
        for sample in samples:
            distances = np.linalg.norm(path[cursor:] - sample['executed_pose'], axis=1)
            matches = np.flatnonzero(distances <= 1e-6)
            if not len(matches):
                raise RuntimeError('A contact could not be aligned with its recorded motion')
            cursor += int(matches[0])
            if len(sample['points']):
                contacts.append(dict(index=cursor, points=np.asarray(sample['points']).copy()))
        active['action']['segments'].append(dict(
            phase=phase, kind=int(command['kind']), female=bool(command['female']),
            path=path, contacts=contacts))

    original_init = model.Scene_observation.__init__
    original_next = model.Policy.next
    original_query = model.Scene_observation._query_scene
    original_rotation = model.Scene_observation._explore_contact
    original_search = model.Scene_observation._search_contacts
    original_assembly = model.execute_assembly
    original_evaluate = model.evaluate

    def observed_init(instance, *args, **kwargs):
        original_init(instance, *args, **kwargs)
        trace['scene'] = copy.deepcopy(instance.scene)

    def observed_next(policy, step):
        if step == 0:
            trace['initial'] = snapshot(policy.belief, 0)
        command = original_next(policy, step)
        active['action'] = dict(step=step + 1, mode=command['mode'], kind=command['kind'],
                                female=command['female'], segments=[])
        trace['actions'].append(active['action'])
        return command

    def observed_query(instance, command):
        observation, audit = original_query(instance, command)
        add_segment(command, 'descent', [audit['start_pose'], observation['executed_pose']], [observation])
        return observation, audit

    def observed_rotation(instance, command, observation, audit, *args, **kwargs):
        result = original_rotation(instance, command, observation, audit, *args, **kwargs)
        if 'rotation_path' in result[0]:
            add_segment(command, 'rotation', result[0]['rotation_path'], result[0]['micro_observations'])
        return result

    def observed_search(instance, command, observation, audit):
        prior_count = len(observation.get('micro_observations', [])) + 1
        result = original_search(instance, command, observation, audit)
        add_segment(command, 'search', result[0]['search_path'], result[0]['micro_observations'][prior_count:])
        return result

    def observed_assembly(scene, command):
        success = original_assembly(scene, command)
        add_segment(command, 'spiral', command['spiral_path'], [])
        active['action']['success'] = bool(success)
        return success

    def observed_evaluate(belief, scene):
        result = original_evaluate(belief, scene)
        active['action']['state'] = snapshot(belief, result['located'])
        step = active['action']['step']
        if step % 5 == 0 or len(belief.completed) == 8:
            print('RECORD action={} located={}/8 assembled={}/8 points={}'.format(
                step, result['located'], len(belief.completed), len(belief.points)), flush=True)
        return result

    patch(model.Scene_observation, '__init__', observed_init)
    patch(model.Policy, 'next', observed_next)
    patch(model.Scene_observation, '_query_scene', observed_query)
    patch(model.Scene_observation, '_explore_contact', observed_rotation)
    patch(model.Scene_observation, '_search_contacts', observed_search)
    patch(model, 'execute_assembly', observed_assembly)
    patch(model, 'evaluate', observed_evaluate)
    try:
        result = model.run_one(0, solid_count=trace['solid_count'], budget=trace['budget'], visualize=False)
    finally:
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)
    assert digest() == source_hash, 'Original source changed'
    assert [action['step'] for action in trace['actions']] == list(range(1, len(trace['actions']) + 1))
    trace['result'] = {key: result[key] for key in [
        'completion', 'final_located', 'assembled_count', 'attempts', 'failures',
        'retained_points', 'max_penetration', 'max_boundary_residual', 'rotation_queries',
        'contact_search_queries', 'contact_search_translation']}
    trace['record_seconds'] = time.monotonic() - started
    with gzip.open(str(destination), 'wt', encoding='utf-8') as stream:
        json.dump(trace, stream, default=json_value, ensure_ascii=False)
    print('RECORDED {} actions -> {}'.format(len(trace['actions']), destination), flush=True)
    return trace


def read_trace(path):
    with gzip.open(str(path), 'rt', encoding='utf-8') as stream:
        trace = json.load(stream)
    if trace['source_sha256'] != digest():
        raise RuntimeError('Source differs from recording; use --record to record the current source')
    return trace


def interpolate_pose(start, end, fraction):
    start, end = np.asarray(start), np.asarray(end)
    first = Rotation.from_rotvec(start[3:])
    relative = Rotation.from_rotvec(end[3:]) * first.inv()
    vector = relative.as_rotvec()
    angle = np.linalg.norm(vector)
    if angle < 1e-8:
        return start + fraction * (end - start)
    axis = vector / angle
    matrix = relative.as_matrix()
    shift = end[:3] - matrix.dot(start[:3])
    axial_shift = axis * np.dot(axis, shift)
    pivot = np.linalg.lstsq(np.eye(3) - matrix, shift - axial_shift, rcond=1e-8)[0]
    partial = Rotation.from_rotvec(vector * fraction)
    center = partial.apply(start[:3] - pivot) + pivot + fraction * axial_shift
    return np.r_[center, (partial * first).as_rotvec()]


def segment_frames(segment, fps, speed):
    path = np.asarray(segment['path'], float)
    distances = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
    rotations = Rotation.from_rotvec(path[:, 3:])
    angles = (rotations[1:] * rotations[:-1].inv()).magnitude() if len(path) > 1 else np.array([])
    weights = distances / 40.0 + angles / 0.6
    cumulative = np.r_[0., np.cumsum(weights)]
    duration = max(0.25, min(5.0, cumulative[-1])) / speed
    count = max(2, int(math.ceil(duration * fps)))
    for moment in np.linspace(0., cumulative[-1], count):
        index = min(len(path) - 1, int(np.searchsorted(cumulative, moment, side='right') - 1))
        if index == len(path) - 1:
            pose = path[-1]
        else:
            fraction = (moment - cumulative[index]) / max(1e-15, cumulative[index + 1] - cumulative[index])
            pose = interpolate_pose(path[index], path[index + 1], fraction)
        yield pose, index


def timeline(trace, fps, speed):
    state = trace['initial']
    yield dict(step=0, state=state, action=None, segment=None, pose=None,
               phase='initial', measured=[], fresh=[], trail=[], hold=1.5, key=True)
    for action in trace['actions']:
        measured, recent, trail = [], [], []
        for segment in action['segments']:
            readout, trail = 0, []
            for pose, index in segment_frames(segment, fps, speed):
                fresh = []
                while readout < len(segment['contacts']) and segment['contacts'][readout]['index'] <= index:
                    fresh.extend(segment['contacts'][readout]['points'])
                    readout += 1
                measured.extend(fresh)
                if fresh:
                    recent = fresh
                trail.append(np.asarray(pose)[:3].copy())
                yield dict(step=action['step'], state=state, action=action, segment=segment,
                           pose=pose, phase=segment['phase'], measured=measured, fresh=recent,
                           trail=trail, hold=0., key=False)
        state = action['state']
        yield dict(step=action['step'], state=state, action=action, segment=segment,
                   pose=pose, phase='keyframe', measured=[], fresh=recent, trail=trail,
                   readouts=len(measured),
                   hold=(3.0 if action is trace['actions'][-1] else .35) / speed, key=True)


def export(model, trace, args):
    import imageio_ffmpeg
    from PIL import Image
    from presentation_view import Presentation
    renderer = Presentation(model, trace, args.width, args.height)
    destination = HERE / 'seed0_presentation.mp4'
    writer = imageio_ffmpeg.write_frames(str(destination), (args.width, args.height), fps=args.fps,
                                        codec='libx264', pix_fmt_out='yuv420p', quality=8,
                                        macro_block_size=2, output_params=['-movflags', '+faststart'])
    writer.send(None)
    keyframes, key_steps, key_video_frames, phases = [], [], [], {}
    count, started = 0, time.monotonic()
    last_report = started
    try:
        for frame in timeline(trace, args.fps, args.speed):
            pixels = renderer.draw(frame)
            repeats = max(1, int(round(frame['hold'] * args.fps)))
            if frame['key']:
                key_steps.append(frame['step'])
                key_video_frames.append(count)
                picture = Image.fromarray(pixels)
                picture.thumbnail((1120, 700), Image.LANCZOS)
                keyframes.append(picture.convert('P', palette=Image.ADAPTIVE, colors=256))
                if frame['step'] in [0, 1, 50, len(trace['actions'])]:
                    Image.fromarray(pixels).save(str(HERE / 'seed0_preview_{:03d}.png'.format(frame['step'])))
            for unused in range(repeats):
                writer.send(pixels)
                count += 1
                phases[frame['phase']] = phases.get(frame['phase'], 0) + 1
            if time.monotonic() - last_report > 20.:
                print('RENDER action={}/{} frames={} video={:.1f}s elapsed={:.1f}s'.format(
                    frame['step'], len(trace['actions']), count, count / args.fps, time.monotonic()-started), flush=True)
                last_report = time.monotonic()
    finally:
        writer.close()
        renderer.plt.close(renderer.figure)
    durations = [400] * len(keyframes)
    durations[0], durations[-1] = 1500, 3000
    gif = HERE / 'seed0_every_step.gif'
    keyframes[0].save(str(gif), save_all=True, append_images=keyframes[1:],
                      duration=durations, loop=0, disposal=2, optimize=False)
    assert key_steps == list(range(len(trace['actions']) + 1))
    assert digest() == trace['source_sha256']
    report = dict(source_sha256=digest(), source_unchanged=True, seed=0,
                  solid_count=trace['solid_count'], budget=trace['budget'], result=trace['result'],
                  mp4=str(destination), gif=str(gif), trace=str(args.trace),
                  width=args.width, height=args.height, fps=args.fps, speed=args.speed,
                  video_frames=count, duration_seconds=count / args.fps, phase_frames=phases,
                  keyframe_steps=key_steps, keyframe_video_indices=key_video_frames,
                  record_seconds=trace['record_seconds'], render_seconds=time.monotonic()-started)
    (HERE / 'seed0_presentation_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=json_value), encoding='utf-8')
    print('EXPORTED frames={} seconds={:.1f} -> {}'.format(count, count / args.fps, destination), flush=True)


def play(model, trace, args):
    import matplotlib.pyplot as plt
    from presentation_view import Presentation
    renderer = Presentation(model, trace, args.width, args.height)
    control = dict(paused=False, closed=False, advance=False)

    def keypress(event):
        if event.key == ' ':
            control['paused'] = not control['paused']
        elif event.key == 'right':
            control['advance'] = True
        elif event.key == 'escape':
            plt.close(renderer.figure)

    renderer.figure.canvas.mpl_connect('key_press_event', keypress)
    renderer.figure.canvas.mpl_connect('close_event', lambda event: control.update(closed=True))
    plt.show(block=False)
    for frame in timeline(trace, args.fps, args.speed):
        while control['paused'] and not control['closed'] and not control['advance']:
            plt.pause(.05)
        if control['closed']:
            break
        control['advance'] = False
        started = time.monotonic()
        renderer.draw(frame)
        delay = max(1. / args.fps, frame['hold']) - (time.monotonic() - started)
        deadline = time.monotonic() + max(.001, delay)
        while time.monotonic() < deadline and not control['closed']:
            plt.pause(min(.05, max(.001, deadline-time.monotonic())))
    if not control['closed']:
        plt.show(block=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true', help='Rerun seed 0 and replace the recording')
    parser.add_argument('--record-only', action='store_true')
    parser.add_argument('--export', action='store_true', help='Export MP4 and one-keyframe-per-action GIF')
    parser.add_argument('--preview', type=int, help='Render one action state as PNG')
    parser.add_argument('--trace', type=Path, default=TRACE)
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--speed', type=float, default=2.)
    parser.add_argument('--width', type=int, default=1600)
    parser.add_argument('--height', type=int, default=1000)
    args = parser.parse_args()
    if args.fps <= 0 or args.speed <= 0 or min(args.width, args.height) < 400 or args.width % 2 or args.height % 2:
        parser.error('fps/speed must be positive; dimensions must be even and >= 400')
    import matplotlib
    matplotlib.use('Agg' if args.export or args.preview is not None or args.record_only else 'TkAgg')
    model = load_model()
    trace = record(model, args.trace) if args.record or not args.trace.exists() else read_trace(args.trace)
    if args.record_only:
        return
    if args.preview is not None:
        if not 0 <= args.preview <= len(trace['actions']):
            parser.error('Preview step is outside the recorded range')
        from presentation_view import Presentation
        from PIL import Image
        renderer = Presentation(model, trace, args.width, args.height)
        for frame in timeline(trace, args.fps, args.speed):
            if frame['key'] and frame['step'] == args.preview:
                Image.fromarray(renderer.draw(frame)).save(str(HERE / 'seed0_preview_{:03d}.png'.format(args.preview)))
                break
        renderer.plt.close(renderer.figure)
    elif args.export:
        export(model, trace, args)
    else:
        play(model, trace, args)


if __name__ == '__main__':
    main()
