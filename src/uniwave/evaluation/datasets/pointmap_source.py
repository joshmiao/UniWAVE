"""Shared evaluation input/visualization helper."""
import numpy as np
from uniwave.representation.pointmap_geometry import CAMERAS, SLOT_SHAPES, sampled_camera_xyz

def source_geometry(dataset, episode, start):
    """Raw GT is read only after inference; all coordinates remain unclipped."""
    if hasattr(dataset,'source_geometry'):
        return dataset.source_geometry(episode,start)
    frames = dataset.pointmap_frames
    handle, record = frames._handle(episode), frames.records[episode]
    xyz, valid = [], []
    indices,_=dataset.window_indices(episode,start,dataset.pointmap_contract['video_offsets'])
    for frame_index in indices:
        xs, masks = [], []
        for camera, shape in zip(CAMERAS, SLOT_SHAPES):
            value, mask = sampled_camera_xyz(handle[f'vision/{camera}/approximate_depths'][int(frame_index)],
                                             record['intrinsics'][camera], shape, dataset.pointmap_contract)
            xs.append(value); masks.append(mask)
        xyz.append(np.concatenate((xs[0], np.concatenate(xs[1:], axis=2)), axis=1))
        valid.append(np.concatenate((masks[0], np.concatenate(masks[1:], axis=1)), axis=0))
    return np.stack(xyz, axis=1), np.stack(valid)
