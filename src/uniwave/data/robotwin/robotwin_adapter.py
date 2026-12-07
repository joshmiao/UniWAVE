"""CPU adapter primitives. Dataset/embodiment binding must be reviewed separately."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
VIDEO_OFFSETS = np.arange(0, 33, 4)



def read_target_protocol(path):
    """Resolve embodiment references beside the protocol and verify runtime bytes.

    The first two references are the embodiment configuration and URDF. Later
    references record upstream implementation provenance and are not runtime assets.
    Resolution never rewrites the protocol file or its original SHA identity.
    """
    protocol_path = Path(path).resolve()
    protocol = json.loads(protocol_path.read_text())
    references = protocol.get('reference_files', [])
    if len(references) < 2:
        raise ValueError('Target protocol requires embodiment configuration and URDF')
    for index, reference in enumerate(references):
        reference_path = Path(reference['path'])
        if not reference_path.is_absolute():
            reference_path = protocol_path.parent / reference_path
        reference['path'] = str(reference_path.resolve())
        if index < 2:
            actual = hashlib.sha256(reference_path.read_bytes()).hexdigest()
            if actual != reference['sha256']:
                raise ValueError('Official embodiment source changed: ' + reference_path.name)
    return protocol


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    value[:3, 3] = xyz
    return value


class URDFKinematics:
    """Named-joint URDF FK; returns link frames, never assumes a simulator EE frame."""
    def __init__(self, path):
        robot = ET.parse(path).getroot()
        self.joints = {}
        self.by_child = {}
        for item in robot.findall('joint'):
            origin = item.find('origin')
            read = lambda key, default: np.fromstring(origin.get(key, default) if origin is not None else default, sep=' ')
            joint = {'name': item.get('name'), 'type': item.get('type'),
                     'parent': item.find('parent').get('link'),
                     'child': item.find('child').get('link'),
                     'origin': transform(read('xyz', '0 0 0'), read('rpy', '0 0 0'))}
            axis = item.find('axis')
            joint['axis'] = np.fromstring(axis.get('xyz', '1 0 0') if axis is not None else '1 0 0', sep=' ')
            mimic = item.find('mimic')
            joint['mimic'] = dict(mimic.attrib) if mimic is not None else None
            if joint['child'] in self.by_child:
                raise ValueError('URDF child has more than one parent')
            self.joints[joint['name']] = joint
            self.by_child[joint['child']] = joint
        self.links = {item.get('name') for item in robot.findall('link')}

    def link_pose(self, link, qpos, base):
        if link not in self.links:
            raise ValueError(f'Unknown URDF link: {link}')
        chain, seen = [], set()
        while link in self.by_child:
            if link in seen:
                raise ValueError('URDF cycle')
            seen.add(link)
            joint = self.by_child[link]
            chain.append(joint)
            link = joint['parent']
        value = np.asarray(base, dtype=np.float64).copy()
        if value.shape != (4, 4) or not np.isfinite(value).all():
            raise ValueError('Expected finite base transform')
        for joint in reversed(chain):
            value = value @ joint['origin']
            if joint['type'] == 'fixed':
                continue
            mimic = joint['mimic']
            key = mimic['joint'] if mimic else joint['name']
            if key not in qpos:
                raise ValueError(f'Missing joint position: {key}')
            angle = float(qpos[key])
            if mimic:
                angle = angle * float(mimic.get('multiplier', 1)) + float(mimic.get('offset', 0))
            if not np.isfinite(angle):
                raise ValueError('Nonfinite joint position')
            axis = joint['axis']
            norm = np.linalg.norm(axis)
            if norm <= 0:
                raise ValueError('Invalid joint axis')
            axis = axis / norm
            motion = np.eye(4)
            if joint['type'] in ('revolute', 'continuous'):
                motion[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            elif joint['type'] == 'prismatic':
                motion[:3, 3] = axis * angle
            else:
                raise ValueError(f'Unsupported joint type: {joint["type"]}')
            value = value @ motion
        return value


def joint14_to_eef16(values, fk, arms):
    """World xyz+wxyz+gripper per arm, with explicit child-link-to-EE transforms.

    `arms` contains exactly left/right joint_names, endpoint_link, base_transform,
    and endpoint_transform. The latter incorporates simulator joint-frame,
    global/delta rotation and EE/TCP offset; it must not be silently identity.
    The pinned Robot reads drive targets. Source action is the next sampled
    drive target; FK produces an EEF target, not a measured/live EEF pose.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] != 14 or not np.isfinite(values).all():
        raise ValueError('Expected finite joint14 values')
    if len(arms) != 2 or np.any((values[..., [6, 13]] < 0) | (values[..., [6, 13]] > 1)):
        raise ValueError('Expected two arms and gripper in [0,1]')
    result = []
    for row in values.reshape(-1, 14):
        output = []
        for i, arm in enumerate(arms):
            names = arm['joint_names']
            if len(names) != 6 or len(set(names)) != 6:
                raise ValueError('Expected six unique named arm joints')
            frame = fk.link_pose(arm['endpoint_link'], dict(zip(names, row[i*7:i*7+6])), arm['base_transform'])
            endpoint = np.asarray(arm['endpoint_transform'], dtype=np.float64)
            if endpoint.shape != (4, 4) or not np.isfinite(endpoint).all():
                raise ValueError('Explicit finite endpoint transform required')
            frame = frame @ endpoint
            quaternion = Rotation.from_matrix(frame[:3, :3]).as_quat()  # xyzw
            quaternion = quaternion[[3, 0, 1, 2]]  # codec uses wxyz
            if quaternion[0] < 0:
                quaternion = -quaternion
            output.extend([*frame[:3, 3], *quaternion, row[i*7+6]])
        result.append(output)
    return np.asarray(result, dtype=np.float32).reshape(*values.shape[:-1], 16)


def window_indices(length, start, tail_policy='fastwam_repeat_last'):
    if tail_policy != 'fastwam_repeat_last':
        raise ValueError('Expected existing FastWAM repeat-last tail policy')
    if length < 1 or not 0 <= start < length:
        raise ValueError('Window start exceeds episode')
    image_requested = start + VIDEO_OFFSETS
    action_requested = np.arange(start, start+32)
    state_requested = np.arange(start, start+33)
    return {'video': np.minimum(image_requested, length-1),
            'commands': np.minimum(action_requested, length-1),
            'state': np.minimum(state_requested, length-1),
            'image_is_pad': image_requested >= length,
            'action_is_pad': action_requested >= length,
            'proprio_is_pad': state_requested >= length,
            'state_anchor': start, 'raw_fps': 50, 'video_fps': 12.5,
            'tail_policy': tail_policy}


def unpack_depth_rgb(rgb):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.shape[-1] != 3:
        raise ValueError('Expected uint8 RGB packed depth')
    return (rgb[..., 0].astype(np.uint16) << 8) | rgb[..., 1].astype(np.uint16)


def camera_xyz(depth_mm, intrinsics):
    """Native un-clipped camera-local XYZ metres; zero-depth invalid mask separate."""
    depth_mm = np.asarray(depth_mm)
    if depth_mm.ndim != 2 or depth_mm.dtype != np.uint16:
        raise ValueError('Expected native uint16 depth frame')
    h, w = depth_mm.shape
    if (w, h) != (intrinsics['width'], intrinsics['height']):
        raise ValueError('Depth grid differs from intrinsic grid')
    if not all(np.isfinite(intrinsics[key]) for key in ('fx', 'fy', 'cx', 'cy')) or intrinsics['fx'] <= 0 or intrinsics['fy'] <= 0:
        raise ValueError('Invalid camera intrinsics')
    z = depth_mm.astype(np.float32) / 1000
    v, u = np.mgrid[:h, :w]
    xyz = np.stack(((u-intrinsics['cx'])*z/intrinsics['fx'],
                    (v-intrinsics['cy'])*z/intrinsics['fy'], z), axis=-1).astype(np.float32)
    return xyz, depth_mm != 0


class NumericEpisodeReader:
    """One parquet read and FK pass per episode; windows reuse immutable arrays.

    Instantiate/cache this object per DataLoader worker. No global persistent
    cache and no inference of clean/random episode membership.
    """
    def __init__(self, parquet_path, fk, arms, *, expected_sha256=None, expected_stat=None, include_task_index=False):
        import pyarrow.parquet as pq
        import io,hashlib
        path=Path(parquet_path)
        if expected_sha256 is not None:
            st=path.stat();before=[st.st_size,st.st_mtime_ns];raw=path.read_bytes();st=path.stat()
            if (expected_stat is not None and before!=expected_stat) or before!=[st.st_size,st.st_mtime_ns] or hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Numeric source SHA/stat changed')
            input_source=io.BytesIO(raw)
        else:input_source=path
        table = pq.read_table(input_source, columns=['observation.state', 'action', 'timestamp'] + (['task_index'] if include_task_index else []),use_threads=False)
        if include_task_index:self.task_indices=np.asarray(table['task_index'].to_numpy(),dtype=np.int64)
        self.state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
        self.targets = np.asarray(table['action'].to_pylist(), dtype=np.float32)
        self.timestamps = np.asarray(table['timestamp'].to_pylist(), dtype=np.float64)
        if self.state.shape != (len(table), 14) or self.targets.shape != (len(table), 14):
            raise ValueError('Unexpected joint episode shape')
        if not np.allclose(np.diff(self.timestamps), .02, atol=2e-6, rtol=0):
            raise ValueError('Episode does not have declared50Hz timestamps')
        if not np.array_equal(self.targets[:-1],self.state[1:])or not np.array_equal(self.targets[-1],self.state[-1]):raise ValueError('Next drive-target shift differs')
        self.eef_state = joint14_to_eef16_batched(self.state, fk, arms)
        self.eef_targets = np.concatenate((self.eef_state[1:],self.eef_state[-1:]),axis=0)

    def window(self, start, tail_policy='fastwam_repeat_last'):
        indices = window_indices(len(self.state), start, tail_policy)
        return {'proprio': self.eef_state[indices['state']],
                'action': self.eef_targets[indices['commands']],
                'raw_joint_state': self.state[indices['state']],
                'raw_joint_action': self.targets[indices['commands']],
                'timestamps': self.timestamps[indices['state']], 'indices': indices,
                'image_is_pad': indices['image_is_pad'],
                'action_is_pad': indices['action_is_pad'],
                'proprio_is_pad': indices['proprio_is_pad'],
                'action_semantics': 'next_sampled_drive_target_to_world_EEF_target_wxyz; not measured_EEF'}


def read_numeric_window(episode_reader, start, tail_policy='fastwam_repeat_last'):
    """Slice an already-read/FK-adapted episode; no repeated parquet/FK work."""
    return episode_reader.window(start, tail_policy)


def joint14_to_eef16_batched(values, fk, arms):
    """Same named URDF/world endpoint as scalar FK, vectorized over one episode."""
    values=np.asarray(values,dtype=np.float64)
    if values.shape[-1]!=14 or not np.isfinite(values).all():raise ValueError('Expected finite joint14')
    if len(arms)!=2 or np.any((values[..., [6,13]]<0)|(values[..., [6,13]]>1)):raise ValueError('Gripper outside0..1')
    rows=values.reshape(-1,14);outputs=[]
    for side,arm in enumerate(arms):
        names=arm['joint_names'];link=arm['endpoint_link'];chain=[]
        if link not in fk.links or len(names)!=6 or len(set(names))!=6:raise ValueError('Invalid explicit arm binding')
        while link in fk.by_child:
            joint=fk.by_child[link];chain.append(joint);link=joint['parent']
        frames=np.broadcast_to(np.asarray(arm['base_transform'],dtype=np.float64),(len(rows),4,4)).copy();angles=dict(zip(names,rows[:,side*7:side*7+6].T))
        for joint in reversed(chain):
            frames=frames@joint['origin']
            if joint['type']=='fixed':continue
            mimic=joint['mimic'];key=mimic['joint']if mimic else joint['name']
            if key not in angles:raise ValueError('Missing named joint')
            angle=angles[key]
            if mimic:angle=angle*float(mimic.get('multiplier',1))+float(mimic.get('offset',0))
            axis=joint['axis']/np.linalg.norm(joint['axis']);motion=np.broadcast_to(np.eye(4),(len(rows),4,4)).copy()
            if joint['type']in('revolute','continuous'):motion[:,:3,:3]=Rotation.from_rotvec(angle[:,None]*axis).as_matrix()
            elif joint['type']=='prismatic':motion[:,:3,3]=angle[:,None]*axis
            else:raise ValueError('Unsupported joint type')
            frames=frames@motion
        frames=frames@np.asarray(arm['endpoint_transform'],dtype=np.float64);quat=Rotation.from_matrix(frames[:,:3,:3]).as_quat()[:,[3,0,1,2]];quat[quat[:,0]<0]*=-1
        outputs.append(np.concatenate((frames[:,:3,3],quat,rows[:,side*7+6,None]),axis=1))
    return np.concatenate(outputs,axis=1).astype(np.float32).reshape(*values.shape[:-1],16)
