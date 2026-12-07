"""CPU checks for public codec, data timing, geometry and cache boundaries."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from uniwave.representation.action_codec_factory import make_action_codec
from uniwave.representation.pointmap_geometry import compose_pointmap, decode_normalized_xyz
from uniwave.data.robodojo.dataset import episode_frame_indices, owned_output
from uniwave.data.robotwin.robotwin_adapter import URDFKinematics, NumericEpisodeReader, joint14_to_eef16, joint14_to_eef16_batched, transform
from uniwave.data.structural_relocation import relocation_context

ROOT = Path(__file__).resolve().parents[1]


class DataRepresentationTests(unittest.TestCase):
    def test_declared_workspaces_and_codec_roundtrip(self):
        torch.set_num_threads(2)
        for domain in ('robodojo', 'robotwin'):
            values = json.loads((ROOT / 'configs/data' / domain / 'renderer.json').read_text())
            codec = make_action_codec(values)
            self.assertEqual(codec.projections, ((0, 1), (1, 2), (2, 0)))
            self.assertEqual(codec.pack_size, 4)
            arms = torch.zeros(1, 32, 2, 8)
            arms[..., :3] = (torch.tensor(values['bounds_min']) + torch.tensor(values['bounds_max'])) / 2
            arms[..., 3] = 1
            arms[..., 7] = .35
            actions = arms.flatten(-2)
            images = codec.encode_video(actions[:, 0], actions)
            self.assertEqual(tuple(images.shape), (1, 3, 9, 384, 320))
            decoded = codec.decode_video(images)
            self.assertEqual(tuple(decoded.shape), (1, 32, 16))
            self.assertLess(float((decoded - actions).abs().max()), .005)
            self.assertTrue(torch.equal(images[..., 318:], -torch.ones_like(images[..., 318:])))
            with self.assertRaises(ValueError):
                make_action_codec(dict(values, bounds_min=[[1,1,1],[1,1,1]]))
            with self.assertRaises(ValueError):
                make_action_codec(dict(codec.metadata(), version=999), require_metadata=True)

    def test_tail_is_clamped_but_padding_preserved(self):
        indices, mask = episode_frame_indices(5, 3, [0, 4, 8])
        np.testing.assert_array_equal(indices, [3, 4, 4])
        np.testing.assert_array_equal(mask, [False, True, True])
        with self.assertRaises(ValueError):
            episode_frame_indices(5, 5, [0])

    def test_pointmap_local_depth_and_invalid_pixels(self):
        contract = json.loads((ROOT/'configs/data/robodojo/pointmap.json').read_text())
        depth = np.full((480, 640), 1000, dtype=np.uint16)
        depth[0, 0] = 0
        k = np.array([[500.,0,320],[0,500.,240],[0,0,1.]])
        pm = compose_pointmap({c: depth for c in contract['cameras']}, {c: k for c in contract['cameras']}, contract)
        self.assertEqual(pm.shape, (3,384,320))
        xyz = decode_normalized_xyz(pm, contract)
        np.testing.assert_allclose(xyz[:,0,0], [0,0,0], atol=1e-6)
        np.testing.assert_allclose(xyz[2,20,20], 1, atol=1e-6)
        self.assertTrue(np.isfinite(pm).all())

    def test_urdf_numeric_reader_preserves_shift_frame_and_gripper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            xml = ['<robot name="test"><link name="base"/>']
            arms=[]
            for side in ('left', 'right'):
                names=[]
                for j in range(6):
                    name=f'{side}{j}'; names.append(name)
                    parent='base' if j==0 else f'{side}_link{j-1}'
                    xml.append(f'<link name="{side}_link{j}"/><joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{side}_link{j}"/><origin xyz="0.1 0 0"/><axis xyz="0 0 1"/></joint>')
                arms.append(dict(joint_names=names,endpoint_link=f'{side}_link5',base_transform=transform((0,0,1)).tolist(),endpoint_transform=transform((0,0,.02)).tolist()))
            xml.append('</robot>'); urdf=root/'robot.urdf'; urdf.write_text(''.join(xml));fk=URDFKinematics(urdf)
            state=np.zeros((4,14),dtype=np.float32); state[:,0]=np.arange(4)*.1;state[:,6]=.25;state[:,13]=.75
            actions=np.concatenate([state[1:],state[-1:]])
            path=root/'episode.parquet';pq.write_table(pa.table({'observation.state':state.tolist(),'action':actions.tolist(),'timestamp':np.arange(4)*.02}),path)
            stat=path.stat();reader=NumericEpisodeReader(path,fk,arms,expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),expected_stat=[stat.st_size,stat.st_mtime_ns])
            np.testing.assert_allclose(joint14_to_eef16(state,fk,arms),joint14_to_eef16_batched(state,fk,arms),atol=1e-6)
            np.testing.assert_allclose(reader.eef_state[0,:3],[.6,0,1.02],atol=1e-6)
            np.testing.assert_allclose(reader.eef_state[0,3:7],[1,0,0,0],atol=1e-6)
            window=reader.window(2)
            np.testing.assert_allclose(window['action'][0],reader.eef_state[3])
            np.testing.assert_allclose(window['action'][:,[7,15]],np.tile([.25,.75],(32,1)))
            self.assertEqual(int(window['action_is_pad'].sum()),30)
            with self.assertRaises(ValueError):NumericEpisodeReader(path,fk,arms,expected_sha256='0'*64)

    def test_portable_protocol_resolves_local_assets_and_checks_sha(self):
        from uniwave.data.robotwin.robotwin_adapter import read_target_protocol
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            refs = []
            for name, data in [('config.yml', b'arm: test'), ('robot.urdf', b'<robot/>')]:
                (root / name).write_bytes(data)
                refs.append({'path': name, 'sha256': hashlib.sha256(data).hexdigest()})
            refs.append({'path': 'upstream_provenance.cpp', 'sha256': '0' * 64})
            path = root / 'protocol.json'
            original = json.dumps({'reference_files': refs, 'arms': []})
            path.write_text(original)
            loaded = read_target_protocol(path)
            self.assertEqual(loaded['reference_files'][1]['path'], str(root / 'robot.urdf'))
            self.assertEqual(path.read_text(), original)
            (root / 'robot.urdf').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Official embodiment source changed'):
                read_target_protocol(path)

    def test_clean_mapping_validates_task_source_and_rejects_before_publish(self):
        from uniwave.data.robotwin.robotwin_selection import load_task_mapping
        from scripts.data.prepare_robotwin import selection
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tasks = {f'task_{i}': {'episode_start': i, 'episode_end': i} for i in range(50)}
            task_path = root / 'task_map.json'
            task_path.write_text(json.dumps({'tasks': tasks}))
            rows = [{'episode_index': i, 'length': 2} for i in range(50)]
            mapping = {'task_map': {'path': task_path.name, 'sha256': hashlib.sha256(task_path.read_bytes()).hexdigest()},
                       'tasks': [{'task': name, 'task_episode_start': row['episode_start'], 'task_episode_end': row['episode_end']} for name, row in tasks.items()]}
            path = root / 'mapping.json'; path.write_text(json.dumps(mapping))
            self.assertEqual(load_task_mapping(path, rows)[49], 'task_49')
            mapping['tasks'][0]['task_episode_end'] = 1
            path.write_text(json.dumps(mapping))
            with self.assertRaisesRegex(ValueError, 'ranges differ'):
                load_task_mapping(path, rows)
            path.write_text('{}')
            parent = root / 'parent.json'; parent.write_text(json.dumps({'episodes': rows}))
            ids = root / 'ids.json'; ids.write_text('[0]')
            output = root / 'selection.json'
            with self.assertRaisesRegex(ValueError, 'Task mapping requires'):
                selection(SimpleNamespace(episode_ids=ids, parent_source=parent, mapping_source=path, output=output))
            self.assertFalse(output.exists())
        released = ROOT / 'configs/data/robotwin'
        ids = json.loads((released / 'clean_episode_ids.json').read_text())
        rows = [{'episode_index': i} for i in range(27500)]
        self.assertEqual(len(load_task_mapping(released / 'clean_mapping.json', rows, clean_episode_ids=ids)), 27500)
        with self.assertRaisesRegex(ValueError, 'Clean IDs differ'):
            load_task_mapping(released / 'clean_mapping.json', rows, clean_episode_ids=ids[:-1])

    def test_cnn_ratio_sampler_resume_preserves_exposure(self):
        from scripts.representation.ratio_batches import RatioSampler
        original = RatioSampler([[7, 4], [3, 2]], 8, 17, [50, 5])
        original.next_batch()
        original.next_batch()
        resumed = RatioSampler([[7, 4], [3, 2]], 8, 17, [50, 5], original.state_dict())
        def flatten(batch):
            if batch is None:
                return None
            return [(source, shard, ids.tolist()) for source, shard, ids in batch]
        while True:
            a, b = original.next_batch(), resumed.next_batch()
            self.assertEqual(flatten(a), flatten(b))
            if a is None:
                break
        self.assertEqual(original.seen, [50, 5])
        self.assertEqual(resumed.seen, [50, 5])

    def test_explicit_output_and_old_receipts_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(owned_output(Path(temp)/'output'),Path(temp)/'output')
        with patch.dict('os.environ', {'UNIWAVE_STRUCTURE_RELOCATION_RECEIPT':'old.json'}):
            with self.assertRaisesRegex(ValueError,'regenerate'):relocation_context()


if __name__ == '__main__':
    unittest.main()
