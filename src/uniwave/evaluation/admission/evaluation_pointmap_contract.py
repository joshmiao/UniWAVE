"""Evaluation-only native RoboTwin profile; shared numeric checks remain unchanged."""
from collections.abc import Mapping
import json
from uniwave.representation.pointmap_geometry import validate_pointmap_contract as validate_dojo_contract
RT_PROFILE = {'depth_source': 'videos/chunk-{episode_chunk:03d}/observation.depth_ffv1.{camera}/episode_{episode_index:06d}.mkv', 'cameras': ['cam_high','cam_left_wrist','cam_right_wrist'], 'source_shape_hw': [240,320], 'intrinsics': 'meta/camera_intrinsics.json_native_grid'}
DOJO_PROFILE = {'depth_source': 'vision/{camera}/approximate_depths', 'cameras': ['cam_head','cam_left_wrist','cam_right_wrist'], 'source_shape_hw': [480,640], 'intrinsics': 'stored_hdf5_intrinsic_matrix_at_native_resolution'}
def validate_pointmap_contract(value):
 if not isinstance(value, Mapping) or value.get('depth_source') != RT_PROFILE['depth_source']:
  return validate_dojo_contract(value)
 original=json.loads(json.dumps(dict(value),allow_nan=False))
 for key,wanted in RT_PROFILE.items():
  if original.get(key)!=wanted:
   raise ValueError(f'Unsupported RoboTwin evaluation Point Map field {key}: {original.get(key)!r}')
 shared=dict(original);shared.update(DOJO_PROFILE)
 validated=validate_dojo_contract(shared);validated.update(RT_PROFILE)
 return validated
