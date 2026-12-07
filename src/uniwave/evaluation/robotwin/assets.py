"""Bind original ALOHA assets into cuRobo and verify simulator/FK agreement on CPU."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import yaml

# These small identities bind the actually evaluated embodiment; assets stay upstream.
EMBODIMENT_SHA256={
    'config.yml':'a4f043d2d4b44cca5ec47fb498a3194da3f87ff9530dcbfdcee1539a44423d57',
    'curobo_left.yml':'691e6ae5754c8cdff72beb164ce0d68353a59a6726fc40d8cc3a3c517307d2e2',
    'curobo_right.yml':'bb36435359fb4a895b9ecef63affb4621beb12fc391812acadb7ef649ecc7efd',
    'collision_aloha_left.yml':'19e21fbba8b6657ffc6d405ac53b277902ce118821b818aa77aad2e0b0d7f83d',
    'collision_aloha_right.yml':'d22850769a5c28fec35434e12ffb597837853cb4dd916b74969e6e615faf5cdd',
    'urdf/arx5_description_isaac.urdf':'097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a',
    'srdf/arx5_description_isaac.srdf':'ee5669f617d1d4806998da3ab890bc487d0eba06692f4b5498ac3d5c5fccff66',
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _locations(root):
    root=Path(root).resolve(strict=True)
    embodiment=root/'assets/embodiments/aloha-agilex'
    content=root/'envs/curobo/src/curobo/content'
    return root,embodiment,content/'assets',content/'configs/robot'


def bind_native_assets(root):
    """Create only missing relative resource links; never modify collision geometry."""
    root,robot,assets,configs=_locations(root)
    for name,expected in EMBODIMENT_SHA256.items():
        if sha(robot/name)!=expected:raise ValueError('Unrecognized embodiment asset: '+name)
    bindings={assets/'urdf/arx5_description_isaac.urdf':robot/'urdf/arx5_description_isaac.urdf',
        assets/'urdf/aloha_maniskill_sim/meshes':robot/'urdf/aloha_maniskill_sim/meshes',
        configs/'collision_aloha_left.yml':robot/'collision_aloha_left.yml',
        configs/'collision_aloha_right.yml':robot/'collision_aloha_right.yml'}
    for destination,source in bindings.items():
        if not source.exists():raise FileNotFoundError(source)
        if destination.exists() or destination.is_symlink():
            if destination.resolve()!=source.resolve():raise FileExistsError('Conflicting cuRobo resource: '+str(destination))
            continue
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.symlink_to(os.path.relpath(source,destination.parent),target_is_directory=source.is_dir())
    return {str(k.relative_to(root)):str(v.relative_to(root)) for k,v in bindings.items()}


def verify_native_assets(root,target_protocol):
    root,robot,assets,configs=_locations(root)
    for name,expected in EMBODIMENT_SHA256.items():
        if sha(robot/name)!=expected:raise ValueError('Embodiment checksum differs: '+name)
    from uniwave.data.robotwin.robotwin_adapter import read_target_protocol
    protocol=read_target_protocol(target_protocol)
    cfg=yaml.safe_load((robot/'config.yml').read_text());native=robot/cfg['urdf_path']
    if sha(native)!=protocol['reference_files'][1]['sha256'] or sha(robot/'config.yml')!=protocol['reference_files'][0]['sha256']:
        raise ValueError('Simulator embodiment differs from the model FK target protocol')
    registry=yaml.safe_load((root/'task_config/_embodiment_config.yml').read_text())
    if (root/registry['aloha-agilex']['file_path']).resolve()!=robot.resolve():raise ValueError('Native embodiment registry differs')
    files=[native,robot/cfg['srdf_path']]
    for name in ('demo_clean','demo_randomized'):
        task=yaml.safe_load((root/f'task_config/{name}.yml').read_text())
        if task['embodiment']!=['aloha-agilex']:raise ValueError('Expected native ALOHA embodiment')
    for i,side in enumerate(('left','right')):
        kin=yaml.safe_load((robot/f'curobo_{side}.yml').read_text())['robot_cfg']['kinematics']
        planner=assets/kin['urdf_path'];spheres=configs/kin['collision_spheres']
        if kin['asset_root_path'] is not None or kin['ee_link']!=protocol['arms'][i]['endpoint_link']:
            raise ValueError('Planner/FK endpoint binding differs')
        if cfg['arm_joints_name'][i]!=protocol['arms'][i]['joint_names']:raise ValueError('Planner/FK joint order differs')
        if sha(planner)!=sha(native):raise ValueError('Planner URDF differs from simulator/FK')
        if not yaml.safe_load(spheres.read_text())['collision_spheres']:raise ValueError('Missing collision sphere geometry')
        files.extend([planner,spheres])
    meshes=set()
    for urdf in (native,assets/'urdf/arx5_description_isaac.urdf'):
        for node in ET.parse(urdf).findall('.//mesh'):
            mesh=urdf.parent/node.attrib['filename']
            if not mesh.is_file():raise FileNotFoundError('Missing URDF mesh: '+str(mesh))
            meshes.add(str(mesh.resolve()))
    return dict(status='CPU_ASSET_BINDINGS_PASS',robotwin_root=str(root),unique_meshes=len(meshes),
        files={str(p.relative_to(root)):sha(p) for p in files},simulator_executed=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robotwin-root',type=Path,required=True)
    parser.add_argument('--target-protocol',type=Path,required=True)
    parser.add_argument('--bind',action='store_true')
    args=parser.parse_args(argv)
    if args.bind:bind_native_assets(args.robotwin_root)
    print(json.dumps(verify_native_assets(args.robotwin_root,args.target_protocol),indent=2))


if __name__=='__main__':main()
