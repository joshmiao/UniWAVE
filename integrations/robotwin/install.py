#!/usr/bin/env python3
"""Clone the pinned RoboTwin source and apply the small native evaluator patch."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

COMMIT='bf44be51cf5717a5595ce59447f2cf5263d2aa95'
UPSTREAM='https://github.com/RoboTwin-Platform/RoboTwin.git'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--xpolicylab-root',type=Path)
    args=parser.parse_args()
    destination=args.destination.expanduser().absolute()
    if destination.exists():raise FileExistsError('Use a new directory: '+str(destination))
    subprocess.run(['git','clone','--filter=blob:none','--no-checkout',UPSTREAM,str(destination)],check=True)
    subprocess.run(['git','-C',str(destination),'checkout','--detach',COMMIT],check=True)
    integration=Path(__file__).resolve().parent
    patch=integration/'patches/native-evaluator.patch'
    subprocess.run(['git','-C',str(destination),'apply','--check',str(patch)],check=True)
    subprocess.run(['git','-C',str(destination),'apply',str(patch)],check=True)
    # A NumPy-only client can run inside the separate simulator environment.
    source=integration.parents[1]/'src/uniwave/evaluation/robotwin/remote_policy.py'
    policy=destination/'policy/uniwave_remote';policy.mkdir()
    shutil.copyfile(source,policy/'__init__.py')
    rollout=source.with_name('rollout.py')
    shutil.copyfile(rollout,destination/'policy/uniwave_rollout.py')
    if args.xpolicylab_root:
        client=args.xpolicylab_root/'policy/UniWAVE/robotwin_client.py'
        if not client.is_file():raise FileNotFoundError(client)
        policy=destination/'policy/uniwave_xpolicylab';policy.mkdir()
        shutil.copyfile(client,policy/'__init__.py')
    receipt={'upstream':UPSTREAM,'commit':COMMIT,'patch_sha256':hashlib.sha256(patch.read_bytes()).hexdigest(),
        'remote_client_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'rollout_sha256':hashlib.sha256(rollout.read_bytes()).hexdigest(),
        'dependencies_and_assets_installed':False}
    (destination/'uniwave_installation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(destination)
    print('Next: install the dedicated simulator environment and original assets as described in integrations/README.md#robotwin.')


if __name__=='__main__':main()
