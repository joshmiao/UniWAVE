#!/usr/bin/env python3
"""Apply the pinned RoboTwin installer fixes only inside the selected Python environment."""
import importlib.util
from pathlib import Path
import sys


def package_file(package,relative):
    spec=importlib.util.find_spec(package)
    if spec is None or spec.origin is None:raise ImportError(package)
    path=Path(spec.origin).parent/relative
    if not path.resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError('Refusing to modify a package outside the selected simulator environment: '+str(path))
    return path


def replace(path,old,new):
    text=path.read_text()
    if new in text:return
    if old not in text:raise ValueError('Unrecognized simulator dependency version: '+str(path))
    backup=path.with_suffix(path.suffix+'.uniwave-original')
    if backup.exists():raise FileExistsError(backup)
    backup.write_text(text);path.write_text(text.replace(old,new))


def main():
    urdf=package_file('sapien','wrapper/urdf_loader.py')
    # UTF-8 parsing is the actual upstream installer edit. Preserve its SRDF and
    # collision behavior; no speculative parser or collision modifications.
    text=urdf.read_text()
    updated=text.replace('open(urdf_file, "r")','open(urdf_file, "r", encoding="utf-8")').replace('open(srdf_file, "r")','open(srdf_file, "r", encoding="utf-8")')
    if updated!=text:
        backup=urdf.with_suffix('.py.uniwave-original')
        if backup.exists():raise FileExistsError(backup)
        backup.write_text(text);urdf.write_text(updated)
    planner=package_file('mplib','planner.py')
    replace(planner,'if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:',
        'if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:')


if __name__=='__main__':main()
