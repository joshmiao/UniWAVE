"""Download selected public metric weights and verify their declared checksums."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--assets',nargs='+',choices=('lpips_alexnet_backbone','fvd_i3d400'),default=['lpips_alexnet_backbone','fvd_i3d400'])
    args=parser.parse_args(argv)
    manifest=json.loads(args.manifest.read_text());root=args.output.expanduser().resolve();receipts=[]
    for item in manifest['assets']:
        if item['id'] not in args.assets:continue
        path=root/item['path']
        if not path.resolve().is_relative_to(root):raise ValueError('Metric output path leaves destination')
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            partial=path.with_suffix(path.suffix+'.partial')
            try:
                with urllib.request.urlopen(item['url'],timeout=120) as response,partial.open('xb') as stream:
                    for block in iter(lambda:response.read(8<<20),b''):stream.write(block)
                digest=_sha(partial)
                _verify(digest,item)
                partial.rename(path)
            except BaseException:
                partial.unlink(missing_ok=True);raise
        digest=_sha(path);_verify(digest,item)
        receipts.append(dict(id=item['id'],path=str(path),sha256=digest,url=item['url']))
    (root/'download_receipt.json').write_text(json.dumps(receipts,indent=2)+'\n')


def _sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
    return digest.hexdigest()


def _verify(digest,item):
    expected=item.get('sha256') or item.get('sha256_prefix')
    if not expected or not digest.startswith(expected):raise ValueError('Metric checksum mismatch: '+item['id'])


if __name__=='__main__':main()
