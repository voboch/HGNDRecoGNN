"""Extract only SHA-confirmed development hit/link CSVs from local backups."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = ROOT / 'results/rapidity_export_20261117/s286_4525207/accepted'


def extract(archive, expected, output):
    outcomes = {}
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            key = tuple(Path(member.name).parts[-2:])
            if key not in expected:
                continue
            relative, digest = expected[key]
            buffer = tar.extractfile(member).read()
            calculated = sha256(buffer).hexdigest()
            if calculated == digest:
                path = output / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix('.tmp')
                temporary.write_bytes(buffer)
                temporary.replace(path)
                outcomes[relative] = {'sha256': digest, 'state': 'accepted'}
            elif relative not in outcomes:
                outcomes[relative] = {'expected_sha256': digest,
                                      'found_sha256': calculated, 'state': 'mismatch'}
    for relative, digest in expected.values():
        outcomes.setdefault(relative, {'expected_sha256': digest, 'state': 'absent'})
    print(archive.name, len(expected), sum(v['state']=='accepted' for v in outcomes.values()), flush=True)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--archives', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    by_tag = defaultdict(dict)
    for receipt in RECEIPTS.glob('*/*/*/receipt.json'):
        source = json.loads(receipt.read_bytes())
        content = source['content']
        tag, series, part = content.split('/')
        for kind in ('hits', 'vacs'):
            filename = f'{part}_{kind}.csv'
            by_tag[tag][series, filename] = (
                f'{content}/{filename}', source['source_sha256'][kind])
    if sum(map(len, by_tag.values())) != 572:
        raise ValueError('Expected 286 development events groups with two CSVs each')
    with ThreadPoolExecutor(max_workers=len(by_tag)) as pool:
        futures = [pool.submit(extract, args.archives / f'smash_xecs_2.87gev_hardSkyrme_{tag}.tar.gz',
                               expected, args.output) for tag, expected in by_tag.items()]
        outcomes = {name: item for future in futures for name, item in future.result().items()}
    (args.output / 'extraction.json').write_text(json.dumps(outcomes, indent=2, sort_keys=True)+'\n')
    if any(v['state']!='accepted' for v in outcomes.values()):
        raise SystemExit('Some CSVs are unavailable or have the wrong SHA; see extraction.json')


if __name__ == '__main__':
    main()
