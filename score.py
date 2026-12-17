"""Compare archived strings with the supplied references. Python standard library only."""
from pathlib import Path
import re
import csv
import hashlib
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + int(x != y)))
        row = nxt
    return row[-1]

def words(text):
    return re.sub(r'[.,]', '', text.lower()).split()

def read(name):
    return (RESULTS / (name + '.txt')).read_text(encoding='utf-8').strip()

def verify():
    lines = (ROOT/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        expected, name = line.split('  ', 1)
        actual = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit('Checksum mismatch in ' + name)
    print('Verified',len(lines),'archived files.')

def report():
    for test, variant in [('11','guess'), ('13','raw'), ('13','guess')]:
        ref, pred = read(test+'-original'), read(test+'-'+variant)
        print('Recording',test,variant)
        print(pred)
        edits = distance(ref,pred)
        print(f'Character edits {edits}/{len(ref)}. CER {edits/len(ref):.1%}. Similarity {1-edits/len(ref):.1%}.')
        n = distance(words(ref),words(pred))
        print(f'Word edits {n}/{len(words(ref))}. WER {n/len(words(ref)):.1%}.\n')
    with (RESULTS / '12-third-pass.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    print('Third training pass, exact raw words',sum(r['target_shift_encoded']==r['raw'] for r in rows),'/',len(rows))

if __name__ == '__main__':
    if sys.argv[1:] == ['--verify']:
        verify()
    elif not sys.argv[1:]:
        report()
    else:
        raise SystemExit('Usage: python score.py [--verify]')
