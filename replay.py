"""Reproduce the archived comparison on recordings 11, 12 and 13."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "original"
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2",
           PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
CHECK = """
from blind import *
raw = ' '.join(seq(sc[ii[P[ii] > 0]].argmax(1)) for ii in spans[3])
third = np.load('models2.npy').mean(0)
val = [seq(third[ii[P[ii] > 0]].argmax(1)) for ii in spans[2]]
print('Third pass exact words',sum(a==b for a,b in zip(val, words[2])), '/', len(val))
print(raw)
"""

def check(folder):
    lines = subprocess.check_output([sys.executable, '-c', CHECK], cwd=folder,
                                    env=ENV, text=True).strip().splitlines()
    print(*lines, sep='\n')
    expected = (ROOT / 'results/13-raw.txt').read_text(encoding='utf-8').strip()
    if lines[-1] != expected or lines[-2] != 'Third pass exact words 8 / 39':
        raise SystemExit('Result differs from the archived run. Check the package versions and FFT/BLAS backends.')
    print('Matched the archived raw string and validation count.')

def rebuild():
    if not shutil.which('ffmpeg'):
        raise SystemExit('Install FFmpeg for a full rebuild, or omit --rebuild to use the saved arrays.')
    with tempfile.TemporaryDirectory(prefix='typing-replay-') as tmp:
        stage = Path(tmp)
        for script in SOURCE.glob('*.py'):
            shutil.copy2(script, stage)
        for name, dst in [('11', 'raw'), ('12', 'r12'), ('13', 'r13')]:
            subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-i',
                            str(ROOT/'recordings'/(name+'.m4a')),'-f','f32le',dst],
                           cwd=stage, check=True)
        for script in ['b','m','view','view2','prep','lab','sim','chunks','train','learn']:
            print('Running', script + '.py', flush=True)
            subprocess.run([sys.executable, script+'.py'], cwd=stage, env=ENV,
                           stdout=subprocess.DEVNULL, check=True)
        check(stage)

if __name__ == '__main__':
    if sys.argv[1:] == ['--rebuild']:
        rebuild()
    elif not sys.argv[1:]:
        check(SOURCE)
    else:
        raise SystemExit('Usage: python replay.py [--rebuild]')
