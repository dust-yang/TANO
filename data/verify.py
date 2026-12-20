"""Check processed observations, reference labels and evaluation coverage."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--process',choices=('tep','bd','all'),default='all'); a=p.parse_args()
    for process in ('tep','bd') if a.process=='all' else (a.process,):
        subprocess.run([sys.executable,str(ROOT/'code'/process/'dataset.py'),*(['--check'] if process=='tep' else []),'--require-truth'],cwd=ROOT,check=True)
