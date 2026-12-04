"""Source/frozen process launch and writable user data locations."""
import os
import sys
from pathlib import Path

FROZEN=bool(getattr(sys,'frozen',False))
ROOT=Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
DATA=Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local'/'share')))/'SilverVST3'/'Silver Neural Suite'/'Projects' if FROZEN else ROOT

def worker_command(args):
    if not args:raise ValueError('Missing worker script.')
    if FROZEN:
        return sys.executable,['--worker',Path(args[0]).stem,*args[1:]]
    return sys.executable,['-u','-X','utf8',*args]
