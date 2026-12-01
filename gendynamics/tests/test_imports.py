"""Vector models should not initialize unused image and OT dependencies."""

from pathlib import Path
import subprocess
import sys


def test_vector_model_imports_do_not_load_diffusers_or_pot():
    source = '''
import importlib.abc
import sys

class BlockUnused(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'diffusers', 'ot'}:
            raise AssertionError(f'Unexpected dependency: {fullname}')

sys.meta_path.insert(0, BlockUnused())
from gendynamics import DDPMV
from gendynamics.metrics import sliced_wasserstein
from gendynamics.nn import MLPModel
from gendynamics.training import train
'''
    subprocess.run([sys.executable, '-c', source], cwd=Path(__file__).resolve().parents[2], check=True)
