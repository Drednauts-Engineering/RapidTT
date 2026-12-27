"""Build librapidtt.so from native/, once for every content. Prints its path: RAPIDTT_LIB=$(tools/py tools/native.py)"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'librapidtt.so'


def library(tree=ROOT):
    """The library of a tree: build/native/KEY/librapidtt.so. KEY stands for the sources and the compiler."""
    import platform
    if platform.machine() not in ('x86_64', 'AMD64'):
        # native/ is AVX2 on x86; on other hosts use a prebuilt port (e.g. the NEON shim build).
        pre = os.environ.get('RAPIDTT_PREBUILT_LIB')
        if pre and os.path.isfile(pre):
            return Path(pre)
        raise SystemExit('non-x86 host: set RAPIDTT_PREBUILT_LIB to a ported librapidtt.so')
    compiler = shutil.which(os.environ.get('CXX', 'c++'))
    if not compiler or not shutil.which('cmake'):
        raise SystemExit(f'{NAME} is built from native/: cmake and a C++ compiler must be in PATH')
    sources = {p.relative_to(tree).as_posix(): p.read_bytes()
               for p in (tree/'CMakeLists.txt', *sorted((tree/'native').iterdir()))}
    version = subprocess.run([compiler, '--version'], stdout=subprocess.PIPE, check=True).stdout
    key = hashlib.sha256(repr((os.path.realpath(compiler), version, sorted(sources.items()))).encode()).hexdigest()[:16]
    built = ROOT/'build/native'/key/NAME
    if not built.is_file():
        store = built.parents[1]
        store.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=store) as tmp:
            # Build what the key stands for, not what the files may have become since.
            for name, data in sources.items():
                path = Path(tmp)/'src'/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            for cmd in (['-S', tmp+'/src', '-B', tmp, '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CXX_COMPILER='+compiler,
                         *(['-G', 'Ninja'] if shutil.which('ninja') else [])], ['--build', tmp, '--parallel']):
                done = subprocess.run(['cmake', *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if done.returncode:
                    raise SystemExit(f'cannot build {NAME} from {tree}\n{done.stdout.decode(errors="replace")[-4000:]}')
            built.parent.mkdir(exist_ok=True)
            os.replace(f'{tmp}/{NAME}', built)
    return built


if __name__ == '__main__':
    print(library(*map(Path, sys.argv[1:])))
