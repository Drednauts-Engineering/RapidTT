"""hyper_streams and expert_fold on the host (test_v41_step_draft_rank.StateSim). Works in the current directory, which has rapidtt/."""
from pathlib import Path
import subprocess

SIM = Path(__file__).resolve().parent
FLAGS = 'c++ -O2 -ffp-contract=off -std=c++20 -no-pie -fpermissive -w -I. -Irapidtt/kernels'.split()
for h in ('dataflow/dataflow_api.h', 'compute/common.h', 'compute/compute_kernel_hw_startup.h', 'compute/tile_move_copy.h',
          'compute/eltwise_binary_sfpu.h', 'compute/eltwise_unary/rsqrt.h'):       # of TT-Metal; the models have what is used
    (Path('api')/h).parent.mkdir(parents=True, exist_ok=True)
    (Path('api')/h).touch()
MODES = dict(Residual=(), Collapse=(), ResidualCollapse=('-DRAPIDTT_STATE_WIDE=1',))
for mode, wide in MODES.items():
    subprocess.run([*FLAGS, *wide, f'-DRAPIDTT_STATE_MODE={mode}', f'-DENTRY={mode}', '-c', SIM/'state.cpp', '-o', mode+'.o'], check=True)
subprocess.run([*FLAGS, SIM/'state_split.cpp', *(mode+'.o' for mode in MODES), '-o', 'split'], check=True)
subprocess.run(['./split'], check=True)
# state_io.cpp needs this layout twice, for both sides
Path('layout.h').write_text(Path('rapidtt/kernels/v41_expert_fold.hpp').read_text().replace('#pragma once', ''))
subprocess.run([*FLAGS, SIM/'state_io.cpp', '-o', 'io'], check=True)
subprocess.run(['./io'], check=True)
