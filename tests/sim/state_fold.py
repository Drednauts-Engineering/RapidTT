"""hyper_streams with EP_FOLD on the host (test_v41_step_draft_work.Simulators). Works in the current directory, which has rapidtt/."""
from pathlib import Path
import subprocess

SIM = Path(__file__).resolve().parent
FLAGS = 'c++ -O2 -ffp-contract=off -std=c++20 -no-pie -I. -Irapidtt/kernels'.split()
for h in ('dataflow/dataflow_api.h', 'compute/common.h', 'compute/compute_kernel_hw_startup.h', 'compute/tile_move_copy.h',
          'compute/eltwise_binary_sfpu.h', 'compute/eltwise_unary/rsqrt.h'):       # of TT-Metal; the model has what is used
    (Path('api')/h).parent.mkdir(parents=True, exist_ok=True)
    (Path('api')/h).touch()
for entry, fold in (('staged', ()), ('fused', ('-DEP_FOLD',))):
    subprocess.run([*FLAGS, *fold, '-DRAPIDTT_STATE_MODE=ResidualCollapse', '-DRAPIDTT_STATE_WIDE=1', f'-DENTRY={entry}',
                    '-c', SIM/'state.cpp', '-o', entry+'.o'], check=True)
subprocess.run([*FLAGS, SIM/'state_fold.cpp', 'staged.o', 'fused.o', '-o', 'fold'], check=True)
subprocess.run(['./fold'], check=True)
