"""v41_expert_reply_wire.cpp on the host (test_v41_step_draft_work.Simulators): the rows of a leaf's experts on their way to the hub. Works in the current directory, which has rapidtt/."""
from pathlib import Path
import subprocess

SIM = Path(__file__).resolve().parent
for h in ('api/dataflow/dataflow_api.h', 'internal/tt-1xx/cache.h', 'tt_metal/fabric/hw/inc/tt_fabric_api.h', 'tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp'):
    Path(h).parent.mkdir(parents=True, exist_ok=True)         # of TT-Metal; the model has what is used
    Path(h).touch()
for owner in 0, 1:
    for drained in (), ('-DRAPIDTT_WIRE_DRAINED=1',):
        subprocess.run(['c++', '-O2', '-std=c++20', '-fpermissive', '-w', '-I.', '-Irapidtt/kernels', '-DRAPIDTT_WIRE_KINDS=64', '-DMIRROR_SEATS=14', '-DROUNDS=40',
                        f'-DRAPIDTT_COMBINE_OWNER={owner}', *drained, SIM/'return_wire.cpp', '-o', 'wire'], check=True)
        said = subprocess.run(['./wire'], check=True, timeout=600, capture_output=True, text=True).stdout.strip()
        print(f'owner {owner}, {"behind" if drained else "beside"} Down: {said} OK')
