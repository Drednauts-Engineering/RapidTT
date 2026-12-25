"""The products of the router and of the hyper-connections on the host (test_v41_step_draft_work.Simulators): against NumPy, through the
readers that take them from the L1 of the workers. Works in the current directory, which has rapidtt/ and tests/."""
from pathlib import Path
import subprocess
import numpy as np
from tests.test_v41_fpu_products import plan, ROLES

SIM=Path(__file__).resolve().parent
for h in ('api/dataflow/dataflow_api.h','internal/firmware_common.h','api/compute/common.h',
          'api/compute/compute_kernel_hw_startup.h','api/compute/tile_move_copy.h',
          'api/compute/eltwise_binary_sfpu.h','api/compute/matmul.h'):
    Path(h).parent.mkdir(parents=True,exist_ok=True)
    Path(h).touch()

rng=np.random.default_rng(1214)
for hc in (0,1):
    subprocess.run(['c++','-O2','-std=c++20','-ffp-contract=off','-no-pie','-I.', '-Irapidtt/kernels',
                    '-fpermissive','-w',f'-DVEC_HC={hc}',SIM/'vector_tail.cpp','-o','sim'],check=True)
    n,k=(24,20480) if hc else (384,5120)
    payload=[]
    expected=[]
    for layer in (0,39):
        w=rng.standard_normal((n,k),dtype='f')/np.float32(np.sqrt(k))
        if not hc: w.view('I')[:]&=0xffff0000
        for b in (1,6,8):
            g=plan(layer,int(hc and b==1),b,ROLES[1+int(layer>0) if hc else 0],w)
            (_,edges,d), = g.ops
            rd,wr,math=d.kernels
            assert rd.runtime_args is wr.runtime_args is math.runtime_args
            items=sorted((j,i,a) for i,col in rd.runtime_args.items() for j,a in col.items())
            cap, page = [0]*19, [0]*19
            for size,formats in d.cbs:
                for i,dt,p,tile in formats:
                    cap[i],page[i]=size//p,p
            desc=np.array([len(items),*cap,*page]+[v for j,i,a in items for v in a],'I').tobytes()
            for typ in ('finite','zero','inf','nan','recovery'):
                x=rng.standard_normal((b,k),dtype='f')
                if typ=='zero': x.fill(0)
                if typ=='inf': x[-1,-1]=-np.inf
                if typ=='nan': x[0,0]=np.nan
                payload.extend([np.uint32(b).tobytes(),edges[1].words.tobytes(),x.tobytes(),desc])
                def cast(x, bias):
                    u=x.view('I')
                    return ((u+bias)&np.uint32(0xffff0000)).view('f')
                z=cast(x,32768)@cast(w,32767+((w.view('I')>>16)&1)).T if hc else x@w.T
                z[~np.isfinite(x).all(1)]=np.nan
                expected.append(z)
    p=subprocess.run(['./sim'],input=b''.join(payload),stdout=subprocess.PIPE,check=True,timeout=90)
    got=np.frombuffer(p.stdout,'f').reshape(-1,max(n,32))
    ref=np.concatenate(expected)
    np.testing.assert_array_equal(got[:,n:].view('I'),0)
    np.testing.assert_allclose(got[:,:n],ref,atol=8e-5,rtol=1e-4,equal_nan=True)
    print('HC' if hc else 'router',got.size,'words, max Δ vs reference',np.nanmax(abs(got[:,:n]-ref)))
