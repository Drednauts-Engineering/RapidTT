"""Programs of the draft model that do several steps in one launch, for the five rows of one sequence.

  router           101 cores: product and top-k of the router
  prepare          10 cores: phases of the queries, and the new keys and values
  experts_fold     100 cores: the sum of the experts' results
Beside them, a transfer to the other card (draft_wire) and the program for its jobs (draft_experts.jobs) run on free cores.
"""
from . import draft_wire as wire, sfpu_products
from ..kernel_files import KERNELS
from ..spec import MODEL
from .graph import _source

BATCH = MODEL.draft.block


def router(g, edges, x, weight_name, bias, routes):
    """[5, 5120] -> routes [5, 32]: 96 cores for the product, one to choose for each row. The activation leaves beside them."""
    tt = g.tt
    box, mid = g.draft_box, g.draft_mid
    grid = g.device.compute_with_storage_grid_size()
    if g.batch != BATCH or g.card or (grid.x, grid.y) != (11, 10):
        raise ValueError('the router of the draft takes five rows on the hub, on 11x10 cores')
    w = sfpu_products.panels(g, weight_name, MODEL.draft.layers[0].ffn.experts, MODEL.hidden)

    # 96 router cores in 3 contiguous rectangles (32/32 column-local vertical triples!) + 5 sel cores at (0..4, 0),
    # keeping c0 payload workers (7, 0) and (4, 1) 100% free for wire.X!
    router_cores = tt.CoreRangeSet([
        tt.CoreRange(tt.CoreCoord(0, 1), tt.CoreCoord(3, 9)),
        tt.CoreRange(tt.CoreCoord(5, 1), tt.CoreCoord(10, 9)),
        tt.CoreRange(tt.CoreCoord(4, 2), tt.CoreCoord(4, 7))])
    sel_cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(4, 0))])

    access_obj = tt.TensorAccessorArgs(x)
    static = list(access_obj.get_compile_time_args())
    access_cra = list(getattr(access_obj, 'get_common_runtime_args', lambda: [])())
    cra_r = [*access_cra, w.buffer_address(), mid, box]
    cra_s = [*access_cra, bias.buffer_address(), routes.buffer_address(), mid, box]
    rt_empty = tt.RuntimeArgs()
    cra_def = ('DRAFT_ROUTE_CRA_BASE', str(len(access_cra)))

    path_io, rev_io = _source('v41_draft_router_io')
    path_rc, rev_rc = _source('v41_draft_router_compute')
    path_hc, rev_hc = _source('v41_draft_router_select_compute')

    movers_r = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1),
                tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
    movers_s = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_0),
                tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_1))

    unpack = tt.UnpackToDestMode
    cfg_r = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                       fp32_dest_acc_en=True, math_approx_mode=False)
    cfg_r.unpack_to_dest_mode = [unpack.UnpackToDestFp32] * 2 + [unpack.Default] * 62
    cfg_s = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                       fp32_dest_acc_en=True, math_approx_mode=False)
    cfg_s.unpack_to_dest_mode = [unpack.UnpackToDestFp32] + [unpack.Default] * 63

    kernels = [
        *[tt.KernelDescriptor(kernel_source=path_io, core_ranges=router_cores,
            compile_time_args=[side] + static, runtime_args=rt_empty, common_runtime_args=cra_r, config=cfg,
            compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev_io), cra_def])
          for side, cfg in enumerate(movers_r)],
        tt.KernelDescriptor(kernel_source=path_rc, core_ranges=router_cores,
            compile_time_args=[], runtime_args=rt_empty, common_runtime_args=[], config=cfg_r,
            compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev_rc)]),
        *[tt.KernelDescriptor(kernel_source=path_io, core_ranges=sel_cores,
            compile_time_args=[side] + static, runtime_args=rt_empty, common_runtime_args=cra_s, config=cfg,
            compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV', rev_io), cra_def, ('DRAFT_ROUTE_SELECT', '1'), ('RAPIDTT_ROUTE_DRAFT', '1')])
          for side, cfg in enumerate(movers_s)],
        tt.KernelDescriptor(kernel_source=path_hc, core_ranges=sel_cores,
            compile_time_args=[], runtime_args=rt_empty, common_runtime_args=[], config=cfg_s,
            compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV', rev_hc), ('RAPIDTT_ROUTE_DRAFT', '1'), ('DRAFT_ROUTE_COMMON_ARGS', '1')]),
    ]
    fp32, u32 = tt.float32, tt.uint32
    cbs = [
        tt.CBDescriptor(10 * 4096, router_cores, [tt.CBFormatDescriptor(0, fp32, 4096)]),
        tt.CBDescriptor(20 * 4096, router_cores, [tt.CBFormatDescriptor(1, fp32, 4096)]),
        tt.CBDescriptor(4096, router_cores, [tt.CBFormatDescriptor(16, fp32, 4096)]),
        tt.CBDescriptor(2 * 64, router_cores, [tt.CBFormatDescriptor(8, u32, 64)]),
        tt.CBDescriptor(4096, sel_cores, [tt.CBFormatDescriptor(0, fp32, 4096)]),
        tt.CBDescriptor(4096, sel_cores, [tt.CBFormatDescriptor(16, fp32, 4096)]),
    ]
    wire.append(g, edges, wire.X, g.micro_request, op=([x, w, bias, routes], tt.ProgramDescriptor(kernels=kernels, cbs=cbs)))


def prepare(g, edges, merged, kv_norm, fresh, a0, config, offset):
    """attention_inputs for five rows: KV rows in merged -> fresh, and the phases of the queries, which it returns. Page `offset`
    of a0 is the first behind Q_a: the leaf gets both there, in the transfer beside this program."""
    tt = g.tt
    grid = g.device.compute_with_storage_grid_size()
    if g.batch != BATCH or g.card or (grid.x, grid.y) != (11, 10):
        raise ValueError('the draft prepares five rows on the hub, on 11x10 cores')
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 2), tt.CoreCoord(4, 3))])
    coeffs = g.temp('dsa.q_coeffs', BATCH, 128)
    norm = g.input(kv_norm)
    tensors = [g.ctrl, merged, norm, fresh, coeffs, a0]
    access = tt.TensorAccessorArgs(g.ctrl)
    static = list(access.get_compile_time_args())
    access_cra = list(getattr(access, 'get_common_runtime_args', lambda: [])())
    cra_dm = [*access_cra, *(t.buffer_address() for t in tensors), g.slots, offset, g.draft_box]
    rt_empty = tt.RuntimeArgs()
    path_io, rev_io = _source('v41_draft_inputs_io')
    path_c, rev_c = _source('v41_draft_inputs_compute')
    base_defs = [('DRAFT_PREP_QA', '1'), ('DRAFT_PREP_CRA_BASE', str(len(access_cra))),
                 *((str(k), str(v)) for k, v in config.items())]
    movers = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1),
              tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
    kernels = [
        tt.KernelDescriptor(kernel_source=path_io, core_ranges=cores,
            compile_time_args=[side] + static, runtime_args=rt_empty, common_runtime_args=cra_dm,
            config=cfg, compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev_io), *base_defs])
        for side, cfg in enumerate(movers)
    ]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    unpack = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [unpack.UnpackToDestFp32 if i == 0 else unpack.Default for i in range(64)]
    kernels.append(tt.KernelDescriptor(kernel_source=path_c, core_ranges=cores,
        compile_time_args=[], runtime_args=rt_empty, common_runtime_args=[],
        config=cfg, compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev_c), *base_defs]))
    cbs = [
        tt.CBDescriptor(2 * 4096, cores, [tt.CBFormatDescriptor(0, tt.float32, 4096)]),
        tt.CBDescriptor(64, cores, [tt.CBFormatDescriptor(8, tt.uint32, 64)]),
        tt.CBDescriptor(4096, cores, [tt.CBFormatDescriptor(16, tt.float32, 4096)]),
    ]
    wire.append(g, edges, wire.QA, a0, op=(tensors, tt.ProgramDescriptor(kernels=kernels, cbs=cbs)))
    return coeffs


def experts_fold(g, rowmap, routed, common, y, remote):
    """v41_draft_fold's Experts for five rows, in one wave of 256 columns for each core."""
    tt = g.tt
    grid = g.device.compute_with_storage_grid_size()
    if g.batch != BATCH or (grid.x, grid.y) != (11, 10):
        raise ValueError('this sum takes five rows, on 11x10 cores')
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(9, 9))])
    tensors = [rowmap, routed, common, y, remote]
    access = tt.TensorAccessorArgs(routed)
    static = list(access.get_compile_time_args())
    access_cra = list(getattr(access, 'get_common_runtime_args', lambda: [])())
    cra_dm = [*access_cra, *(t.buffer_address() for t in tensors)]
    rt_empty = tt.RuntimeArgs()
    path_io, rev_io = _source('v41_draft_expert_fold_io')
    path_c, rev_c = _source('v41_draft_expert_fold_compute')
    defs_io = [('GRAPH_REV', rev_io), ('DRAFT_EXP_CRA_BASE', str(len(access_cra)))]
    movers = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1),
              tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
    kernels = [
        tt.KernelDescriptor(kernel_source=path_io, core_ranges=cores,
            compile_time_args=[side] + static, runtime_args=rt_empty, common_runtime_args=cra_dm,
            config=cfg, compiler_include_paths=[str(KERNELS)], defines=defs_io)
        for side, cfg in enumerate(movers)
    ]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    unpack = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [unpack.UnpackToDestFp32 if i == 0 else unpack.Default for i in range(64)]
    kernels.append(tt.KernelDescriptor(kernel_source=path_c, core_ranges=cores,
        compile_time_args=[], runtime_args=rt_empty, common_runtime_args=[],
        config=cfg, compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev_c)]))
    cbs = [
        tt.CBDescriptor(4096, cores, [tt.CBFormatDescriptor(0, tt.float32, 4096)]),
        tt.CBDescriptor(64, cores, [tt.CBFormatDescriptor(8, tt.uint32, 64)]),
        tt.CBDescriptor(4096, cores, [tt.CBFormatDescriptor(16, tt.float32, 4096)]),
    ]
    g.append(tt.generic_op, tensors, tt.ProgramDescriptor(kernels=kernels, cbs=cbs))


def ride(g, index, passenger):
    """Run `passenger` inside the generic program g.ops[index] (same launch, disjoint cores, semaphores kept)."""
    fn, tensors, desc = g.ops[index]
    pfn, ptensors, pdesc = passenger
    if fn is not g.tt.generic_op or pfn is not g.tt.generic_op:
        raise ValueError('only generic programs can share a launch')
    extra = [t for t in ptensors if all(t is not u for u in tensors)]
    g.ops[index] = fn, [*tensors, *extra], g.tt.ProgramDescriptor(
        kernels=[*desc.kernels, *pdesc.kernels], cbs=[*desc.cbs, *pdesc.cbs],
        semaphores=[*getattr(desc, 'semaphores', ()), *getattr(pdesc, 'semaphores', ())])
