"""The JSONL session of rapidtt.run on an engine with paged KV and the chunked prefill, as the server builds it."""
import sys

from .. import run, serve_worker


def main():
    ours, _, rest = serve_worker._options(sys.argv[1:])
    if ours.kv_pool is None or '--session' not in rest:
        raise SystemExit('expected --kv-pool and --session')
    args = run.options(rest, chunked=ours.chunked_prefill)
    serve_worker.fix_slots(ours)
    if not ours.chunked_prefill:
        with run.engine(args) as model:
            run.answer(args, model, run.session(model.link, args.tokens))
        return
    from .batch_plans import BatchPlanCache
    from .expert_loading import counters
    with run.engine(args, plans=BatchPlanCache) as model, serve_worker.prefill(model, ours):
        print(f'rank={model.link.rank} before_answers_ram_jobs={counters(model.storage)["ram_jobs"]}',
              file=sys.stderr, flush=True)
        run.answer(args, model, run.session(model.link, args.tokens))


if __name__ == '__main__':
    main()
