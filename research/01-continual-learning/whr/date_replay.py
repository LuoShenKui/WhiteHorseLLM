"""Additional intervention after observing second-round coordinate loss."""
import random
import mlx.core as mx
from round2 import out, src, parent, tasks, data
from .engine import load_pair, attach, train, save_adapter, evaluate, write_json
from .merge import apply_delta, delta
from .tasks import examples


def main():
    mx.set_cache_limit(512*1024**2)
    fresh=examples(out/'data','date','train')
    # Preserve the exact multiset of 1,200 fresh presentations of seed 62.
    rng=random.Random(62)
    rng.sample(range(1000),1000)
    extra=rng.sample(range(1000),1000)[:200]
    buf=[row for t in tasks for row in examples(src/'data',t,'train')[:50]]
    rows=fresh+[fresh[i] for i in extra]+buf*2
    data('date_replay','train',rows)
    model,tok=load_pair(parent)
    attach(model,62)
    info=train(model,tok,rows,375,62,'date_replay')
    folder=out/'adapters/date_replay'
    save_adapter(model,folder)
    del model
    model,tok=apply_delta(parent,delta(folder))
    valid=evaluate(model,tok,out,'date_replay',['date'],'valid')
    scores=evaluate(model,tok,out,'date_replay',['date',*tasks,*(t+'n' for t in tasks)])
    write_json(out/'date_replay.json',dict(training=info,valid=valid,test=scores))


if __name__=='__main__':
    main()
