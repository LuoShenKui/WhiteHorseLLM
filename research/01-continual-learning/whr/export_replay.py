"""Save the replay branch and compare all reloaded tensors to evaluated weights."""
import mlx.core as mx
from mlx.utils import tree_flatten
from round2 import out, parent
from .engine import load_pair,write_json
from .merge import apply_delta,delta,export_model


if __name__=='__main__':
    model,_=apply_delta(parent,delta(out/'adapters/date_replay'))
    folder=out/'白马模型-第二轮重放版'
    info=export_model(model,folder,'T3-T5 + date + rehearsal')
    loaded,_=load_pair(folder)
    old=dict(tree_flatten(model.parameters()))
    new=dict(tree_flatten(loaded.parameters()))
    assert old.keys()==new.keys()
    assert all(a.dtype==new[k].dtype and mx.array_equal(a,new[k]).item() for k,a in old.items())
    write_json(out/'reloaded.json',dict(model=info,verified=len(new)))
