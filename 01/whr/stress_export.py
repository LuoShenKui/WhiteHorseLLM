"""Materialize the selected endpoint on the unchanged Qwen architecture."""
import os
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import sys
from mlx.utils import tree_flatten
import mlx.core as mx
from .engine import BASE, load_pair, write_json
from .merge import export_model, fingerprint

root=Path(os.environ.get('WHR_ROUND3','runs/round3'))


def export(arm):
    assert (root/'stages'/f'{arm}_t12.json').exists()
    folder=root/('白马模型-第三轮-'+arm.upper())
    if folder.exists():
        raise FileExistsError(folder)
    model,_=load_pair()
    patch=mx.load(str(root/f'{arm}.safetensors'))
    before=dict(tree_flatten(model.parameters()))
    assert len(patch)==64 and all(before[k].shape==x.shape and before[k].dtype==x.dtype for k,x in patch.items())
    model.load_weights(list(patch.items()),strict=False)
    info=export_model(model,folder,'T3-T12 '+arm.upper())
    assert info['topology']==fingerprint(BASE)['topology']
    restored,_=load_pair(folder)
    current=dict(tree_flatten(restored.parameters()))
    assert all(mx.array_equal(x,current[k]).item() for k,x in tree_flatten(model.parameters()))
    write_json(root/'verified.json',dict(model=info,verified=len(current)))


if __name__=='__main__':
    export(sys.argv[1])
