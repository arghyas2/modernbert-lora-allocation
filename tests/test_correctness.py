import copy
import torch
import pytest
from transformers import ModernBertConfig, ModernBertModel
from project.model import Classifier, LoRALinear, mean_pool
from project.common import CONFIGS, adapter_count
from project.runtime import rng_state, restore_rng, save_checkpoint, load_checkpoint
from project.analyze import aligned, bootstrap

def tiny(name='early_only_low', seed=42):
    config = ModernBertConfig(vocab_size=100,hidden_size=24,intermediate_size=32,num_hidden_layers=22,
                             num_attention_heads=4,max_position_embeddings=256,local_attention=16,
                             pad_token_id=0,bos_token_id=1,eos_token_id=2,reference_compile=False)
    config._attn_implementation='sdpa'
    torch.manual_seed(7)
    return Classifier(ModernBertModel(config),name,seed,strict=False)

def batch():
    return dict(input_ids=torch.tensor([[1,4,5,2,0],[1,6,2,0,0]]),attention_mask=torch.tensor([[1,1,1,1,0],[1,1,1,0,0]]))

@pytest.mark.parametrize('name',CONFIGS)
def test_exact_counts_and_placement(name):
    config=ModernBertConfig(hidden_size=768,intermediate_size=1152,num_hidden_layers=22,num_attention_heads=12,reference_compile=False)
    with torch.device('meta'):
        model=Classifier(ModernBertModel(config),name,42)
    assert model.counts == dict(adapter=adapter_count(name),classifier=3076,total=adapter_count(name)+3076)
    for i,layer in enumerate(model.encoder.layers):
        rank=CONFIGS[name][i>=11]
        assert isinstance(layer.attn.Wqkv,LoRALinear)==bool(rank)
        if rank:
            assert layer.attn.Wqkv.rank==rank and layer.attn.Wqkv.alpha==2*rank
    assert all(not p.requires_grad for n,p in model.encoder.named_parameters() if not n.endswith(('.A','.B')))

def test_pool_excludes_padding():
    x=torch.tensor([[[1.,3.],[3.,5.],[100.,100.]]])
    torch.testing.assert_close(mean_pool(x,torch.tensor([[1,1,0]])),torch.tensor([[2.,4.]]))

@pytest.mark.parametrize('name',['head_only','early_only_low','late_only_low','uniform_low'])
def test_gradient_updates_freeze_and_prefix(name):
    model=tiny(name)
    before={n:p.clone() for n,p in model.named_parameters()}
    flags=[]
    hooks=[layer.register_forward_hook(lambda m,i,o: flags.append(o[0].requires_grad)) for layer in model.encoder.layers]
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01,weight_decay=0)
    for step in range(2):
        opt.zero_grad()
        loss=torch.nn.functional.cross_entropy(model(**batch()),torch.tensor([0,1]))
        loss.backward()
        for n,p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), n
                # A has zero gradient at step zero because standard LoRA initializes B=0.
                if step==1:
                    assert p.grad.abs().sum()>0,n
            else:
                assert p.grad is None,n
        opt.step()
    for n,p in model.named_parameters():
        assert torch.equal(p,before[n]) != p.requires_grad,n
    if name=='head_only':
        assert not any(flags)
    elif name=='late_only_low':
        assert not any(flags[:11]) and all(flags[11:22])
    else:
        assert all(flags)
    for hook in hooks:
        hook.remove()

def test_identical_head_and_rng():
    heads=[]
    for name in CONFIGS:
        model=tiny(name)
        heads.append(copy.deepcopy(model.head.state_dict()))
    assert all(torch.equal(heads[0]['weight'],head['weight']) for head in heads)

def test_checkpoint_reload_and_resume(tmp_path):
    model=tiny().eval()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    scheduler=torch.optim.lr_scheduler.LinearLR(opt,start_factor=1.,end_factor=.1,total_iters=3)
    def step(m,o,s):
        o.zero_grad()
        loss=torch.nn.functional.cross_entropy(m(**batch()),torch.tensor([0,1]))
        loss.backward(); o.step(); s.step()
    step(model,opt,scheduler)
    pred=model(**batch()).detach()
    path=tmp_path/'resume.pt'
    save_checkpoint(path,dict(weights=model.trainable_state(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state()))
    step(model,opt,scheduler)
    expected=model(**batch()).detach()
    other=tiny().eval()
    other_opt=torch.optim.AdamW([p for p in other.parameters() if p.requires_grad],lr=.01)
    other_sched=torch.optim.lr_scheduler.LinearLR(other_opt,start_factor=1.,end_factor=.1,total_iters=3)
    ck=load_checkpoint(path)
    other.load_trainable(ck['weights']); other_opt.load_state_dict(ck['optimizer']); other_sched.load_state_dict(ck['scheduler']); restore_rng(ck['rng'])
    torch.testing.assert_close(other(**batch()),pred,rtol=0,atol=0)
    step(other,other_opt,other_sched)
    torch.testing.assert_close(other(**batch()),expected,rtol=0,atol=0)
    assert other_sched.state_dict()==scheduler.state_dict()

def test_paired_alignment():
    rows=[dict(example_id=i,true_label=i%4,predicted_label=i%4) for i in range(8)]
    x,y=aligned(rows,list(reversed(rows)))
    assert x.equals(y)
    assert bootstrap([[0.]*8],20)==[0.,0.]
    with pytest.raises(AssertionError):
        aligned(rows,rows[:-1])

def test_training_loop_resume_and_conflicts(tmp_path, monkeypatch):
    """Run the production loop on a tiny model/dataset, including a mid-epoch restart."""
    import project.train as training
    from project.common import DEFAULTS, write, read
    from datasets import Dataset, DatasetDict
    from torch.utils.data import DataLoader
    data_dir=tmp_path/'data'
    write(data_dir/'manifest.json',dict(model_revision='fixture',classes=['a','b','c','d']))
    ds=Dataset.from_dict(dict(input_ids=[[1,3+i%5,2,0] for i in range(128)],attention_mask=[[1,1,1,0]]*128,
                              labels=[i%4 for i in range(128)],example_id=list(range(128)),token_length=[3]*128))
    monkeypatch.setattr(training,'DATA',data_dir)
    monkeypatch.setattr(training,'load_from_disk',lambda _:DatasetDict(train=ds,validation=ds))
    monkeypatch.setattr(training,'build',lambda name,seed,revision:tiny(name,seed))
    def small_loader(dataset,batch,seed=0,epoch=0,shuffle=False):
        order=torch.randperm(len(dataset),generator=torch.Generator().manual_seed(seed+epoch*100003)).tolist() if shuffle else list(range(len(dataset)))
        selected=dataset.select(order).select_columns(['input_ids','attention_mask','labels']).with_format('torch')
        return DataLoader(selected,batch_size=batch,generator=torch.Generator().manual_seed(seed))
    monkeypatch.setattr(training,'loader',small_loader)
    import project.runtime as runtime
    monkeypatch.setattr(runtime,'loader',small_loader)
    cfg=dict(DEFAULTS,epochs=2)
    states=[]
    for label in ['continuous','resumed']:
        output=tmp_path/label
        monkeypatch.setattr(training,'OUTPUT',output)
        if label=='resumed':
            training.run('uniform_low',42,cfg,16,smoke=True,stop_after=1,_test_cpu=True)
        training.run('uniform_low',42,cfg,16,smoke=True,_test_cpu=True)
        run=output/'smoke/uniform_low/seed_42'
        states.append(load_checkpoint(run/'last.pt'))
        complete=read(run/'complete.json')
        assert complete['step']==4 and complete['examples']==256
        training.run('uniform_low',42,cfg,16,smoke=True,_test_cpu=True)
        with pytest.raises(AssertionError,match='Conflicting'):
            training.run('uniform_low',42,dict(cfg,adapter_lr=.5),16,smoke=True,_test_cpu=True)
    for name in states[0]['weights']:
        torch.testing.assert_close(states[0]['weights'][name],states[1]['weights'][name],rtol=0,atol=0)
    assert states[0]['state']['history']==states[1]['state']['history']
    assert states[0]['scheduler']==states[1]['scheduler']
    for i,entry in states[0]['optimizer']['state'].items():
        for key,value in entry.items():
            torch.testing.assert_close(value,states[1]['optimizer']['state'][i][key],rtol=0,atol=0)


def test_data_order_isolated(tmp_path,monkeypatch):
    from datasets import Dataset
    import project.runtime as runtime
    class Collator:
        def __call__(self,rows):
            return {key:torch.tensor([row[key] for row in rows]) for key in rows[0]}
    monkeypatch.setattr(runtime.AutoTokenizer,'from_pretrained',lambda _:None)
    monkeypatch.setattr(runtime,'DataCollatorWithPadding',lambda *args,**kwargs:Collator())
    ds=Dataset.from_dict(dict(input_ids=[[i] for i in range(40)],attention_mask=[[1]]*40,labels=[i%4 for i in range(40)]))
    orders=[]
    for name in ['head_only','uniform_high','late_only_low']:
        tiny(name)
        orders.append(torch.cat([x['input_ids'] for x in runtime.loader(ds,8,42,1,True)]))
    assert all(torch.equal(orders[0],x) for x in orders)


def test_analysis_artifacts_from_saved_fixtures(tmp_path,monkeypatch):
    import project.analyze as analysis
    from project.common import write, read
    monkeypatch.setattr(analysis,'OUTPUT',tmp_path)
    monkeypatch.setattr(analysis,'DATA',tmp_path/'missing_raw_data')
    for name in ['uniform_low','early_only_low','late_only_low']:
        for seed in [42,43]:
            run=tmp_path/'research'/name/f'seed_{seed}'
            write(run/'config.json',dict(name=name,seed=seed,smoke=False,protocol=dict(data=dict(classes=['a','b','c','d']))))
            write(run/'complete.json',dict(parameters=dict(adapter=67584,total=70660),train_seconds=2.,wall_seconds=3.,peak_allocated=1024,peak_reserved=2048,steady_examples_per_second=4.,step=2,examples=8))
            write(run/'test_metrics.json',dict(accuracy=.75,macro_f1=.75))
            write(run/'logs.json',dict(epochs=[dict(epoch=1,accuracy=.75)]))
            write(run/'test_predictions.json',[dict(example_id=i,true_label=i%4,predicted_label=(i+int(i<2))%4,probabilities=[.25]*4,token_length=20+i*40) for i in range(8)])
    monkeypatch.setattr('sys.argv',['analyze','--split','test','--bootstrap','20'])
    analysis.main()
    out=tmp_path/'analysis/test'
    for file in ['summary.csv','summary.md','accuracy_budget.png','time_accuracy.png','memory_accuracy.png','learning_curves.png','length_bins.csv','paired_comparisons.csv','prediction_disagreements.json','representative_mistakes.json']:
        assert (out/file).exists(),file
    pairs=read(out/'paired_comparisons.json')
    assert len(pairs)==3 and all(x['n']==2 for x in pairs)
    assert all(x['paired_example_bootstrap_95ci']==[0.,0.] for x in pairs)
