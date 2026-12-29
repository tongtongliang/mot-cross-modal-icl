"""Read-only intervention study on the frozen, one-block circle MoT.
Run with python study.py. All model computations use torch.compile on CPU.
"""
from pathlib import Path
import os
for k in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES"):
    os.environ[k]=""
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","TORCHINDUCTOR_COMPILE_THREADS"):
    os.environ[k]="1"
import sys, io, time, json, csv, hashlib, zipfile, platform
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"training"))
from model import MoT
from task import sample, generators, masks, SEEDS, T, RADIUS
from replay import Replay
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(17)
BATCH=512
OUT=HERE/"results"
OUT.mkdir(exist_ok=True)
timings={}
def compiled(name,func):
    wrapped=torch.compile(func,backend='inductor',options={'cpp.threads':1},dynamic=False,fullgraph=True)
    ts=[]
    timings[name]=ts
    def run(*args):
        t=time.perf_counter()
        out=wrapped(*args)
        ts.append(time.perf_counter()-t)
        if len(ts)==1: print('First call',name,round(ts[0],3),'s',flush=True)
        return out
    return run

def write_csv(file,rows):
    with (OUT/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def dataset(seed,n):
    x,theta,steps,phase,sign=sample('cycle',n,generators(seed),'test',True)
    generator=torch.Generator().manual_seed(791384 if seed==61031 else seed+355)
    def rand(): return torch.rand(n,generator=generator,dtype=torch.float64)
    delta=.3+1.2*rand()-steps[:,3]
    t=theta.clone()
    t[:,:4]-=2*delta[:,None]
    t[:,4:10]-=delta[:,None]
    t[:,16]+=delta
    alt=steps.clone()
    alt[:,3]+=delta
    assert torch.allclose(t.diff(),alt[:,torch.arange(16)%6])
    ap=phase.clone()
    ap[:,0]=2*np.pi*rand()
    other=sign.clone()
    other[:,0]=torch.where(rand()<.5,-1,1)
    flip=sign.clone()
    flip[:,1]*=-1
    def observe(z,ang,sgn):
        a=ang[:,None,:]+sgn[:,None,:]*(z-z[:,15:16])[:,:,None]
        r=1+RADIUS*a.cos()
        return torch.stack([r*z.cos()[:,:,None],r*z.sin()[:,:,None],RADIUS*a.sin()],-1).float().contiguous()
    assert torch.equal(observe(theta,phase,sign),x)
    pi=phase.clone()
    pi[:,1]+=np.pi
    group={'base':x, 'motion':observe(t,phase,sign),'flipB':observe(theta,phase,flip),
           'both':observe(t,phase,flip),'remapA':observe(theta,ap,other),
           'oppositeB':observe(theta,pi,sign),'bothMaps':observe(theta,ap+torch.tensor([0.,np.pi],dtype=torch.float64),other)}
    assert torch.equal(group['motion'][:,10:16],x[:,10:16])
    assert torch.equal(group['motion'][:,14:16,1],x[:,14:16,1])
    assert torch.equal(group['both'][:,:16,0],group['motion'][:,:16,0])
    assert torch.equal(group['both'][:,14:16,1],group['flipB'][:,14:16,1])
    assert torch.equal(group['remapA'][:,:,1],x[:,:,1])
    assert torch.equal(group['flipB'][:,:,0],x[:,:,0])
    assert torch.equal(group['flipB'][:,15],x[:,15])
    assert torch.equal(group['oppositeB'][:,:,1],group['bothMaps'][:,:,1])
    ctr=torch.stack((theta.cos(),theta.sin(),theta*0),-1)
    assert torch.allclose((x[:,:,1].double()+group['oppositeB'][:,:,1].double())/2,ctr,atol=1e-7)
    return group,theta

class Probe(Replay):
    # Reproduce the last B query explicitly. Keep heads intact throughout.
    def inspect(self,x,mask):
        xa,xb=x[:,:,0].contiguous(),x[:,:,1].contiguous()
        a=self.record(xa)
        h,q,b=self.tokenize(xb,1)
        kv=torch.stack([a,b],4).flatten(3,4)
        weights=((q[:,:,-1:] @ kv[0].transpose(-2,-1))*.25).masked_fill(~mask[-1:,:],-torch.inf).softmax(-1)
        out=(weights @ kv[1]).squeeze(2)
        hh=h[:,-1].contiguous()
        prev=xb[:,-1].contiguous()
        y,pre,post=self.finish(out,hh,prev)
        return out.contiguous(),weights.squeeze(2).contiguous(),hh,prev,pre,post,y
    def finish(self,out,hh,prev):
        pre=hh+self.m.proj[1](out.flatten(1))
        post=pre+self.m.ff[1](self.m.n2[1](pre))
        y=prev+self.m.head[1](self.m.norm[1](post))
        return y,pre,post

def batched(fn,*xs):
    batches=[fn(*(x[i:i+BATCH].contiguous() for x in xs)) for i in range(0,len(xs[0]),BATCH)]
    if isinstance(batches[0],tuple):
        return tuple(torch.cat(z,0) for z in zip(*batches))
    return torch.cat(batches,0)

def mse(a,b):
    return float((a.double()-b.double()).square().mean())

def pos(y):
    c=y.double().clone()
    c[...,2]=0.
    n=c.norm(dim=-1,keepdim=True)
    assert n.min()>.01
    return c/n

def nam(mask):
    return ''.join(str(i+1) for i in range(4) if mask & (1<<i)) or '-'

@torch.inference_mode()
def main():
    model=MoT().eval()
    probe=Probe(model)
    forward=compiled('original',model)
    inspect=compiled('read_heads',probe.inspect)
    finish=compiled('readout',probe.finish)
    ref=np.load(ROOT/'training/reference/replay.npz')
    groups={k:dataset(s,n) for k,s,n in [('select',914032,1024),('test',61031,2048)]}
    split_rows=[]; all_masks=[]; effects=[]; attention=[]; geometry=[]; controls=[]
    state_checks={}; hashes={}
    sources=torch.arange(16)[:,None].bitwise_and(2**torch.arange(4))!=0
    choices=sources[:,:,None]
    def recombine(u,v):
        # Both branches have *exactly* the same current B token, query and residual.
        assert torch.equal(u[2],v[2]) and torch.equal(u[3],v[3])
        a,b=u[0],v[0]
        nn=a.shape[0]
        batch=torch.where(choices[:,None],a[None],b[None]).flatten(0,1)
        y,_,_=batched(finish,batch,u[2].repeat(16,1),u[3].repeat(16,1))
        y=y.view(16,nn,3)
        assert torch.allclose(y[0],v[-1],atol=2e-5) and torch.allclose(y[15],u[-1],atol=2e-5)
        return y
    vis,mask,_=masks(7,2)
    def read(x):
        z=(x[:,:T]*vis).contiguous()
        return batched(lambda xx:inspect(xx,mask),z)
    weights=ROOT/'weights/weights.zip'
    with zipfile.ZipFile(weights) as zz:
        for scheme in ('late','full'):
            for seed in SEEDS:
                key=f'cycle-{scheme}-mot-{seed}'
                content=zz.read('runs/'+key+'/model.pt')
                local=ROOT.parent/'archive/early_prototypes/circle_variable_speed/late/cycle/runs'/key/'model.pt'
                if local.is_file(): assert local.read_bytes()==content
                hashes[key]=hashlib.sha256(content).hexdigest()
                model.load_state_dict(torch.load(io.BytesIO(content),map_location='cpu',weights_only=True))
                meta=dict(schedule=scheme,seed=seed)
                sel=groups['select'][0]
                choose=recombine(read(sel['motion']),read(sel['flipB']))
                selection=(choose.double()-sel['both'][:,16,1].double()).square().mean((1,2))
                ix=int(selection.argmin())
                single=int(selection[1:15].argmin())+1
                data,theta=groups['test']
                states={k:read(x) for k,x in data.items()}
                base=states['base']
                # Verify explicitly against the released model, and prior held-out predictions.
                state_checks[key]={}
                for k,g in data.items():
                    yp=states[k][-1]
                    yy=batched(lambda xx:forward(xx,mask)[:,-1,1], (g[:,:16]*vis).contiguous())
                    err=float((yp-yy).abs().max())
                    state_checks[key][k]=err
                    assert err<2e-5,(key,k,err)
                    if k in ['base','motion','flipB']:
                        alias={'base':'original','motion':'replace_A9','flipB':'reverse_B'}[k]
                        saved=torch.from_numpy(ref[f'{scheme}_{seed}_{alias}'])
                        dif=float((yp-saved).abs().max())
                        state_checks[key][f'{k}_ref']=dif
                        assert dif<4e-5,(key,k,dif)
                    truth=g[:,16,1]
                    effects.append(dict(**meta,case=k,forecast_mse=mse(yp,truth),
                        prediction_change=mse(yp,base[-1]),target_change=mse(truth,data['base'][:,16,1]),
                        position_change=mse(pos(yp),pos(base[-1])),position_mse=mse(pos(yp),pos(truth)),
                        pre_ffn_change=mse(states[k][4],base[4]),post_ffn_change=mse(states[k][5],base[5])))
                for k,opp in [('base','oppositeB'),('remapA','bothMaps')]:
                    a,b=states[k][-1],states[opp][-1]
                    yt,ys=data[k][:,16,1],data[opp][:,16,1]
                    cm,dm=mse((a+b)/2,(yt+ys)/2),mse((a-b)/2,(yt-ys)/2)
                    joint=(mse(a,yt)+mse(b,ys))/2
                    assert abs(cm+dm-joint)<1e-7
                    geometry.append(dict(**meta,A_map=k,shared_MSE=cm,private_MSE=dm,combined_MSE=joint))
                for i in range(4):
                    row=dict(**meta,head=i+1)
                    for j in [18,20,22,24,26,28,30,29,31]:
                        a=base[1][:,i,j]
                        row[('A' if j%2==0 else 'B')+str(j//2)]=float(a.mean())
                    row['mean_max']=float(base[1][:,i,:].amax(-1).mean())
                    for k in ['motion','flipB','remapA','oppositeB']:
                        row[k+'_hdiff']=mse(states[k][0][:,i],base[0][:,i])
                    attention.append(row)
                # Held-out recombination and disjoint subset tests.
                crossed=recombine(states['motion'],states['flipB'])
                target=data['both'][:,16,1]
                test=(crossed.double()-target.double()).square().mean((1,2))
                for j in range(16):
                    all_masks.append(dict(**meta,motion_heads=nam(j),observation_heads=nam(15-j),
                                    selection_MSE=float(selection[j]),test_MSE=float(test[j])))
                additive=states['motion'][-1]+states['flipB'][-1]-base[-1]
                # Also test each change individually with heads from that donor and base otherwise.
                only_m=recombine(states['motion'],base)
                only_b=recombine(states['flipB'],base)
                row=dict(**meta,motion_heads=nam(ix),observation_heads=nam(15-ix),
                        patched=float(test[ix]),inverse=float(test[15-ix]),mean_random=float(test[1:15].mean()),
                        best_nontrivial=float(test[single]),direct=mse(states['both'][-1],target),
                        additive=mse(additive,target),motion_only=float(test[15]),map_only=float(test[0]),
                        patched_motion=mse(only_m[ix],data['motion'][:,16,1]),
                        patched_map=mse(only_b[15-ix],data['flipB'][:,16,1]),
                        other_motion=mse(only_m[15-ix],data['motion'][:,16,1]),
                        other_map=mse(only_b[ix],data['flipB'][:,16,1]))
                split_rows.append(row)
                print(key,nam(ix),nam(15-ix),'direct patch reversed add',*(round(row[c],6) for c in ('direct','patched','inverse','additive')),flush=True)
                for i in range(4):
                    for k,yset in [('motion',only_m),('flipB',only_b)]:
                        truth=data[k][:,16,1]
                        controls.append(dict(**meta,head=i+1,case=k,
                             one_head=mse(yset[1<<i],truth),leave_one_out=mse(yset[15-(1<<i)],truth),
                             unpatched=mse(base[-1],truth),all_heads=mse(states[k][-1],truth)))
                for name,rows in [('effects',effects),('heads',attention),('swaps',split_rows),('all_splits',all_masks),('one_head',controls),('paired_maps',geometry)]:
                    write_csv(name+'.csv',rows)
    audits={'torch':torch.__version__,'python':sys.version,'machine':platform.machine(),'system':platform.system(),
            'sha256':hashes,'checks':state_checks,'compiler':'inductor, cpp.threads=1, fullgraph=True',
            'batch':BATCH,'seconds':{k:dict(first=v[0],median_after_three=float(np.median(v[3:])),calls=len(v)) for k,v in timings.items()}}
    (OUT/'audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    print(audits['seconds'],flush=True)

if __name__=='__main__': main()
