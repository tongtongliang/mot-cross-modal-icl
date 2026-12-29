"""Hold-out replication, token routing and controlled averaging of intact cache entries.
After study.py, run python confirm.py. No new parameters or parameter updates.
"""
from study import (torch, nn, HERE, ROOT, OUT, SEEDS, BATCH, T, RADIUS, MoT, Probe, compiled, batched,
                   dataset, sample, generators, masks, mse, pos, write_csv, json, np, zipfile, io, nam, timings)
from math import pi
from torch.nn import functional as F

def ax(z,p,s):
    a=p[:,None]+s[:,None]*(z-z[:,15:16])
    r=1+RADIUS*a.cos()
    return torch.stack((r*z.cos(),r*z.sin(),RADIUS*a.sin()),-1).float().contiguous()

def paired_sequence(n,seed):
    base,theta,om,phases,signs=sample('cycle',n,generators(seed),'test',True)
    p,s=phases[:,0],signs[:,0]
    assert torch.equal(ax(theta,p,s),base[:,:,0])
    def make(z,ang=p,sign=s):
        y=base.clone()
        y[:,:,0]=ax(z,ang,sign)
        return y
    # Replace omega_4. This moves both A9 and A10 through a common angle.
    # The transition A9 -> A10 and the target do not change.
    new=0.3+1.2*torch.rand(n,generator=torch.Generator().manual_seed(seed+152),dtype=torch.float64)
    def shifted(j,u):
        t=theta.clone()
        diff=u-om[:,j]
        t[:,:j+1]-=2*diff[:,None]
        t[:,j+1:j+7]-=diff[:,None]
        if j==3: t[:,16]+=diff
        other=om.clone()
        other[:,j]=u
        assert torch.allclose(t.diff(),other[:,torch.arange(16)%6])
        return t
    t=shifted(4,new)
    pair=make(t)
    assert torch.equal(pair[:,11:],base[:,11:])
    assert torch.allclose(t[:,10]-t[:,9],theta[:,10]-theta[:,9])
    # Swap adjacent angular increments. This keeps A9 and A11 fixed and only alters A10.
    alt=om.clone()
    alt[:,3],alt[:,4]=om[:,4],om[:,3]
    z=torch.cat([theta[:,0:1],theta[:,0:1]+alt[:,torch.arange(16)%6].cumsum(1)],1)
    assert torch.allclose(z[:,15],theta[:,15])
    a=phases[:,None]+signs[:,None]*(z-z[:,15:16])[:,:,None]
    r=1+RADIUS*a.cos()
    swap=torch.stack([r*z.cos()[:,:,None],r*z.sin()[:,:,None],RADIUS*a.sin()],-1).float()
    assert torch.allclose(swap[:,9],base[:,9],atol=1e-6)
    assert torch.allclose(swap[:,11:16],base[:,11:16],atol=1e-6)
    swap[:,:10]=base[:,:10] # any roundoff at identical visible coordinates
    swap[:,11:16]=base[:,11:16]
    def amap(k):
        # Uniform quadrature of the independent nuisance maps at fixed z.
        return ax(theta,p+k%8*(2*pi/8),s if k<8 else -s)
    def turn(k):
        return ax(shifted(3,torch.full_like(p,0.3+1.2*(k+.5)/16)),p,s)
    return pair,swap,amap,turn

class WholeCache(Probe):
    def cache(self,x):
        a=self.tokenize(x,0)[2]
        return a.permute(1,0,2,3,4).contiguous()

    def bcache(self,x):
        hx,q,kv=self.tokenize(x,1)
        return kv.permute(1,0,2,3,4).contiguous()

    def predict(self,a,b,xb,mask):
        h,q,_=self.tokenize(xb,1)
        kv=torch.stack([a,b],4).flatten(3,4)
        z=F.scaled_dot_product_attention(q[:,:,-1:,:],kv[:,0],kv[:,1],attn_mask=mask[-1:,:])
        return self.finish(z.squeeze(2),h[:,-1],xb[:,-1])[0]

def avg(a):
    return float(a.double().mean())

@torch.inference_mode()
def main():
    model=MoT().eval()
    reader=WholeCache(model)
    cmp=compiled('inspect',reader.inspect)
    out=compiled('finish',reader.finish)
    record=compiled('A_entry',reader.cache)
    record_b=compiled('B_entry',reader.bcache)
    predict=compiled('predict',reader.predict)
    vis,mask,_=masks(7,2)
    def read(g):
        z=(g[:,:16]*vis).contiguous()
        return batched(lambda xx:cmp(xx,mask),z)
    def mix(u,v,heads):
        assert torch.equal(u[2],v[2]) and torch.equal(u[3],v[3])
        zz=torch.where(heads[None,:,None],u[0],v[0])
        return batched(out,zz,u[2],u[3])[0]
    n=4096
    seed_new=4923171
    # Unlabeled selection set, independent both from the new sample and study.py.
    route_x=sample("cycle",1024,generators(912940),"test")
    data,theta=dataset(seed_new,n)
    pair,data['move10'],amap,turn=paired_sequence(n,seed_new)
    data['pair']=pair
    base=data['base']
    assert torch.equal(amap(0),base[:,:,0])
    target=base[:,16,1]
    route_rows=[]; checks=[]; summary=[]; stages=[]; metrics=[]; raw={}
    def a_record(x):
        return batched(record,(x[:,:T]*vis[:,0]).contiguous())
    def b_record(g):
        return batched(record_b,(g[:,:T,1]*vis[:,1]).contiguous())
    def ask(a,b):
        return batched(lambda aa,bb,xx:predict(aa,bb,xx,mask),a,b,(base[:,:T,1]*vis[:,1]).contiguous())
    b_truth=data['flipB'][:,16,1]
    with zipfile.ZipFile(ROOT/'weights/weights.zip') as zz:
        for scheme in ('late','full'):
            for seed in SEEDS:
                name=f'cycle-{scheme}-mot-{seed}'
                model.load_state_dict(torch.load(io.BytesIO(zz.read('runs/'+name+'/model.pt')),map_location='cpu',weights_only=True))
                meta={'schedule':scheme,'seed':seed}
                # No outcome labels or counterfactual outputs used to assign heads.
                route=read(route_x)[1].mean(0)
                use_a=route[:,::2].sum(-1)>.5
                ix=sum(2**i for i,v in enumerate(use_a) if v)
                st={k:read(data[k]) for k in ['base','motion','flipB','both','pair','move10','remapA']}
                h=st['base']
                att=h[1].mean(0)
                for j in range(4):
                    top=int(att[j].argmax())
                    route_rows.append(dict(**meta,head=j+1,source='A' if use_a[j] else 'B',
                        source_weight_select=avg(route[j,::2].sum()),source_weight_test=avg(att[j,::2].sum()),
                        top=('B' if top%2 else 'A')+str(top//2),top_weight=avg(att[j,top]),
                        A9=avg(att[j,18]),A10=avg(att[j,20]),B14=avg(att[j,29]),
                        top_frequency=avg(h[1][:,j].argmax(-1)==top)))
                # Verify the replication against unmodified and held-out combined examples.
                direct=st['both'][-1]
                both=data['both'][:,16,1]
                crossed=mix(st['motion'],st['flipB'],use_a)
                reverse=mix(st['motion'],st['flipB'],~use_a)
                add=st['motion'][-1]+st['flipB'][-1]-h[-1]
                # Swap two independent simulated changes that occur at the same final query.
                x10=mix(st['move10'],st['flipB'],use_a)
                # analytic truth: at frame 16 the anchored sign has its opposite
                _,_,om,ph,sg=sample('cycle',n,generators(seed_new),'test',True)
                u16=theta[:,15]+om[:,4]
                a16=ph[:,1]-sg[:,1]*om[:,4]
                r16=1+RADIUS*a16.cos()
                y10=torch.stack([r16*u16.cos(),r16*u16.sin(),RADIUS*a16.sin()],-1).float()
                combo=data['move10'].clone()
                combo[:,:,1]=data['flipB'][:,:,1]
                combo[:,16,1]=y10
                got=read(combo)[-1]
                row=dict(**meta,Aheads=nam(ix),Bheads=nam(15-ix),
                         natural=mse(direct,both),recombined=mse(crossed,both),reversed=mse(reverse,both),
                         additive=mse(add,both),only_motion=mse(st['motion'][-1],both),
                         only_B=mse(st['flipB'][-1],both),move10_recombined=mse(x10,y10),move10_direct=mse(got,y10))
                summary.append(row)
                def log(case,y,truth=target):
                    metrics.append(dict(**meta,case=case,MSE=mse(y,truth),forecast_change=mse(y,h[-1]),
                         truth_change=mse(truth,target),position_MSE=mse(pos(y),pos(truth)),
                         position_change=mse(pos(y),pos(h[-1]))))
                for k in st:
                    log(k,st[k][-1],data[k][:,16,1])
                # Conditional-mean interventions on the *entire* KV record, all heads.
                ac=a_record(base[:,:,0]); bc=b_record(base); fb=b_record(data['flipB'])
                mm=0.;tm=0.
                for k in range(16):
                    aa=a_record(amap(k))
                    at=a_record(turn(k))
                    mm=mm+aa/16
                    tm=tm+at/16
                # omega_3 only affects time 9 in the visible A suffix.
                tm[:, :, :, 10:]=ac[:,:,:,10:]
                ret=ask(ac,bc)
                back=ask(ac,fb)
                ctl=ask(a_record(data['motion'][:,:,0]),bc)
                e=max((ret-h[-1]).abs().max().item(),(back-st['flipB'][-1]).abs().max().item(),
                      (ctl-st['motion'][-1]).abs().max().item())
                assert e<2e-5,e
                checks.append(dict(**meta,max_replay_delta=e))
                y_mean=ask(mm,bc)
                y_blur=ask(tm,bc)
                y_b=ask(ac,(bc+fb)*.5)
                log('A_map_average',y_mean)
                log('A_turn_average',y_blur)
                log('B_direction_average',y_b)
                log('opposite_direction_truth',y_b,b_truth)
                # Change in hidden representation under A remapping through the same model.
                for loc,idx in [('head_outputs',0),('before_ffn',4),('after_ffn',5),('forecast',6)]:
                    denom=avg(h[idx].double().var(0,unbiased=False))
                    stages.append(dict(**meta,stage=loc,variance=denom,**{
                        c:mse(h[idx],st[c][idx]) for c in ('remapA','motion','flipB','pair','move10')}))
                # Per-example squared errors retained for paired comparisons.
                v={'direct':direct,'mix':crossed,'reverse':reverse,'add':add}
                raw[name]=torch.stack([((x-both)**2).mean(-1) for x in v.values()]+[
                    ((x-target)**2).mean(-1) for x in [ret,y_mean,y_blur,y_b]],
                    dim=0).numpy()
                print(name,nam(ix),nam(15-ix),
                    'natural mix reverse',*(round(row[k],6) for k in ['natural','recombined','reversed']),
                    'Amap Aturn Bdir', *(round(mse(y,target),6) for y in [y_mean,y_blur,y_b]),flush=True)
                for f,rows in [('routing',route_rows),('replicate',summary),('replicate_effects',metrics),('stages',stages),('cache_checks',checks)]:
                    write_csv(f+'.csv',rows)
    np.savez_compressed(OUT/'confirm_errors.npz',**raw)
    (OUT/'confirm.json').write_text(json.dumps(dict(trials=n,seed=seed_new,selection_seed=912940,
         error_order=['direct','mix','reverse','additive','base','A_map_average','A_turn_average','B_direction_average'],
         seconds={k:dict(first=v[0],median_after_three=float(np.median(v[3:])),calls=len(v)) for k,v in timings.items()}),indent=2)+'\n')

if __name__=='__main__':main()
