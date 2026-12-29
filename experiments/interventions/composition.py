"""Where does the interaction between motion and B's observation direction appear?

At each boundary replace the jointly perturbed activation by the sum of the
two individual changes plus the original. Complete the frozen forward pass.
The four prompts have identical final B token. No parameters fitted.
"""
from study import (torch,nn,HERE,ROOT,OUT,SEEDS,BATCH,T,MoT,Probe,compiled,batched,
                   dataset,sample,generators,masks,mse,pos,write_csv,json,np,zipfile,io,nam,timings)

class Remainder(Probe):
    def from_pre(self,pre,prev):
        y=pre+self.m.ff[1](self.m.n2[1](pre))
        return prev+self.m.head[1](self.m.norm[1](y))
    def from_post(self,post,prev):
        return prev+self.m.head[1](self.m.norm[1](post))

@torch.inference_mode()
def main():
    m=MoT().eval()
    net=Remainder(m)
    inspect=compiled("inspect",net.inspect)
    pre=compiled("pre",net.from_pre)
    post=compiled("post",net.from_post)
    vis,mask,_=masks(7,2)
    def read(g):
        z=(g[:,:16]*vis).contiguous()
        return batched(lambda xx:inspect(xx,mask),z)
    route=sample("cycle",1024,generators(912940),"test")
    data,theta=dataset(4923171,4096)
    results=[]; lags=[]
    with zipfile.ZipFile(ROOT/'weights/weights.zip') as zz:
        for scheme in ('late','full'):
            for seed in SEEDS:
                name=f'cycle-{scheme}-mot-{seed}'
                m.load_state_dict(torch.load(io.BytesIO(zz.read('runs/'+name+'/model.pt')),map_location='cpu',weights_only=True))
                meta={'schedule':scheme,'seed':seed}
                sel=read(route)[1].mean(0)
                states=[read(data[k]) for k in ('base','motion','flipB','both')]
                prev=states[0][3]
                assert all(torch.equal(prev,h[3]) for h in states)
                target=data['both'][:,16,1]
                pred=states[3][-1]
                row=dict(**meta,unmodified=mse(pred,target))
                for j,fn,k in [(4,pre,'before_ffn'),(5,post,'after_ffn'),(6,None,'final')]:
                    h0,hu,hb,hjoint=[s[j] for s in states]
                    additive=hu+hb-h0
                    if fn is not None:
                        assert (batched(fn,hjoint,prev)-pred).abs().max()<2e-5
                        yp=batched(fn,additive,prev)
                    else:
                        yp=additive
                    row[k]=mse(yp,target)
                    row[k+'_vs_direct']=mse(yp,pred)
                    row[k+'_relative_interaction']=mse(additive,hjoint)/mse(hjoint,h0)
                results.append(row)
                # Select heads purely from a separate pass on the routing set.
                for frame in [9,10]:
                    which=int(sel[:,frame*2].argmax())
                    mass=states[0][1][:,which,frame*2]
                    distance=(theta[:,frame]-theta[:,15]).cos()
                    far=distance<0
                    near=distance>=0
                    lags.append(dict(**meta,frame=frame,head=which+1,
                        mean_mass=float(mass.mean()),near=float(mass[near].mean()),
                        far=float(mass[far].mean()),n_far=int(far.sum()),n_near=int(near.sum())))
                print(name, *(round(row[i],6) for i in ['unmodified','before_ffn','after_ffn','final']),flush=True)
    write_csv("composition.csv",results)
    write_csv("lags.csv",lags)
    (OUT/'composition_timing.json').write_text(json.dumps({k:dict(first=v[0],median_after_three=float(np.median(v[3:])),calls=len(v)) for k,v in timings.items()},indent=2)+'\n')
if __name__=='__main__':main()
