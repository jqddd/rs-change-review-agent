from support import *
import os,time,hashlib,json,sys,random,math,resource,argparse
from pathlib import Path as P
from pack import arr,root
sys.path.insert(0,str(P(os.environ['D'])/'memory_control'))
import mac_pressure as mp
out=root/'auxmodels';out.mkdir(exist_ok=True)
def sample(blocks):
    groups=[]
    for who in blocks:
        v=json.loads((arr/f'{who}.json').read_text())
        k=list(v);n=len(v)
        assert np.array_equal([u['index'] for u in v.values()],np.arange(n))
        groups.extend([u['parent'] for u in v.values()])
    return np.array(groups)
def fold_of(groups,n=5):
    tmp=sorted(set(groups),key=lambda a:hashlib.sha256(('tile-cv-62-'+a).encode()).hexdigest())
    idx={v:i%n for i,v in enumerate(tmp)}
    return np.array([idx[v] for v in groups])
def batt(blocks,name='desc'):
    return np.concatenate([np.load(arr/f'{x}_{name}.npy',allow_pickle=False,mmap_mode='r')for x in blocks],axis=0)
def resources(device,start):
    vm=mp.memory();own=mp.usage()['footprint_mib']
    gpu=torch.mps.driver_allocated_memory()/2**20 if device=='mps'else 0
    if vm['pressure']!=1 or vm['swap_mib']>start['swap_mib']+352 or own>2600 or gpu>1700:
        raise RuntimeError(f'limit {vm} {own} {gpu}')
    return {**vm,'proc':round(own),'gpu':round(gpu)}
class Training:
    def __init__(self,cfg):
        torch.set_num_threads(2)
        self.start=mp.memory()
        self.cfg=cfg;self.device=cfg.device
        if cfg.device=='mps':
            assert torch.backends.mps.is_available()
            torch.mps.set_per_process_memory_fraction(.13)
        print('start',vars(cfg),resources(self.device,self.start),flush=True)
        blocks=['dev','add']
        self.group=sample(blocks)
        self.fold=fold_of(self.group)
        self.x=torch.from_numpy(batt(blocks))
        self.t=torch.from_numpy(batt(blocks,'frac'))
        assert len(self.x)==len(self.t)==len(self.fold)==732
        print('training data',len(self.group),'parents',len(set(self.group)),resources(self.device,self.start),flush=True)
    def train(self,fold):
        c=self.cfg;device=self.device
        seed=67103+7*fold+121*c.seed
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        use=np.nonzero(self.fold!=fold)[0];test=np.nonzero(self.fold==fold)[0]
        assert not (set(self.group[use])&set(self.group[test]))
        model=Support(c.width).to(device)
        if device=='cpu':model=model.to(memory_format=torch.channels_last)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.015,foreach=False)
        train_count=len(use)//c.batch
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,.004,epochs=c.epochs,steps_per_epoch=train_count,pct_start=.12,div_factor=7,final_div_factor=12)
        name=f'w{c.width}_s{c.seed}_f{fold}'
        print(name,'num parameters',sum(k.numel()for k in model.parameters()),'train/valid',len(use),len(test),flush=True)
        start=time.perf_counter();log=[]
        for epoch in range(c.epochs):
            model.train();idx=np.random.permutation(use);running=0.;stats=resources(device,self.start)
            for cur in range(train_count):
                if cur%10==0:stats=resources(device,self.start)
                ii=idx[cur*c.batch:cur*c.batch+c.batch]
                x,y=self.x[ii].to(device),self.t[ii].to(device)
                if random.random()<.5:x,y=x.transpose(2,3),y.transpose(2,3)
                for dim in [2,3]:
                    if random.random()<.5:x,y=x.flip(dim),y.flip(dim)
                if c.noise:
                    x=x+torch.randn((len(ii),19,1,1),device=device)*c.noise
                pred=model(x);err=loss(pred,y)
                opt.zero_grad(set_to_none=True);err.backward()
                opt.step();sched.step();running=running+err.detach()
            measure=(running/train_count).item();assert math.isfinite(measure)
            report=dict(name=name,epoch=epoch+1,warm=round(time.perf_counter()-start,2),loss=round(measure,5),**stats)
            if epoch==0 or (epoch+1)%4==0 or epoch+1==c.epochs:
                if len(test):
                    model.eval();blocks=[]
                    with torch.inference_mode():
                        for j in range(0,len(test),c.batch):blocks.append(model(self.x[test[j:j+c.batch]].to(device)).cpu())
                    pr=torch.cat(blocks).sigmoid();g=self.t[test]
                    report['valid_f1']=round((2*((pr>.50)*g).sum()/((pr>.50).sum()+g.sum()+1e-6)).item(),5)
                    report['empty_rate']=round(((pr.flatten(1).amax(1)>.50)[g.sum((1,2,3))==0]).float().mean().item(),4)
                print(report,flush=True)
            log.append(report)
            if epoch+1 in (8,16,24,32,c.epochs):
                path=out/f'{name}_e{epoch+1}.npz'
                np.savez(path,**{k:q.detach().cpu().numpy() for k,q in model.state_dict().items()})
                (out/(name+'.json')).write_text(json.dumps(dict(config=vars(c),log=log,train=use.tolist(),hold=test.tolist()),indent=1))
        del model,opt,sched,running,err,pred
        if device=='mps':torch.mps.empty_cache()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=('cpu','mps'),default='mps')
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--noise',type=float,default=.065)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--fold',nargs='+',type=int,default=[0])
    p=p.parse_args()
    assert all(i in (-1,0,1,2,3,4)for i in p.fold)
    with mp.one_batch():
        m=Training(p)
        for fold in p.fold:m.train(fold)
if __name__=='__main__':main()
