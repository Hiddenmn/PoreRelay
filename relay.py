"""Train, reconstruct or score one field. Examples are in README.md."""
from pathlib import Path
import argparse
from run import runner,read,write,digest,check,torch,np,threadpool_limits,ZONE,registry,SEEDS
from aperture.packets import npz,validated
from variant import check_variant as previous, predict as tree_predict
from front_spec import terms,NEW
import frontier

OUR=registry['choice']
LABEL=terms(OUR)

def check_variant(split,name):
    check(name in registry['methods'],'No such method')
    if name in NEW:
        parent,_=frontier.parse(name)
        return previous(split,parent)
    return previous(split,name)

def predict(net,cfg,obs,name):
    if name in NEW:return frontier.predict(net,cfg,obs,name)
    return tree_predict(net,cfg,obs,name)

def list_methods():
    for k in registry['methods']:
        print(f"{k:38} {LABEL[k]}")

def fit(args):
    check(args.method not in ('clip','nearest'),'This rule needs no training')
    base=check_variant('train',args.method)
    check(not args.output.exists(),'Select an unused output directory')
    runner.train(args.data,args.output,args.source,base,SEEDS[args.index],device=args.device)
    print('Trained',base,'on',args.source,'at',args.output)

@torch.inference_mode()
def infer(args):
    check(not args.output.exists(),'Select an unused output directory')
    rule=args.method in ('nearest','clip')
    if rule:
        check(not args.model,'The specified rule needs no weights.')
        obs=runner.observations(args.bands,'cpu',True,None)
        if args.method=='nearest':
            from visibility import nearest
            p=nearest(obs)[0]
        else:
            from aperture.classical import predict as distance
            p=distance(obs,['clip'])['clip']
        model_tag=None
        source=None
        seed=0
    else:
        check(args.model,'Use --model with a trained model directory.')
        base=check_variant('predict',args.method)
        info=read(args.model/'model.json')
        check(info['settings']['arm']==base,'Requested method needs a '+base+' checkpoint')
        net,cfg=runner.load_model(args.model,device=args.device)
        source,seed=info['source'],cfg['seed']
        runner.runtime(seed)
        model_tag=info['state']
        obs=runner.observations(args.bands,args.device,True,None)
        p=predict(net,cfg,obs,args.method)
    raw=p[ZONE]
    arr=np.ascontiguousarray(raw,dtype='f2')
    if args.method=='nearest':
        arr[(arr>=.5)&(raw<.5)]=np.nextafter(np.float16(.5),np.float16(0))
    check(arr.shape==(obs.gap,320,320),'Wrong prediction shape')
    check(np.isfinite(arr).all() and 0<=arr.min() and arr.max()<=1,'Invalid scores')
    if args.pak:
        check(obs.gap==32,'Native Pak conversion expects a 32-plane network gap')
        arr=arr.astype('f4').reshape(16,2,160,2,160,2).mean((1,3,5),dtype='f4')
    args.output.mkdir(parents=True)
    pred=npz(args.output/'predictions.npz',oil=arr)
    write(args.output/'forecast.json',dict(method=args.method,source=source,seed=seed,model=model_tag,pak=args.pak,
            bands=digest(args.bands),dry=digest(args.bands.with_name('dry.npz')),scores=pred))
    print(LABEL[args.method],arr.shape,'oil voxels:',int((arr>=.5).sum()),'file:',args.output/'predictions.npz')

def score_pak(bands,truth,p):
    from aperture.measure import patches,connections
    from aperture.panelmetrics import jaccard
    with np.load(bands,allow_pickle=False) as z:
        lo=z['low'][-1,16:336:2,16:336:2]>=3
        hi=z['high'][0,16:336:2,16:336:2]>=3
    with np.load(truth,allow_pickle=False) as z:
        y=z['oil'].astype(bool)
        valid=z['valid'].astype(bool) if 'valid' in z.files else np.ones_like(y)
    check(valid.shape==y.shape and valid.any() and not np.any(y&~valid),'Invalid mask for Pak')
    check(y.shape==p.shape==(16,160,160),'Native Pak mask: 16 by 160 by 160')
    a,b=patches(lo),patches(hi)
    def links(mask):return connections(lo,mask,hi,a,b)
    m=(p>=.5)&valid
    t,r=links(m),links(y)
    return dict(oil=jaccard(m,y),centre=jaccard(y[6:10],m[6:10]),
                linked=int((r&t).sum()),spurious=int((t&~r).sum()),
                missed=int((r&~t).sum()),shared=int(links(m&y).sum()),
                hit=int((m&y).sum()),positive=int(m.sum()),true=int(y.sum()),union=int((m|y).sum()))

def score(args):
    h=read(args.folder/'forecast.json')
    validated(args.bands,h['bands'])
    validated(args.bands.with_name('dry.npz'),h['dry'])
    with np.load(validated(args.folder/'predictions.npz',h['scores'])) as data:
        p=data['oil'].astype('f4')
    if h.get('pak'):
        stats=score_pak(args.bands,args.truth,p)
    else:
        case=runner.case(args.bands,args.truth)
        stats,_=case.evaluate({'oil':p},dict(arm=h['method'],trial='primary'),False)
    print('IoU %.4f%%, central IoU %.4f%%, links %d, false links %d'%(
            stats['oil'],stats['centre'],stats['linked'],stats['spurious']))
    if args.save:
        check(not args.save.exists(),'Choose a new filename')
        write(args.save,stats)

def verify():
    from variant import split_name
    for f,code in registry['operations'].items():
        validated(Path(__file__).parent/f,code)
    for name in registry['methods']:
        if name not in ('clip','nearest'):
            base=check_variant('run',name)
            assert base==(frontier.parse(name) if name in NEW else split_name(name))[0]
            assert runner.config(base,SEEDS[0])['steps']==1400
    print(len(registry['methods']),'methods;',len(SEEDS),'seeds; main model:',registry['choice'])

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cmds=cli.add_subparsers(dest='action',required=True)
    cmds.add_parser('list')
    cmds.add_parser('verify')
    a=cmds.add_parser('train')
    b=cmds.add_parser('predict')
    c=cmds.add_parser('score')
    for m in (a,b):
        m.add_argument('--device',default='cuda',choices=['cpu','cuda'])
        m.add_argument('--method',choices=registry['methods'],default=OUR)
        m.add_argument('--output',type=Path,required=True)
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--source',choices=['BC','WF'],required=True)
    a.add_argument('--index',default=0,type=int,choices=range(len(SEEDS)))
    b.add_argument('--model',type=Path)
    b.add_argument('--pak',action='store_true',help='Average 2x2x2 scores onto native dolomite voxels')
    for m in (b,c):
        m.add_argument('--bands',type=Path,required=True)
    c.add_argument('--folder',type=Path,required=True)
    c.add_argument('--truth',type=Path,required=True)
    c.add_argument('--save',type=Path)
    args=cli.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        if args.action=='verify':verify()
        elif args.action=='list':list_methods()
        elif args.action=='train':fit(args)
        elif args.action=='predict':infer(args)
        else:score(args)
if __name__=='__main__':main()
