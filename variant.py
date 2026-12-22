"""In-house controls that reuse a trained predictor, without changing any external baseline."""
from run import *
from aperture.d8balance import isolated_tensor
from aperture.micro import project
from aperture.conserve import ratio,Redistribute,strata
from aperture.d8pledge import arrival_ratio
from aperture.elastic import Flex,layout
from aperture.boundary import calibrate
SURFACE=('localrank','mixrank','localfit','mixfit','radialfit','radialrank',
         'contour','global','bins','fixedcontour','through')
MODES=('one','purity','dual','read','both','smooth','contrast','component','gentle','adaptive',
       'uniform','arrival','phase','screen','free','freespace','first','amount','joint','interface','composed')
def split_name(label):
    key,mark,form=label.partition('~')
    if mark:
        assert form in MODES+SURFACE and key.startswith(('crown.','mark.','cohere.','balance.','redis.','pledge.','veil.','contrast.','order.','matched.','through.'))
        return key,form
    if label.endswith('+closed'):
        return label[:-7],'closed'
    return label,None

def check_variant(split,arm):
    base,form=split_name(arm)
    register(base)
    if split not in ('dev','validation'):
        guard(split,base)
        when=read(OUT/'decision.json')
        assert form is None or arm in when['readouts']
        for name,record in when['operations'].items():
            assert digest(OUT/name)==record,name
    return base

def shield(x,base,closed=None):
    if base.endswith('_noaccess') or base in ('contrast.ungated','through.noaccess'):
        return torch.zeros_like(x.dry,dtype=torch.bool)
    return isolated_tensor(x) if closed is None else closed

@torch.inference_mode()
def modify(x,z,closed,form):
    if form=='through':
        from aperture.exposed import strata as both
        delta=calibrate(x,z,closed,'local')-z
        return Redistribute.apply(z,delta,both(x,closed))
    if form=='fixedcontour':
        z=Redistribute.apply(z,ratio(x,0.),strata(x,closed))
        form='contour'
    if form in ('contour','global','bins'):
        # A local conditional logit may propose a change of oil amount.
        # Keep just the proposed changes of location in each stratum.
        delta=calibrate(x,z,closed,'local')-z
        subdivisions={'global':'whole','bins':'size','contour':'tree'}
        return Redistribute.apply(z,delta,strata(x,closed,subdivisions[form]))
    if form in SURFACE:
        name='local' if form.startswith('local') else 'combined' if form.startswith('mix') else 'radial'
        z=calibrate(x,z,closed,name)
        if form.endswith('fit'):return z
        form='arrival'
    if form not in MODES[10:]:
        return project(x,z,closed,form)
    if form in ('amount','joint','interface','composed'):
        z=project(x,z,closed,{'amount':'dual','interface':'read','composed':'both','joint':'both'}[form])
    if form in ('uniform','arrival','first','freespace','composed'):
        g=ratio(x,0.,0. if form=='uniform' else .35)
    else:
        g=arrival_ratio(x,z.sigmoid(),'fixed',z.new_zeros(()),1.)
    if form in ('free','freespace'):
        y=z+g*x.cut(x.other[:,:1]>0)
    elif form in ('screen','joint','amount','interface'):
        ix,par,c=layout(x,closed)
        y=Flex.apply(z,g,ix,par,c*.25)
    else:
        ix=strata(x,closed,'parent' if form=='first' else 'tree')
        y=Redistribute.apply(z,g,ix)
    return y.masked_fill(x.cut(closed),-7.)

@torch.inference_mode()
def predict(net,cfg,x,arm):
    base,form=split_name(arm)
    assert base==cfg['arm']
    output=runner.conditioned_prediction(net,runner.prepare(x,cfg),{**runner.OPTIONS,'amp':True})
    if form is None:return output['oil']
    if form=='closed':
        shut=x.cut(isolated_tensor(x))[0,0].cpu().numpy()
        return np.where(shut,np.float32(.00091),output['oil'])
    z=torch.logit(torch.as_tensor(output['oil'],device=x.dry.device)[None,None],eps=1.e-6)
    x.other=x.other[:,:5].clone()
    closed=shield(x,base)
    ans=modify(x,z.masked_fill(x.cut(closed),-7.),closed,form)
    return ans.sigmoid()[0,0].cpu().numpy()
