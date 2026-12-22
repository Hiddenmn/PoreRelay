"""Named tests of the three operations in the reconstruction."""
from names import (LABEL,FULL,DYN,TUBE,LOCAL,OUR,NOFILTER,CORE,HAND)
GATE='redis.trend_gate'
def recurring(a):return a+'~front'
PRIMARY=recurring(CORE)
TREE=recurring('contrast.chain')
FIXED=recurring('contrast.fixed')
SKIP=recurring('contrast.anchor')
NOPATH=recurring(GATE)
POST=GATE+'~fixedfront'
LOOSE=GATE+'~driftfront'
MOVE=recurring('redis.trend_free')
WHOLE=recurring('redis.trend_whole')
COST=recurring('contrast.amplitude')
POSTOLD=NOFILTER+'~fixedfront'
SHORT=CORE+'~step'
LITE=recurring('redis.trend_path')
PATCH=recurring('contrast.pointwise')
BYPASS=CORE+'~bypass'
NOSEAL=recurring('redis.trend_noaccess')
NEW={
 PRIMARY:'PoreRelay',
 TREE:'Chain in place of tree',
 FIXED:'Fixed tree inputs',
 SKIP:'No decoder',
 NOPATH:'No competing paths',
 PATCH:'Pointwise evidence',
 BYPASS:'Bypass paths at inference',
 SHORT:'One interface step',
 CORE+'~quick':'Quarter-length rollout',
 CORE+'~half':'Half-length rollout',
 CORE+'~flat':'Linear neighbourhood',
 CORE+'~planes':'In-plane neighbours',
 CORE+'~cooled':'Fixed local response',
 POST:'Add fixed paths after training',
 LOOSE:'Add unbalanced fixed paths',
 POSTOLD:'Tree baseline with fixed paths',
 recurring(FULL):'Tree baseline with interface',
 recurring(NOFILTER):'Unsmoothed tree with interface',
 MOVE:'Free path update',
 WHOLE:'One count per volume',
 COST:'Fixed costs with fitted gain',
 LITE:'Fixed costs and gain',
 NOSEAL:'Keep enclosed pockets',
 recurring('redis.trend_euclid'):'Constant voxel costs',
 recurring('redis.trend_size'):'One count per aperture',
 recurring('through.lift'):'Counts on two-sided branches',
 recurring('redis.base_lift'):'Untapered branch fit',
 recurring('matched.filter'):'With smoothing',
 recurring('redis.native_lift'):'With auxiliary loss',
}
# Regions of the study use distinct readouts, never distinct trained weights for the same parent.
CHOICES=[PRIMARY,LITE,COST,WHOLE,MOVE,NOPATH]
def terms(chosen):
    if chosen not in CHOICES:raise ValueError(chosen)
    old=LABEL.copy()
    old[OUR]='Two balanced updates'
    old[CORE]='After path redistribution'
    names={**old,**NEW}
    names[PRIMARY]='Learned costs and interface'
    names[chosen]='PoreRelay'
    assert len(names)==len(set(names.values()))
    return names

def design(chosen):
    if chosen not in CHOICES:raise ValueError(chosen)
    def others(v):return [m for m in dict.fromkeys(v) if m!=chosen]
    group=others([FULL,DYN,TUBE,LOCAL,OUR,HAND,POSTOLD,
           TREE,FIXED,SKIP,NOPATH,PATCH,CORE,SHORT,POST,COST,WHOLE,MOVE,NOSEAL,BYPASS,PRIMARY])
    pak=list(dict.fromkeys([chosen,NOPATH,COST,POST,POSTOLD,PRIMARY]))
    spots=list(dict.fromkeys([chosen,NOPATH,COST,POST,PRIMARY]))
    keep=list(dict.fromkeys([chosen,TREE,FIXED,SKIP,NOPATH,PATCH,SHORT,POST,COST,POSTOLD,
                         MOVE,WHOLE,NOSEAL,BYPASS,PRIMARY,CORE+'~half',CORE+'~flat',CORE+'~planes']))
    links=list(dict.fromkeys([chosen,NOPATH,COST,POST,SHORT,POSTOLD,BYPASS]))
    return dict(choice=chosen,run=list(NEW),retain=keep,contrasts=group,pak=pak,diagonal=spots,test_links=links,
                pak_links=list(dict.fromkeys([chosen,NOPATH,POST])),holdout_contrasts=others([FULL,DYN,TUBE,LOCAL,OUR,*spots]))
