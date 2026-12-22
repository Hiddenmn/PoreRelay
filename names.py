"""The same identifiers appear in per-case records, plots, tables and released code."""
FULL='crown.p2r10_full'
SLIM='crown.p0r0_noaux'
DYN='arch.dynds'
LOCAL='kernel.local'
TUBE='tubular.dynds'
NOFILTER='crown.p2r10_nofilter'
SOFT=NOFILTER+'~joint'
HAND=NOFILTER+'~fixedcontour'
OUR='redis.trend_lift~contour'
CORE='redis.trend_lift'
AMP='contrast.amplitude~contour'
POINT='contrast.pointwise~contour'
NO='redis.trend_gate~contour'
FREE='redis.trend_free~localfit'
GLOB='redis.trend_whole~global'
SIZE='redis.trend_size~bins'
THRU='through.lift~through'
NOACCESS='redis.trend_noaccess~contour'
GEOM='redis.trend_path~contour'
CHAIN='contrast.chain~bins'
LABEL={
 'clip':'Signed distance',
 'nearest':'Nearest phase',
 'dry':'3D U-Net',
 'cascade_dry':'Cascaded U-Nets',
 'peer.segresnet':'SegResNet',
 'peer.swin':'Swin UNETR',
 DYN:'DynUNet',
 'arch.deconv_dry':'SegResNet + geometry',
 'med.small_dry':'MedNeXt + geometry',
 'arch.dynds_dry':'DynUNet + geometry',
 'denoise.ddim':'Conditional diffusion',
 'atten.ddim':'Two-face diffusion',
 'kernel.space':'Global kernel',
 LOCAL:'Tiled kernel',
 'detour.p2r10_near_local':'Pore-distance decoder',
 'pool.p2r10_full':'Tree filter',
 'pool.p2r10_one':'One quadratic step',
 TUBE:'DynUNet + clDice',
 FULL:'Tree + decoder',
 SLIM:'Reduced tree + decoder',
 NOFILTER:'No smoothing',
 'crown.p2r10_notaper':'No attenuation',
 'crown.p2r10_noaux':'No auxiliary loss',
 FULL+'+closed':'Tree + decoder + exclusion',
 NOFILTER+'+closed':'No smoothing + exclusion',
 NOFILTER+'~contour':'No smoothing + local fit',
 HAND:'Fixed-path readout',
 SOFT:'Soft readout',
 'redis.trend_gate':'Neither update',
 NO:'No path update',
 'redis.trend_euclid~contour':'Unit costs',
 'redis.trend_path':'Geometry only, no local fit',
 GEOM:'Geometry, unit gain',
 AMP:'Geometry, learned gain',
 POINT:'Local scores instead of paths',
 CORE:'No local fit',
 CORE+'~localfit':'Unbalanced local fit',
 'redis.trend_free':'Free paths, no local fit',
 'redis.trend_free~contour':'Free paths, balanced local fit',
 FREE:'Both updates free',
 GLOB:'Global count',
 SIZE:'Counts by aperture',
 THRU:'Two-sided components',
 NOACCESS:'No exclusion',
 CHAIN:'Chain + aperture counts',
 'contrast.chain~contour':'Chain + tree counts',
 'redis.base_lift~contour':'Remove attenuation',
 'redis.native_lift~contour':'Restore auxiliary loss',
 'matched.filter~contour':'Restore smoothing',
 'contrast.fixed~contour':'Fixed tree fit',
 'contrast.anchor~contour':'No 3D decoder',
 OUR:'PoreRelay',
}
REFS={'dry':'UNet3','peer.segresnet':'SegRes','peer.swin':'swinpub',DYN:'MONAI',
      TUBE:'CLDice','med.small_dry':'MedNeXt','clip':'SDF',
      'atten.ddim':'Meng','denoise.ddim':'DDIM',FULL:'Release'}
def known(arms):
    assert set(arms)<=set(LABEL),set(arms)-set(LABEL)
    assert len(LABEL)==len(set(LABEL.values()))
def order(arms):
    known(arms)
    return [k for k in LABEL if k in set(arms)]
def family(k):
    n=list(LABEL).index(k)
    if n<2:return 'Geometric'
    if n<10 or k==TUBE:return 'Direct'
    if n<12:return 'Diffusion'
    if n<17:return 'Nonlocal'
    if n<28:return 'Tree + decoder'
    return 'PoreRelay'
