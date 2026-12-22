"""Check the three modified initial fits against dense linear algebra."""
from run import runner, torch, np, threadpool_limits
from aperture import d8hierarchy as H, d8redis, retained
from aperture.envelope import describe
from aperture.d8data import Sample


def test_derivative(rng, mode, dry, geo, ids):
    h = H.State(geo, dry, ids, 2).alter(mode)
    a = rng.normal(size=dry.shape)
    w = rng.uniform(.1, 2., dry.shape)
    s = rng.uniform(.1, 3., 2)
    val = h.run(a, w, s, True)
    v = rng.normal(size=val.shape)
    dx, ds = h.backward(v, s)
    A, W, S = [torch.tensor(t, requires_grad=True) for t in (a, w, s)]
    level = torch.from_numpy(h.stop/3.)
    parent = torch.from_numpy(h.start/3.)
    t = torch.where(parent == 0., 0., (parent.clamp(min=.01)/level)**S[0])
    q = S[1]*(level-parent*t*t)
    beta, offsets = retained.reference(h.fit, A.ravel()[h.points], W.ravel()[h.points], q, t)
    p, X, idx, area, left, right = h.query
    y = torch.zeros((3, dry.size), dtype=torch.float64)
    y[0, :] = -5.
    y[0, p] = torch.from_numpy(X)@beta
    y[1, p] = offsets[idx[p], 0]*torch.from_numpy(left[p//area])
    y[2, p] = offsets[idx[p], 1]*torch.from_numpy(right[p//area])
    ref = y.reshape(val.shape)
    np.testing.assert_allclose(val, ref.detach().numpy(), rtol=1.e-6, atol=1.e-6)
    grads = torch.autograd.grad((torch.from_numpy(v)*ref).sum(), (A, W, S))
    for out, target in zip((*dx, ds), grads):
        np.testing.assert_allclose(out, target.numpy(), rtol=1.e-6, atol=2.e-8)
    return int((H.roots(h.fit.up) == np.arange(h.n)).sum())


def identity():
    cfg = runner.config('redis.trend_lift', 42)
    runner.runtime(42)
    a = d8redis.Model(cfg | dict(arm='trend_lift'))
    runner.runtime(42)
    b = H.Model(cfg | dict(arm='actual'))
    assert a.state_dict().keys() == b.state_dict().keys()
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k])
    d = (torch.rand((1,1,32,20,20)) > .37).float()
    low, high = [torch.randint(1,5,(1,1,8,20,20)) for _ in range(2)]
    x = Sample(low, high, 16, d)
    x.other = torch.as_tensor(describe(d.numpy()[0,0]), dtype=torch.float32)[None]
    p = a.network.packet(x)
    v = torch.randn_like(p)
    q = b.network.packet(x)
    assert torch.equal(p, q)
    (p*v).sum().backward()
    (q*v).sum().backward()
    for f, g in zip(a.parameters(), b.parameters()):
        if f.grad is None:
            assert g.grad is None
        else:
            assert torch.equal(f.grad, g.grad)
    print('Unchanged topology: identical draws of parameters, latent fields and derivatives.')


def test():
    rng = np.random.default_rng(61)
    changed = 0
    n = 0
    for _ in range(12):
        dry = (rng.random((9,9,9)) > rng.uniform(.3,.7)).astype('f4')
        geo = describe(dry).astype('f2').astype('f4')
        ids = rng.integers(1, 5, dry.shape, dtype='u1')
        ids[2:-2] = 0
        orig = H.State(geo, dry, ids, 2)
        changed += int((orig.fit.up != H.relink(orig.fit.up, orig.stop)).sum())
        for mode in H.CHOICES:
            n_roots = test_derivative(rng, mode, dry, geo, ids)
            assert n_roots == (orig.n if mode == 'independent' else int((orig.fit.up < 0).sum()))
            n += 1
    assert changed > 0
    print(n, 'modified fits agreed with dense solutions and derivatives;', changed, 'rewired edges.')
    identity()


if __name__ == '__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        test()
