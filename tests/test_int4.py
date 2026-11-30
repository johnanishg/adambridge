"""precision='int4': 4-bit moments with per-block scales. The store's codec, the native kernel against the PyTorch
path, training, checkpoints in every direction, and the bytes it holds."""

import pytest
import torch

import adambridge
from adambridge.engine import UpdateEngine
from adambridge.kernels import StepCoefficients
from adambridge.precision import INT4_LEVELS, Int4Store, make_store, store_from_state_dict
from conftest import NATIVE, tiny_mlp

needs_native = pytest.mark.skipif(not NATIVE, reason="native kernels unavailable")
N = 10_007  # not a multiple of the block: exercises the padded last block and SIMD tails


def test_levels_are_evenly_spaced_and_have_no_zero():
    for role, lo in (("m", -1.0), ("v", 0.0)):
        levels, istep = INT4_LEVELS[role]
        assert levels.shape == (16,) and levels[15].item() == 1.0 and levels[0].item() >= lo
        torch.testing.assert_close(levels[1:] - levels[:-1], torch.full((15,), 1 / istep.item()))
        assert not (levels == 0).any()


@pytest.mark.parametrize("role", ["m", "v"])
def test_round_trip_is_within_one_level_of_the_block_max(role):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(N, generator=g) * 1e-3
    if role == "v":
        x = x.square()
    store = Int4Store(N, role, init=x.clone())
    y = store.to_fp32()
    xb = torch.nn.functional.pad(x, (0, -N % 128)).view(-1, 128)
    yb = torch.nn.functional.pad(y, (0, -N % 128)).view(-1, 128)
    if role == "v":  # compared in the stored domain, sqrt(v)
        xb, yb = xb.sqrt(), yb.sqrt()
    gap = (INT4_LEVELS[role][0][1:] - INT4_LEVELS[role][0][:-1]).max()
    assert ((xb - yb).abs() <= xb.abs().amax(dim=1, keepdim=True) * gap + 1e-12).all()
    assert store.nbytes == (N + 127) // 128 * (64 + 4)


def test_all_zero_blocks_decode_to_exactly_zero_and_small_v_never_does():
    store = Int4Store(512, "v", init=torch.zeros(512))
    assert torch.equal(store.to_fp32(), torch.zeros(512))
    # One large element per block: the rest must not decode to v = 0 (that would make the step m / eps).
    x = torch.full((512,), 1e-12)
    x[::128] = 1.0
    v = Int4Store(512, "v", init=x).to_fp32()
    assert (v > 0).all()
    assert (v <= 1.0).all()


@pytest.mark.parametrize("role", ["m", "v"])
def test_stochastic_rounding_is_unbiased(role):
    """Averaged over seeds, the stored value is the written one (in the stored domain: sqrt(v) for v)."""
    x = torch.linspace(-1, 1, 128) if role == "m" else torch.linspace(1 / 16, 1, 128)
    total = torch.zeros(128)
    draws = 400
    for seed in range(draws):
        store = Int4Store(128, role)
        store.write(0, 128, (x if role == "m" else x.square()).clone(), seed=seed)
        y = store.to_fp32()
        total += y if role == "m" else y.sqrt()
    torch.testing.assert_close(total / draws, x, atol=0.012, rtol=0)


def test_chunked_writes_match_one_write():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1000, generator=g)
    whole, parts = Int4Store(1000, "m"), Int4Store(1000, "m")
    whole.write(0, 1000, x.clone(), seed=7)
    for lo in range(0, 1000, 256):
        parts.write(lo, min(lo + 256, 1000), x[lo:lo + 256].clone(), seed=7)
    assert torch.equal(whole.q, parts.q) and torch.equal(whole.scale, parts.scale)


def _inputs(lion=False):
    g = torch.Generator().manual_seed(0)
    master = torch.randn(N, generator=g)
    grad = (torch.randn(N, generator=g) * 1e-2).to(torch.bfloat16)
    m = make_store("int4", N, "m", init=torch.randn(N, generator=g) * 1e-3)
    v = None if lion else make_store("int4", N, "v", init=torch.rand(N, generator=g) * 1e-4)
    return master, grad, m, v, torch.empty(N, dtype=torch.bfloat16)


@needs_native
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("lion", [False, True])
def test_native_matches_torch(stochastic, lion):
    """Same layout, tables and random stream: the same codes (bar values an FMA moves across a level boundary),
    the same weights."""
    c = (StepCoefficients.for_lion(1e-3, 0.9, 0.99, 0.01) if lion
         else StepCoefficients.for_step(1e-3, 0.9, 0.999, 1e-8, 0.01, 3))
    results = []
    for backend in ("native", "torch"):
        eng = UpdateEngine(precision="int4", backend=backend, numa_aware=False, stochastic_rounding=stochastic,
                           algorithm="lion" if lion else "adamw")
        try:
            pool = eng.ensure_pool(torch.device("cpu"))
            master, grad, m, v, out = _inputs(lion)
            for _ in range(3):  # several steps, so block scales evolve
                eng.run_kernel(master, grad, m, v, out, c, 1234, pool)
            results.append((master, m, v, out))
        finally:
            eng.close()
    (pa, ma, va, oa), (pb, mb, vb, ob) = results
    torch.testing.assert_close(pa, pb, rtol=1e-5, atol=1e-6)
    assert (ma.q == mb.q).float().mean().item() > 0.99
    torch.testing.assert_close(ma.scale, mb.scale, rtol=1e-5, atol=0)
    if not lion:
        assert (va.q == vb.q).float().mean().item() > 0.99
        torch.testing.assert_close(va.scale, vb.scale, rtol=1e-5, atol=0)
    assert torch.equal(oa, pa.to(torch.bfloat16)) and torch.equal(ob, pb.to(torch.bfloat16))


def _opt(model, cls=adambridge.AdamBridge, **kw):
    return cls(model.parameters(), lr=1e-2, weight_decay=0.0, small_param_threshold=0, **kw)


def _train(pairs, steps):
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        grads = [torch.randn(p.shape, generator=g) * 0.1 for p in pairs[0][0].parameters()]
        for model, opt in pairs:
            sum((p * grad).sum() for p, grad in zip(model.parameters(), grads)).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)


@pytest.mark.parametrize("cls", [adambridge.AdamBridge, adambridge.LionBridge])
@pytest.mark.parametrize("master_precision", ["fp32", "fp24"])
def test_int4_tracks_fp32_moments(cls, master_precision):
    """The same gradients for both: the weights stay close to the FP32-moment run's, and the state takes the
    bytes it claims. The gradients are pure noise, so m hovers around 0, where 4-bit rounding noise matters most
    (measured RMS drift relative to the distance moved: int4 0.25-0.27, FP8 0.09-0.10, BF16 0.003-0.03); real
    training quality is judged by the lab's arena, not here."""
    dtype = torch.bfloat16 if master_precision == "fp24" else torch.float32
    a, b = tiny_mlp(0, dtype=dtype), tiny_mlp(0, dtype=dtype)
    opt_a = _opt(a, cls, master_precision=master_precision)
    opt_b = _opt(b, cls, precision="int4", master_precision=master_precision)
    moments = 1 if cls is adambridge.LionBridge else 2
    assert opt_a.expected_bytes_per_param() - opt_b.expected_bytes_per_param() == pytest.approx(
        moments * (4 - 0.5 - 4 / 128))
    start = [p.detach().clone().float() for p in a.parameters()]
    _train([(a, opt_a), (b, opt_b)], 20)
    drift = torch.cat([(x.float() - y.float()).flatten() for x, y in zip(a.parameters(), b.parameters())])
    moved = torch.cat([(x.float() - s).flatten() for x, s in zip(a.parameters(), start)])
    assert drift.norm() <= 0.35 * moved.norm()
    report = opt_b.memory_report()
    n = sum(p.numel() for p in b.parameters())
    assert report["moments"] <= moments * (n / 2 + len(list(b.parameters())) * (64 + 4) + n * 4 / 128)
    opt_a.close()
    opt_b.close()


def test_int4_learns():
    """A real loss goes down with int4 moments about as far as with FP32 moments."""
    torch.manual_seed(0)
    x, w_true = torch.randn(256, 64), torch.randn(64, 1)
    y = x @ w_true
    finals = {}
    for precision in ("fp32", "int4"):
        model = torch.nn.Linear(64, 1)
        torch.nn.init.zeros_(model.weight)
        opt = adambridge.AdamBridge(model.parameters(), lr=3e-2, precision=precision, small_param_threshold=0)
        for _ in range(200):
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        finals[precision] = loss.item()
        opt.close()
    start = torch.nn.functional.mse_loss(torch.zeros_like(y), y).item()
    assert finals["int4"] < 0.05 * start
    assert finals["int4"] < 5 * finals["fp32"] + 1e-3


def test_checkpoints_round_trip_and_convert():
    model = tiny_mlp(0)
    opt = _opt(model, precision="int4")
    _train([(model, opt)], 3)
    sd = opt.state_dict()
    saved = sd["state"][0]["exp_avg_sq"]
    assert saved["precision"] == "int4" and saved["q"].dtype == torch.uint8 and saved["levels"].shape == (16,)
    moments = {k: (opt.state_dict()["state"][k]) for k in sd["state"]}

    same = _opt(tiny_mlp(1), precision="int4")
    same.load_state_dict(sd)
    for k, st in same.state_dict()["state"].items():
        for name in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(st[name]["q"], moments[k][name]["q"])
            assert torch.equal(st[name]["scale"], moments[k][name]["scale"])

    wide = _opt(tiny_mlp(1), precision="fp32")
    wide.load_state_dict(sd)  # int4 -> fp32: decoded exactly
    for k, st in wide.state_dict()["state"].items():
        assert st["exp_avg"]["precision"] == "fp32"
        n = st["exp_avg"]["data"].numel()
        assert torch.equal(st["exp_avg"]["data"].reshape(-1),
                           store_from_state_dict(moments[k]["exp_avg"], n, "m").to_fp32())

    narrow = _opt(tiny_mlp(1), precision="int4")
    narrow.load_state_dict(wide.state_dict())  # fp32 -> int4: re-encoded
    for k, st in narrow.state_dict()["state"].items():
        assert st["exp_avg"]["precision"] == "int4"
    for o in (opt, same, wide, narrow):
        o.close()


def test_codes_written_with_another_table_are_decoded_with_it():
    x = torch.linspace(-1, 1, 256)
    sd = Int4Store(256, "m", init=x.clone()).state_dict()
    other = {**sd, "levels": sd["levels"] * 0.5}  # as if written with a table half as wide
    loaded = store_from_state_dict(other, 256, "m")
    torch.testing.assert_close(loaded.to_fp32(), Int4Store(256, "m", init=0.5 * Int4Store(256, "m", init=x.clone())
                                                          .to_fp32()).to_fp32())


@pytest.mark.cuda
@pytest.mark.parametrize("delay", [False, True])
def test_int4_on_cuda_with_hooks(delay):
    model = tiny_mlp(0, dtype=torch.bfloat16, device="cuda")
    opt = adambridge.AdamBridge(model.parameters(), lr=1e-3, precision="int4", master_precision="fp24",
                                delay_updates=delay, small_param_threshold=0)
    opt.attach_hooks(model)
    start = [p.detach().clone() for p in model.parameters()]
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(32, model[0].in_features, device="cuda", dtype=torch.bfloat16, generator=g)
    for _ in range(5):
        model(x).float().pow(2).mean().backward()
        opt.step_sync()
    opt.flush()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert any(not torch.equal(p, s) for p, s in zip(model.parameters(), start))
    opt.close()
