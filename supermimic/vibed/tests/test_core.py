import numpy as np
import pytest
import torch as t
from g1quant.archive import pack, unpack, encode, decode, format_name
from g1quant.qronos import qronos, integer_grid, ternary_grid
from g1quant.actor import validate
from g1quant.pipeline import ridge


@pytest.mark.parametrize("n", [1, 2, 4, 5, 7, 8, 65, 147])
def test_packing(n):
    a = np.arange(n, dtype=np.uint8)
    for bits in [2, 3]:
        q = a % (1 << bits)
        assert np.array_equal(unpack(pack(q, bits), n, bits), q)
    trits = (a % 3).astype(np.int8) - 1
    assert np.array_equal(decode(encode(trits), n), trits)


def test_reject():
    with pytest.raises(ValueError):
        decode(np.array([243], np.uint8), 5)
    with pytest.raises(ValueError):
        format_name(dict(group=128, bits=3, version=1))
    with pytest.raises(ValueError, match="99-observation"):
        validate({"obs_norm.mean": t.zeros(93)})


@pytest.mark.parametrize("maxq", [2, 3, 7])
def test_rounding(maxq):
    t.manual_seed(893)
    for d in [3, 19, 68, 131]:
        x = t.randn(350, d, dtype=t.float64)
        w = t.randn(d, 6, dtype=t.float64)
        h = x.T @ x / len(x) + 0.01 * t.eye(d, dtype=t.float64)
        c = x.T @ (x + 0.15 * t.randn_like(x)) @ w / len(x) + 0.01 * w
        s, z = (
            ternary_grid(w.T.float()) if maxq == 2 else integer_grid(w.T.float(), maxq)
        )
        args = h, c, w, s, z, maxq
        assert t.equal(qronos(*args), qronos(*args, slow=True))


def test_head():
    t.manual_seed(17)
    x = t.randn(600, 256)
    y = t.randn(600, 29)
    w = {"dec.8.weight": t.randn(29, 256), "dec.8.bias": t.randn(29)}

    def mse():
        return (x @ w["dec.8.weight"].T + w["dec.8.bias"] - y).square().mean()

    before = mse()
    ridge(x, y, w)
    assert mse() < before


@pytest.mark.skipif(not t.cuda.is_available(), reason="requires CUDA and nvcc")
def test_geod():
    from g1quant.geod import check

    check()


@pytest.mark.parametrize("method", ["int2", "int3", "geod"])
def test_full_archive_without_pretrained_data(method, tmp_path):
    from g1quant.actor import LAYERS, Actor
    from g1quant.archive import save, load_actor, material

    t.manual_seed(300)
    state = {}
    for prefix, n in [("goal", 730), ("obs", 99)]:
        state[prefix + "_norm.mean"] = t.zeros(n)
        state[prefix + "_norm.var"] = t.ones(n)
        state[prefix + "_norm.count"] = t.tensor(1.0)
    ops = {}
    dims = [
        (2048, 730),
        (1024, 2048),
        (512, 1024),
        (256, 512),
        (32, 256),
        (2048, 1022),
        (1024, 2048),
        (512, 1024),
        (256, 512),
    ]
    levels = dict(geod=3, int2=4, int3=8)[method]
    for key, (rows, cols) in zip(LAYERS[:-1], dims):
        codes = t.randint(levels, (rows, cols), dtype=t.uint8)
        scale = t.full((rows, (cols + 63) // 64), 0.005, dtype=t.float16)
        zero = t.full_like(scale, levels // 2, dtype=t.uint8)
        ops[key] = (codes, scale, zero)
        state[key + ".weight"] = material(*ops[key])
        state[key + ".bias"] = t.randn(rows) * 0.01
    state["dec.8.weight"] = t.randn(29, 256) * 0.01
    state["dec.8.bias"] = t.randn(29) * 0.01
    file = tmp_path / "actor.npz"
    save(file, state, ops, method)
    model = load_actor(file)
    for k, v in state.items():
        assert t.equal(v, model.w[k])
    inputs = (t.randn(2, 10, 99), t.randn(2, 730))
    assert t.equal(Actor(state)(*inputs), model(*inputs))
