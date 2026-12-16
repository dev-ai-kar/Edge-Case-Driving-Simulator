"""The Keras SimpleVLA, exported with vla/model.py:export_js, must give the same outputs in the simulator's own
JavaScript (simulation/js/inference.js) as in Keras. Needs Node; skipped without it."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
from vla import model as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _random_model(num_intents):
    m = M.build_simple_vla(num_intents)
    rng = np.random.default_rng(0)
    m.set_weights([rng.normal(0, 0.3, w.shape).astype(np.float32) for w in m.get_weights()])
    return m


def test_architecture_matches_browser_v1():
    m = M.build_simple_vla(2)
    assert m.count_params() == 448 + 4640 + 18496 + 2 * 32 + 6208 + 260      # the browser's v1 layer sizes
    assert m.get_layer("conv3").output.shape[1:3] == (8, 8)


def test_decide_matches_inference_js_rules():
    p = np.array([[0.9, 0, 0.6, 0.1], [0.2, 0, 0.45, 0.4], [0.2, 0, 0.1, 0.5], [0.1, 0, 0.1, 0.1]])
    # forward; left too close to right -> no turn, nothing pressed -> default forward; right; default forward
    assert M.decide(p).tolist() == [[1, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
@pytest.mark.parametrize("num_intents", [1, 2])
def test_export_matches_browser(tmp_path, num_intents):
    m = _random_model(num_intents)
    M.export_js(m, tmp_path / "model.json", ["a", "b"][:num_intents])
    rng = np.random.default_rng(1)
    imgs = rng.random((4, 64, 64, 3)).astype(np.float32)
    intents = np.arange(4) % num_intents
    keras_p = 1 / (1 + np.exp(-m.predict((imgs, intents), verbose=0)))
    inputs = [{"tensor": img.transpose(2, 0, 1).ravel().tolist(), "intent": int(i)} for img, i in zip(imgs, intents)]
    (tmp_path / "in.json").write_text(json.dumps(inputs))
    out = subprocess.run(["node", "parity.mjs", str(tmp_path / "model.json"), str(tmp_path / "in.json")],
                         cwd=ROOT / "vla" / "harness", capture_output=True, text=True, check=True).stdout
    js_p = np.array(json.loads(out))
    np.testing.assert_allclose(js_p, keras_p, atol=1e-4)
