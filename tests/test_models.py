import numpy as np
import pytest
import tensorflow as tf

from src import models

TEXTS = [f"Lead Origin: API; TotalVisits: {i}.0; City: Mumbai" for i in range(40)] + \
        [f"Lead Origin: Lead Add Form; TotalVisits: {i}.0" for i in range(40)]


def test_ann_is_sequential_with_sigmoid_output():
    m = models.build_ann_model(input_dim=20)
    assert isinstance(m, tf.keras.Sequential)
    out = m.predict(np.random.rand(5, 20).astype("float32"), verbose=0)
    assert out.shape == (5, 1) and ((out >= 0) & (out <= 1)).all()


@pytest.mark.parametrize("builder,layer_types", [
    (models.build_cnn_model, ("TextVectorization", "Embedding", "Conv1D", "GlobalMaxPooling1D")),
    (models.build_bilstm_model, ("TextVectorization", "Embedding", "Bidirectional")),
])
def test_text_models_have_required_layers_and_score_strings(builder, layer_types):
    m = builder(TEXTS)
    assert isinstance(m, tf.keras.Sequential)
    names = [type(l).__name__ for l in m.layers]
    for t in layer_types:
        assert t in names
    out = m.predict(models.to_text_input(TEXTS[:4]), verbose=0)
    assert out.shape == (4, 1) and ((out >= 0) & (out <= 1)).all()
    assert m.predict(models.to_text_input(["totally unseen words"]), verbose=0).shape == (1, 1)  # OOV ok


def test_to_text_input_is_string_tensor():
    t = models.to_text_input(np.array(["a", "b"]))   # NumPy unicode dtype would break Keras directly
    assert t.dtype == tf.string and t.shape == (2,)


def test_same_seed_same_initial_weights():
    a = models.build_ann_model(10).get_weights()
    b = models.build_ann_model(10).get_weights()
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    c = models.build_cnn_model(TEXTS).get_weights()
    d = models.build_cnn_model(TEXTS).get_weights()
    assert all(np.array_equal(x, y) for x, y in zip(c, d))


def test_size_report_and_limit(tmp_path):
    m = models.build_ann_model(10)
    r = models.size_report(m)
    assert r["params"] == m.count_params() and r["approx_weights_mb"] < 1
    p = tmp_path / "m.keras"
    m.save(p)
    assert models.assert_under_size_limit(p) < models.MAX_ARTIFACT_MB
    with pytest.raises(ValueError):
        models.assert_under_size_limit(p, limit_mb=1e-6)


def test_saved_text_model_reloads_and_matches(tmp_path):
    m = models.build_cnn_model(TEXTS)
    p = tmp_path / "c.keras"
    m.save(p)
    x = models.to_text_input(TEXTS[:6])
    assert np.allclose(m.predict(x, verbose=0), tf.keras.models.load_model(p).predict(x, verbose=0), atol=1e-5)
