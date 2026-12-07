"""Training module unittests."""

import pytest
import torch
from gendynamics.training import train, _save_ckpt


class _DummyGenerativeModel:
    def __init__(self, dim: int):
        self._net = torch.nn.Sequential(
            torch.nn.Linear(dim, 16),
            torch.nn.SiLU(),
            torch.nn.Linear(16, dim),
        )

    def loss(self, x, z=None):
        y = self._net(x)
        return ((y - x) ** 2).mean()


def _run_train(x, **kwargs):
    defaults = {
        "batch_size": 24,
        "n_epochs": 2,
        "lr": 1e-3,
        "device": "cpu",
        "num_workers": 0,
        "lr_schedule": "constant",
        "freq_logging": 10,
    }
    defaults.update(kwargs)
    return train(_DummyGenerativeModel(dim=x.shape[1]), target_data=x, **defaults)


def _ckpt_parts():
    net = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(net.parameters())
    sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=1)
    return net, opt, sched


def test_train_returns_lightweight_stats_by_default():
    x = torch.randn(96, 3, dtype=torch.float32)
    _, diagnostics = _run_train(x, n_epochs=4)

    assert set(diagnostics) == {"train_config", "stats"}
    assert diagnostics["train_config"]["data_device"] == "cpu"
    assert diagnostics["train_config"]["log_grad_norm"] is False

    stats = diagnostics["stats"]
    assert stats["epoch"] == [1, 2, 3, 4]
    assert len(stats["training_loss"]) == 4
    assert "grad_norm" not in stats
    assert torch.isfinite(torch.tensor(stats["training_loss"])).all().item()


def test_train_stats_frequency_records_final_epoch():
    x = torch.randn(96, 3, dtype=torch.float32)
    _, diagnostics = _run_train(x, n_epochs=5, stats_freq_epochs=2)

    assert diagnostics["stats"]["epoch"] == [2, 4, 5]
    assert len(diagnostics["stats"]["training_loss"]) == 3


def test_train_records_validation_loss():
    x = torch.randn(96, 3, dtype=torch.float32)
    validation = torch.randn(24, 3, dtype=torch.float32)
    _, diagnostics = _run_train(x, n_epochs=3, validation_data=validation)

    assert diagnostics["train_config"]["validation_samples"] == 24
    assert len(diagnostics["stats"]["validation_loss"]) == 3
    assert torch.isfinite(torch.tensor(diagnostics["stats"]["validation_loss"])).all().item()


def test_train_can_restore_best_validation_weights():
    torch.manual_seed(0)
    x = torch.randn(96, 3, dtype=torch.float32)
    validation = torch.randn(24, 3, dtype=torch.float32)
    model, diagnostics = _run_train(x, n_epochs=8, lr=0.05, validation_data=validation, restore_best=True)

    with torch.inference_mode():
        restored_loss = float(model.loss(validation))

    assert diagnostics["train_config"]["restore_best"] is True
    assert diagnostics["stats"]["best_epoch"] in range(1, 9)
    assert restored_loss == pytest.approx(diagnostics["stats"]["best_validation_loss"], rel=1e-6)


def test_endpoint_validation_selects_best_ema_state():
    torch.manual_seed(7)
    model = _DummyGenerativeModel(3)
    snapshots = []
    scores = iter((3.0, 1.0, 2.0))

    def validate(fitted):
        assert not fitted._net.training
        snapshots.append({key: value.clone() for key, value in fitted._net.state_dict().items()})
        return {"distance": next(scores)}

    model, diagnostics = train(model, torch.randn(24, 3), n_epochs=3, batch_size=12,
                               validation_fn=validate, validation_metric="distance", restore_best=True,
                               ema_decay=0.9, betas=(0.9, 0.95), freq_logging=0)
    stats = diagnostics["stats"]
    assert stats["best_epoch"] == 2 and stats["best_validation_loss"] == 1.0
    assert stats["updates"] == 6 and stats["history"][-1]["distance"] == 2.0
    assert 0 < stats["optimization_seconds"] + stats["validation_seconds"] <= stats["train_seconds"]
    for key, value in model._net.state_dict().items():
        torch.testing.assert_close(value, snapshots[1][key], rtol=0, atol=0)


def test_train_can_stop_after_validation_stalls():
    x = torch.randn(96, 3, dtype=torch.float32)
    validation = torch.randn(24, 3, dtype=torch.float32)
    _, diagnostics = _run_train(
        x, n_epochs=10, lr=0.0, validation_data=validation,
        early_stopping_patience=2, restore_best=True,
    )

    assert diagnostics["stats"]["epoch"] == [1, 2, 3]
    assert diagnostics["stats"]["best_epoch"] == 1


@pytest.mark.parametrize("restart_fraction", [None, 0.4, 0.6])
def test_pilot_continuation_matches_full_schedule_and_preserves_best_weights(tmp_path, restart_fraction):
    torch.manual_seed(7)
    data = torch.randn(24, 3)
    options = dict(n_epochs=4, batch_size=8, lr=1e-3, warmup_steps=2, cosine_eta_min_ratio=0.05,
                   ema_decay=0.9, restore_best=True, freq_logging=0, cosine_restart_fraction=restart_fraction)
    scores = (3.0, 1.0, 2.0, 4.0)

    def run(path, stop=None):
        torch.manual_seed(42)
        model = _DummyGenerativeModel(3)
        first_epoch = 0 if not path.exists() else torch.load(path, weights_only=False)["epoch"]
        values = iter(scores[first_epoch:])
        model, diagnostics = train(model, data, checkpoint_path=path, stop_after_epoch=stop,
                                   validation_fn=lambda fitted: next(values), **options)
        return model, diagnostics, torch.load(path, weights_only=False), torch.get_rng_state()

    full, full_diagnostics, full_state, full_rng = run(tmp_path / "full.pt")
    _, pilot_diagnostics, pilot_state, _ = run(tmp_path / "pilot.pt", stop=2)
    assert pilot_diagnostics["stats"]["epochs"] == 2
    assert pilot_diagnostics["train_config"]["n_epochs"] == 4
    assert "stop_after_epoch" not in pilot_state["train_config"]
    assert pilot_state["update"] == 6
    resumed, diagnostics, state, rng = run(tmp_path / "pilot.pt")
    assert diagnostics["stats"]["best_epoch"] == 2
    assert diagnostics["stats"]["best_validation_loss"] == 1.0
    assert diagnostics["stats"]["validation_loss"] == full_diagnostics["stats"]["validation_loss"]

    def identical(actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                identical(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            assert len(actual) == len(expected)
            for value, reference in zip(actual, expected):
                identical(value, reference)
        else:
            assert actual == expected

    for key in ("model", "ema", "optimizer", "scheduler", "best", "rng"):
        identical(state[key], full_state[key])
    identical(resumed._net.state_dict(), full._net.state_dict())
    identical(rng, full_rng)


def test_train_can_log_grad_norm_when_requested():
    x = torch.randn(96, 3, dtype=torch.float32)
    _, diagnostics = _run_train(x, n_epochs=3, log_grad_norm=True)

    grad_norm = diagnostics["stats"]["grad_norm"]
    assert len(grad_norm) == 3
    assert all(v >= 0.0 for v in grad_norm)
    assert torch.isfinite(torch.tensor(grad_norm)).all().item()


def test_train_accepts_yaml_numeric_strings():
    x = torch.randn(24, 3, dtype=torch.float32)
    _, diagnostics = _run_train(
        x,
        batch_size="12",
        n_epochs="1",
        lr="5e-4",
        num_workers="0",
        weight_decay="1e-6",
        grad_clip_norm="1.0",
        warmup_steps="0",
        cosine_eta_min_ratio="0.05",
        freq_logging="1",
        stats_freq_epochs="1",
        log_grad_norm="false",
        ckpt_freq_epochs="1",
        ckpt_keep_last="1",
    )

    config = diagnostics["train_config"]
    assert config["batch_size"] == 12
    assert config["n_epochs"] == 1
    assert config["lr"] == pytest.approx(0.0005)
    assert config["weight_decay"] == pytest.approx(0.000001)
    assert config["grad_clip_norm"] == pytest.approx(1.0)
    assert config["stats_freq_epochs"] == 1
    assert config["log_grad_norm"] is False


def test_train_tiny_dataset_with_large_batch_still_trains():
    x = torch.randn(3, 3, dtype=torch.float32)
    _, diagnostics = _run_train(x, batch_size=16)

    assert len(diagnostics["stats"]["training_loss"]) == 2
    assert torch.isfinite(torch.tensor(diagnostics["stats"]["training_loss"])).all().item()


def test_train_rejects_bfloat16_amp_without_supported_cuda():
    x = torch.randn(8, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="BF16 support"):
        _run_train(x, amp_dtype="bfloat16")


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="CUDA BF16 support is required")
def test_train_bfloat16_amp_keeps_float32_parameters():
    x = torch.randn(16, 2, dtype=torch.float32)
    model, diagnostics = train(_DummyGenerativeModel(dim=2), target_data=x, validation_data=x,
                               batch_size=8, n_epochs=1, lr=1e-3, device="cuda", amp_dtype="bfloat16")
    assert diagnostics["train_config"]["amp_dtype"] == "bfloat16"
    assert all(parameter.dtype == torch.float32 for parameter in model._net.parameters())
    assert torch.isfinite(torch.tensor(diagnostics["stats"]["validation_loss"])).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for CUDA data-device contract")
def test_train_preserves_cuda_target_data_by_default():
    x = torch.randn(16, 2, device="cuda", dtype=torch.float32)
    _, diagnostics = train(
        _DummyGenerativeModel(dim=2),
        target_data=x,
        batch_size=8,
        n_epochs=1,
        lr=1e-3,
        device="cuda",
        lr_schedule="constant",
    )

    assert diagnostics["train_config"]["data_device"].startswith("cuda")


def test_train_empty_dataset_raises_clear_error():
    x = torch.empty(0, 3, dtype=torch.float32)

    with pytest.raises(ValueError, match="target_data is empty"):
        _run_train(x, batch_size=8, n_epochs=1)


def test_train_rejects_weight_decay_without_adamw():
    gm = _DummyGenerativeModel(dim=2)
    x = torch.randn(8, 2, dtype=torch.float32)

    with pytest.raises(ValueError, match="weight_decay"):
        train(
            gm,
            target_data=x,
            batch_size=4,
            n_epochs=1,
            lr=1e-3,
            device="cpu",
            num_workers=0,
            use_adamw=False,
            weight_decay=1e-4,
        )


def test_train_rejects_non_tensor_target_data():
    gm = _DummyGenerativeModel(dim=2)

    with pytest.raises(TypeError, match="target_data must be a torch.Tensor"):
        train(gm, target_data=[[1.0, 2.0]], batch_size=1, n_epochs=1, device="cpu")


def test_train_rejects_source_with_wrong_dimension():
    gm = _DummyGenerativeModel(dim=2)
    x = torch.randn(8, 2, dtype=torch.float32)
    z = torch.randn(8, 3, dtype=torch.float32)

    with pytest.raises(ValueError, match="source_data dim"):
        train(gm, target_data=x, source_data=z, batch_size=4, n_epochs=1, device="cpu")


@pytest.mark.parametrize("kwargs, match", [
    ({"stats_freq_epochs": 0}, "stats_freq_epochs"),
    ({"lr_schedule": "bad_schedule"}, "Unknown lr_schedule"),
    ({"stop_after_epoch": 0}, "stop_after_epoch"),
    ({"stop_after_epoch": 3}, "stop_after_epoch"),
    ({"cosine_decay_fraction": 0}, "cosine_decay_fraction"),
    ({"cosine_decay_fraction": float("nan")}, "cosine_decay_fraction"),
    ({"cosine_decay_fraction": .2}, "cosine_decay_fraction"),
    ({"lr_schedule": "cosine", "cosine_decay_fraction": .2, "cosine_restart_fraction": .5}, "cannot be combined"),
])
def test_train_rejects_invalid_options(kwargs, match):
    x = torch.randn(8, 2, dtype=torch.float32)

    with pytest.raises(ValueError, match=match):
        _run_train(x, **kwargs)


@pytest.mark.parametrize("warmup,total", [(10, 30_000), (2000, 147_000), (10, 12_000), (2000, 58_800)])
def test_plateau_cosine_boundaries_are_independent_of_warmup(warmup, total):
    """Check the constant interval, cosine midpoint and floor without training a model."""
    from gendynamics.training import _plateau_cosine
    hold = round(.8 * total) - warmup
    decay = total - warmup - hold
    assert _plateau_cosine(0, hold, decay, .05) == 1.
    assert _plateau_cosine(hold, hold, decay, .05) == 1.
    assert _plateau_cosine(hold + decay / 2, hold, decay, .05) == pytest.approx(.525)
    assert _plateau_cosine(total - warmup, hold, decay, .05) == pytest.approx(.05)
    assert _plateau_cosine(total, hold, decay, .05) == pytest.approx(.05)


def test_cosine_restart_preserves_prefix_and_uses_a_full_clean_phase_decay(monkeypatch, tmp_path):
    original = torch.optim.AdamW
    rates = []

    class RecordingAdamW(original):
        def step(self, *args, **kwargs):
            rates.append(self.param_groups[0]["lr"])
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", RecordingAdamW)
    data = torch.zeros(8, 2)
    options = dict(n_epochs=10, batch_size=4, lr=1e-3, warmup_steps=2,
                   lr_schedule="cosine", cosine_eta_min_ratio=0.05, freq_logging=0)
    _run_train(data, **options)
    baseline = rates.copy()
    rates.clear()
    checkpoint = tmp_path / "restart.pt"
    _, diagnostics = _run_train(data, **options, cosine_restart_fraction=0.6, checkpoint_path=checkpoint)
    assert rates[:12] == pytest.approx(baseline[:12], rel=1e-12)
    assert rates[12] == pytest.approx(1e-3)
    assert rates[12] > rates[11]
    assert all(a > b for a, b in zip(rates[12:], rates[13:]))
    state = torch.load(checkpoint, weights_only=False)
    assert state["optimizer"]["param_groups"][0]["lr"] == pytest.approx(5e-5)
    recorded = [entry["lr"] for entry in diagnostics["stats"]["history"]]
    assert recorded == pytest.approx(rates[2::2] + [5e-5])
    assert diagnostics["train_config"]["cosine_restart_fraction"] == 0.6


@pytest.mark.parametrize("options", [
    {"cosine_restart_fraction": 0.6},
    {"lr_schedule": "cosine", "cosine_restart_fraction": 0},
    {"lr_schedule": "cosine", "cosine_restart_fraction": 1},
    {"lr_schedule": "cosine", "cosine_restart_fraction": float("nan")},
    {"lr_schedule": "cosine", "cosine_restart_fraction": 0.5, "warmup_steps": 2},
])
def test_cosine_restart_rejects_invalid_schedule_or_boundary(options):
    with pytest.raises(ValueError, match="cosine_restart_fraction"):
        _run_train(torch.zeros(8, 2), **options)


def test_save_ckpt_writes_file_and_symlink(tmp_path):
    _save_ckpt(tmp_path, 3, 1, 10, 0.5, *_ckpt_parts(), {"lr": 1e-3})

    assert (tmp_path / "ckpt_epoch_0001.pt").exists()
    assert (tmp_path / "ckpt_last.pt").exists()
    ckpt = torch.load(tmp_path / "ckpt_epoch_0001.pt", map_location="cpu")
    assert ckpt["epoch"] == 1
    assert ckpt["loss"] == pytest.approx(0.5)


def test_save_ckpt_rotates_old_checkpoints_beyond_keep_last(tmp_path):
    net, opt, sched = _ckpt_parts()
    for epoch in range(1, 5):
        _save_ckpt(tmp_path, 2, epoch, epoch * 10, 0.5, net, opt, sched, {})

    kept = sorted(tmp_path.glob("ckpt_epoch_*.pt"))
    assert len(kept) == 2
    assert kept[0].name == "ckpt_epoch_0003.pt"
    assert kept[1].name == "ckpt_epoch_0004.pt"


def test_train_warns_for_num_workers_on_tensor():
    x = torch.randn(10, 2)

    with pytest.warns(UserWarning, match="num_workers > 0 is ignored"):
        _run_train(x, batch_size=5, num_workers=2, n_epochs=1)


@pytest.mark.parametrize("kwargs, expected_epochs", [
    ({"n_epochs": 3, "lr_schedule": "cosine"}, 3),
    ({"n_epochs": 2, "grad_clip_norm": 1.0}, 2),
])
def test_train_optional_features_complete(kwargs, expected_epochs):
    x = torch.randn(50, 2, dtype=torch.float32)
    _, diagnostics = _run_train(x, **kwargs)
    assert len(diagnostics["stats"]["training_loss"]) == expected_epochs


def test_train_rejects_float16_amp_on_cpu():
    """Reject FP16 training on CPU instead of silently disabling its gradient scaler."""
    with pytest.raises(ValueError, match="requires a CUDA device"):
        _run_train(torch.randn(8, 2), amp_dtype="float16")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for FP16 AMP")
def test_train_float16_unscales_before_clipping_and_checkpoints_scaler(tmp_path, monkeypatch):
    """Preserve FP32 parameters and enforce scale, unscale, clip, step and scaler-update ordering."""
    events, dtypes = [], []
    original_unscale = torch.amp.GradScaler.unscale_
    original_step = torch.amp.GradScaler.step
    original_update = torch.amp.GradScaler.update
    original_clip = torch.nn.utils.clip_grad_norm_

    def unscale(scaler, optimizer):
        """Record explicit unscaling before gradient clipping."""
        events.append("unscale")
        return original_unscale(scaler, optimizer)

    def clip(parameters, *args, **kwargs):
        """Inspect unscaled FP32 gradients before applying the configured clipping threshold."""
        assert events[-1] == "unscale"
        events.append("clip")
        parameters = list(parameters)
        assert all(parameter.grad.dtype == torch.float32 for parameter in parameters if parameter.grad is not None)
        return original_clip(parameters, *args, **kwargs)

    def step(scaler, optimizer):
        """Record the scaled optimizer step after clipping."""
        assert events[-1] == "clip"
        events.append("step")
        return original_step(scaler, optimizer)

    def update(scaler, *args, **kwargs):
        """Record adaptive scaling after the optimizer step."""
        assert events[-1] == "step"
        events.append("update")
        return original_update(scaler, *args, **kwargs)

    def forward(module, inputs, output):
        """Record the eligible network operation's autocast output dtype."""
        dtypes.append(output.dtype)

    monkeypatch.setattr(torch.amp.GradScaler, "unscale_", unscale)
    monkeypatch.setattr(torch.amp.GradScaler, "step", step)
    monkeypatch.setattr(torch.amp.GradScaler, "update", update)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    model = _DummyGenerativeModel(2)
    model._net.register_forward_hook(forward)
    path = tmp_path / "amp.pt"
    model, diagnostics = train(model, torch.randn(8, 2), batch_size=8, n_epochs=1, device="cuda",
                               amp_dtype="float16", amp_init_scale=4096, grad_clip_norm=.5, checkpoint_path=path)
    assert events == ["unscale", "clip", "step", "update"]
    assert dtypes == [torch.float16]
    assert all(parameter.dtype == torch.float32 for parameter in model._net.parameters())
    saved = torch.load(path, weights_only=False)
    assert saved["train_config"]["amp_dtype"] == "float16" and 0 < saved["grad_scaler"]["scale"] <= 4096
    assert saved["train_config"]["amp_init_scale"] == 4096
    assert diagnostics["stats"]["amp_skipped_updates"] in (0, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for FP16 AMP")
def test_float16_resume_preserves_scaler_optimizer_and_ema(tmp_path):
    """Match uninterrupted FP16 training after restoring the optimizer, scaler and EMA together."""
    data = torch.arange(16, dtype=torch.float32).reshape(8, 2) / 16
    options = dict(batch_size=4, n_epochs=2, lr=1e-3, device="cuda", amp_dtype="float16",
                   grad_clip_norm=.5, amp_init_scale=4096, ema_decay=.9, shuffle_seed=17, freq_logging=0)
    torch.manual_seed(7)
    complete, _ = train(_DummyGenerativeModel(2), data, checkpoint_path=tmp_path / "full.pt", **options)
    torch.manual_seed(7)
    path = tmp_path / "resume.pt"
    train(_DummyGenerativeModel(2), data, checkpoint_path=path, stop_after_epoch=1, **options)
    restored, _ = train(_DummyGenerativeModel(2), data, checkpoint_path=path, **options)
    for first, second in zip(complete._net.parameters(), restored._net.parameters()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    full_state, restored_state = [torch.load(item, weights_only=False) for item in (tmp_path / "full.pt", path)]
    assert full_state["grad_scaler"] == restored_state["grad_scaler"]
    assert full_state["stats"]["amp_skipped_updates"] == restored_state["stats"]["amp_skipped_updates"]


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_amp_initial_scale_must_be_finite_and_positive(scale):
    """Reject invalid scale settings before training or optimizer initialization."""
    with pytest.raises(ValueError, match="amp_init_scale must be finite and positive"):
        _run_train(torch.randn(4, 2), amp_init_scale=scale)
