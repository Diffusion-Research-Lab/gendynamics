"""Training utilities for generative models."""

import logging
import math
from copy import deepcopy
import time
import warnings
from pathlib import Path
from typing import Any, Callable
import torch


def _plateau_cosine(step, hold_steps, decay_steps, minimum):
    """Return a constant multiplier followed by a cosine decay to the requested floor."""
    progress = min(1.0, max(0.0, (step - hold_steps) / decay_steps))
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


def train(
    generative_model,
    target_data: torch.Tensor,
    source_data: torch.Tensor | None = None,
    batch_size: int = 512,
    n_epochs: int = 250,
    lr: float = 1e-4,
    device: torch.device = "cpu",
    data_device: torch.device | str | None = None,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    persistent_workers: bool | None = None,
    prefetch_factor: int | None = 2,
    use_adamw: bool = True,
    weight_decay: float = 0.0,
    grad_clip_norm: float | None = None,
    lr_schedule: str = "cosine",
    warmup_steps: int = 0,
    cosine_eta_min_ratio: float = 0.0,
    freq_logging: int = 10,
    stats_freq_epochs: int = 1,
    log_grad_norm: bool = False,
    ckpt_dir: str | None = None,
    ckpt_freq_epochs: int = 10,
    ckpt_keep_last: int = 3,
    validation_data: torch.Tensor | None = None,
    restore_best: bool = False,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    amp_dtype: str | None = None,
    validation_fn: Callable[[Any], float | dict[str, float]] | None = None,
    validation_metric: str = "validation_loss",
    ema_decay: float | None = None,
    betas: tuple[float, float] = (0.9, 0.999),
    update_callback: Callable[[Any, int, int], None] | None = None,
    callback_every_updates: int = 1,
    checkpoint_path: str | Path | None = None,
    log_name: str | None = None,
    stop_after_epoch: int | None = None,
    cosine_restart_fraction: float | None = None,
    checkpoint_every_epochs: int = 1,
    shuffle_seed: int | None = None,
    amp_init_scale: float = 65536.0,
    cosine_decay_fraction: float = 1.0,
) -> tuple[Any, dict[str, Any]]:
    """Train a generative model, optionally selecting EMA weights with validation_fn(model).

    The callback returns a scalar or a mapping containing validation_metric.
    Without a callback, validation_data is evaluated through the model loss.
    update_callback(model, completed_updates, total_updates) observes EMA weights
    at initialization/resumption and fixed update intervals. checkpoint_path saves
    optimizer, EMA, AMP scaler, RNG and optional model/callback state; existing files resume.
    checkpoint_every_epochs sets the resume-checkpoint interval, including the final epoch.
    shuffle_seed fixes each epoch's data permutation independently of model randomness.
    log_name optionally labels training messages with the experiment/model name.
    stop_after_epoch ends a prefix run after that absolute epoch, keeping the
    n_epochs schedule and saving resume state before any evaluation-weight restore.
    Prefix runs return online weights; resume through checkpoint_path.
    cosine_restart_fraction restarts cosine decay at that fraction of the full
    update budget, retaining optimizer and EMA state.
    cosine_decay_fraction restricts cosine decay to the final fraction of the
    update budget, holding the learning rate constant after warmup beforehand.
    """
    logger = logging.getLogger(log_name or __name__)
    started = time.perf_counter()
    if callback_every_updates < 1:
        raise ValueError("callback_every_updates must be positive.")

    # Normalize scalar configuration first so errors are raised before setup work.
    batch_size = int(batch_size)
    n_epochs = int(n_epochs)
    stop_after_epoch = None if stop_after_epoch is None else int(stop_after_epoch)
    if stop_after_epoch is not None and not 1 <= stop_after_epoch <= n_epochs:
        raise ValueError("stop_after_epoch must lie between 1 and n_epochs.")
    lr = float(lr)
    num_workers = int(num_workers)
    weight_decay = float(weight_decay)
    grad_clip_norm = None if grad_clip_norm is None else float(grad_clip_norm)
    warmup_steps = int(warmup_steps)
    cosine_eta_min_ratio = float(cosine_eta_min_ratio)
    cosine_decay_fraction = float(cosine_decay_fraction)
    if not 0 < cosine_decay_fraction <= 1 or (cosine_decay_fraction != 1 and lr_schedule != "cosine"):
        raise ValueError("cosine_decay_fraction requires a cosine schedule and a fraction in (0, 1].")
    if cosine_decay_fraction != 1 and cosine_restart_fraction is not None:
        raise ValueError("cosine_decay_fraction cannot be combined with cosine_restart_fraction.")
    if cosine_restart_fraction is not None:
        cosine_restart_fraction = float(cosine_restart_fraction)
        if lr_schedule != "cosine" or not 0 < cosine_restart_fraction < 1:
            raise ValueError("cosine_restart_fraction requires a cosine schedule and a fraction in (0, 1).")
    freq_logging = int(freq_logging)
    if freq_logging < 0:
        raise ValueError("freq_logging must be >= 0.")
    stats_freq_epochs = int(stats_freq_epochs)
    if stats_freq_epochs < 1:
        raise ValueError("stats_freq_epochs must be >= 1.")
    ckpt_freq_epochs = int(ckpt_freq_epochs)
    if ckpt_freq_epochs < 1:
        raise ValueError("ckpt_freq_epochs must be >= 1.")
    ckpt_keep_last = int(ckpt_keep_last)
    early_stopping_patience = None if early_stopping_patience is None else int(early_stopping_patience)
    early_stopping_min_delta = float(early_stopping_min_delta)
    if isinstance(log_grad_norm, str):
        log_grad_norm = log_grad_norm.lower().strip() in {"1", "true", "yes", "y", "on"}
    else:
        log_grad_norm = bool(log_grad_norm)

    # Validate the model and data contract.
    if not hasattr(generative_model, "_net") or not isinstance(generative_model._net, torch.nn.Module):
        raise ValueError("generative_model must have a torch.nn.Module attribute `_net`.")
    if not hasattr(generative_model, "loss") or not callable(generative_model.loss):
        raise ValueError("generative_model must have a callable method `loss(x, z=...)`.")
    if not isinstance(target_data, torch.Tensor):
        raise TypeError(f"target_data must be a torch.Tensor, got {type(target_data)}")
    if source_data is not None and not isinstance(source_data, torch.Tensor):
        raise TypeError(f"source_data must be a torch.Tensor or None, got {type(source_data)}")
    if validation_data is not None and not isinstance(validation_data, torch.Tensor):
        raise TypeError(f"validation_data must be a torch.Tensor or None, got {type(validation_data)}")
    if restore_best and validation_data is None and validation_fn is None:
        raise ValueError("restore_best requires validation_data or validation_fn.")
    if early_stopping_patience is not None:
        if early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >= 1.")
        if validation_data is None and validation_fn is None:
            raise ValueError("early_stopping_patience requires validation_data or validation_fn.")
    if ema_decay is not None and not 0 <= ema_decay < 1:
        raise ValueError("ema_decay must lie in [0, 1).")
    if early_stopping_min_delta < 0.0:
        raise ValueError("early_stopping_min_delta must be non-negative.")
    if not use_adamw and float(weight_decay) != 0.0:
        raise ValueError("weight_decay is only supported with AdamW in this trainer.")
    if not isinstance(checkpoint_every_epochs, int) or checkpoint_every_epochs < 1:
        raise ValueError("checkpoint_every_epochs must be a positive integer.")

    # Stage tensors without silently forcing them back to CPU.
    device = torch.device(device)
    if amp_dtype not in (None, "float16", "bfloat16"):
        raise ValueError("amp_dtype must be None, 'float16' or 'bfloat16'.")
    use_fp16_amp = amp_dtype == "float16"
    use_amp = amp_dtype is not None
    autocast_dtype = torch.float16 if use_fp16_amp else torch.bfloat16
    if use_fp16_amp and device.type != "cuda":
        raise ValueError("float16 autocast requires a CUDA device.")
    if amp_dtype == "bfloat16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bfloat16 autocast requires a CUDA device with BF16 support.")
    if use_amp and target_data.dtype != torch.float32:
        raise ValueError("autocast requires float32 data and model parameters.")
    amp_init_scale = float(amp_init_scale)
    if not math.isfinite(amp_init_scale) or amp_init_scale <= 0:
        raise ValueError("amp_init_scale must be finite and positive.")
    scaler = torch.amp.GradScaler("cuda", init_scale=amp_init_scale, enabled=use_fp16_amp)
    data_device = None if data_device is None else torch.device(data_device)

    target = target_data.detach()
    if data_device is not None:
        target = target.to(device=data_device)
    target = target.contiguous()
    if target.size(0) == 0:
        raise ValueError("target_data is empty; at least one sample is required for training.")

    if source_data is None:
        source = None
    else:
        source = source_data.detach()
        if data_device is not None:
            source = source.to(device=data_device)
        source = source.contiguous()
        if source.size(0) == 0:
            raise ValueError("source_data is empty; at least one sample is required when provided.")
        if source.size(-1) != target.size(-1):
            raise ValueError(f"source_data dim {source.size(-1)} != target_data dim {target.size(-1)}")

    if validation_data is None:
        validation = None
    else:
        validation = validation_data.detach()
        if data_device is not None:
            validation = validation.to(device=data_device)
        validation = validation.contiguous()
        if validation.size(0) == 0:
            raise ValueError("validation_data is empty; at least one sample is required when provided.")
        if validation.size(-1) != target.size(-1):
            raise ValueError(f"validation_data dim {validation.size(-1)} != target_data dim {target.size(-1)}")

    dtype = target.dtype
    net = generative_model._net.to(device=device, dtype=dtype)
    net.train()
    ema_net = deepcopy(net).requires_grad_(False).eval() if ema_decay is not None else None

    # Build tensor batching. Full tensor targets are shuffled once per epoch.
    if pin_memory is None:
        pin = device.type == "cuda" and target.device.type == "cpu"
        source_pin = device.type == "cuda" and source is not None and source.device.type == "cpu"
    else:
        pin = bool(pin_memory) and device.type == "cuda" and target.device.type == "cpu"
        source_pin = bool(pin_memory) and device.type == "cuda" and source is not None and source.device.type == "cpu"

    if num_workers > 0:
        warnings.warn(
            "num_workers > 0 is ignored for in-memory tensor targets; set num_workers=0 to suppress this warning.",
            stacklevel=2,
        )

    target_pin = bool(pin and target.device.type == "cpu" and torch.cuda.is_available())
    validation_pin = bool(pin and validation is not None and validation.device.type == "cpu" and torch.cuda.is_available())
    steps_per_epoch = (len(target) + batch_size - 1) // batch_size

    # Optimizer and learning-rate schedule.
    opt_cls = torch.optim.AdamW if use_adamw else torch.optim.Adam
    opt = opt_cls(net.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)

    main_steps = max(1, n_epochs * steps_per_epoch - warmup_steps)
    if lr_schedule in (None, "none", "constant"):
        main_scheduler = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=main_steps)
    elif lr_schedule == "cosine":
        if not 0.0 <= cosine_eta_min_ratio < 1.0:
            raise ValueError("cosine_eta_min_ratio must satisfy 0.0 <= cosine_eta_min_ratio < 1.0.")
        eta_min = float(opt.param_groups[0]["lr"]) * cosine_eta_min_ratio
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=main_steps, eta_min=eta_min)
        if cosine_decay_fraction != 1:
            hold_steps = max(0, round(n_epochs * steps_per_epoch * (1 - cosine_decay_fraction)) - warmup_steps)
            decay_steps = max(1, main_steps - hold_steps)

            main_scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: _plateau_cosine(step, hold_steps, decay_steps, cosine_eta_min_ratio))
        if cosine_restart_fraction is not None:
            restart_step = math.ceil(n_epochs * steps_per_epoch * cosine_restart_fraction) - warmup_steps
            if not 0 < restart_step < main_steps:
                raise ValueError("cosine_restart_fraction must restart after warmup and before the final update.")

            def cosine_multiplier(step):
                progress = (step - restart_step) / (main_steps - restart_step) if step >= restart_step else step / main_steps
                return cosine_eta_min_ratio + (1 - cosine_eta_min_ratio) * (1 + math.cos(math.pi * progress)) / 2

            main_scheduler = torch.optim.lr_scheduler.LambdaLR(opt, cosine_multiplier)
    elif lr_schedule == "linear":
        main_scheduler = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=main_steps)
    else:
        raise ValueError(f"Unknown lr_schedule='{lr_schedule}'")

    if warmup_steps > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1.0 / warmup_steps, end_factor=1.0, total_iters=warmup_steps,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            opt, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_steps],
        )
    else:
        scheduler = main_scheduler

    # Checkpoint and lightweight diagnostics state.
    ckpt_path = Path(ckpt_dir) if ckpt_dir is not None else None
    if ckpt_path is not None:
        ckpt_path.mkdir(parents=True, exist_ok=True)

    train_config = {
        "batch_size": batch_size,
        "n_epochs": n_epochs,
        "lr": lr,
        "lr_schedule": lr_schedule,
        "warmup_steps": warmup_steps,
        "cosine_eta_min_ratio": cosine_eta_min_ratio,
        "weight_decay": weight_decay,
        "use_adamw": use_adamw,
        "grad_clip_norm": grad_clip_norm,
        "dtype": str(dtype),
        "amp_dtype": amp_dtype,
        "device": str(device),
        "data_device": str(target.device),
        "pin_memory": pin,
        "num_workers": num_workers,
        "persistent_workers": persistent_workers,
        "prefetch_factor": prefetch_factor,
        "stats_freq_epochs": stats_freq_epochs,
        "log_grad_norm": log_grad_norm,
        "validation_samples": 0 if validation is None else len(validation),
        "restore_best": restore_best,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "validation_metric": validation_metric,
        "ema_decay": ema_decay,
        "betas": betas,
    }
    stats: dict[str, Any] = {"epoch": [], "training_loss": []}
    if amp_init_scale != 65536.0:
        train_config["amp_init_scale"] = amp_init_scale
    if use_fp16_amp:
        stats["amp_skipped_updates"] = 0
    if cosine_restart_fraction is not None:
        train_config["cosine_restart_fraction"] = cosine_restart_fraction
    if cosine_decay_fraction != 1:
        train_config["cosine_decay_fraction"] = cosine_decay_fraction
    if checkpoint_every_epochs != 1:
        train_config["checkpoint_every_epochs"] = checkpoint_every_epochs
    if shuffle_seed is not None:
        train_config["shuffle_seed"] = shuffle_seed
    if validation is not None or validation_fn is not None:
        stats["validation_loss"] = []
    history = []
    optimization_seconds = validation_seconds = 0.0
    global_step = 0
    if log_grad_norm:
        stats["grad_norm"] = []

    logger.info("train | epochs=%d bs=%d lr=%g schedule=%s opt=%s wd=%g device=%s amp=%s",
                n_epochs, batch_size, lr, lr_schedule, "AdamW" if use_adamw else "Adam", weight_decay,
                device, amp_dtype or "off")

    # Main optimization loop.
    last_epoch_loss = float("nan")
    last_validation_loss = float("nan")
    best_epoch, best_validation_loss, best_state = 0, float("inf"), None
    epochs_without_improvement = 0
    first_epoch, next_start, permutation = 0, 0, None
    saved_epoch_loss, saved_epoch_count = None, 0
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
    elapsed_before_resume = 0.0
    if checkpoint_path is not None and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state["train_config"] != train_config or state["n_samples"] != len(target):
            raise ValueError("Checkpoint training configuration or dataset size differs.")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if use_fp16_amp:
            scaler.load_state_dict(state["grad_scaler"])
        if ema_net is not None:
            ema_net.load_state_dict(state["ema"])
        if hasattr(generative_model, "load_training_state_dict"):
            generative_model.load_training_state_dict(state["model_training"])
        if state.get("callback") is not None and hasattr(update_callback, "load_state_dict"):
            update_callback.load_state_dict(state["callback"])
        first_epoch, next_start, permutation = state["epoch"], state["next_start"], state["permutation"]
        saved_epoch_loss, saved_epoch_count = state["epoch_loss"], state["epoch_count"]
        stats, history, global_step = state["stats"], state["history"], state["update"]
        best_epoch, best_validation_loss, best_state = state["best"]
        epochs_without_improvement = state["epochs_without_improvement"]
        optimization_seconds, validation_seconds = state["timing"]
        elapsed_before_resume = state["elapsed"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        logger.info("resume | update=%d/%d | checkpoint=%s", global_step, n_epochs * steps_per_epoch, checkpoint_path)

    def save_resume(epoch, start, perm, loss_sum, loss_count):
        if checkpoint_path is None:
            return
        if global_step % (checkpoint_every_epochs * steps_per_epoch) and global_step != n_epochs * steps_per_epoch:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        state = {"train_config": train_config, "n_samples": len(target), "model": net.state_dict(),
                 "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                 "ema": None if ema_net is None else ema_net.state_dict(),
                 "model_training": generative_model.training_state_dict() if hasattr(generative_model, "training_state_dict") else None,
                 "callback": update_callback.state_dict() if hasattr(update_callback, "state_dict") else None,
                 "epoch": epoch, "next_start": start, "permutation": perm,
                 "epoch_loss": loss_sum, "epoch_count": loss_count, "update": global_step,
                 "stats": stats, "history": history, "best": (best_epoch, best_validation_loss, best_state),
                 "epochs_without_improvement": epochs_without_improvement,
                 "timing": (optimization_seconds, validation_seconds),
                 "elapsed": elapsed_before_resume + time.perf_counter() - started,
                 "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        if use_fp16_amp:
            state["grad_scaler"] = scaler.state_dict()
        temporary = checkpoint_path.with_suffix(".part")
        torch.save(state, temporary)
        temporary.replace(checkpoint_path)

    def observe():
        if update_callback is None:
            return
        online = generative_model._net
        generative_model._net = ema_net or net
        generative_model._net.eval()
        rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        try:
            with torch.inference_mode(), torch.random.fork_rng(devices=rng_devices):
                update_callback(generative_model, global_step, n_epochs * steps_per_epoch)
        finally:
            generative_model._net = online
            net.train()

    if hasattr(generative_model, "set_training_progress"):
        generative_model.set_training_progress(global_step, n_epochs * steps_per_epoch)
    observation_started = time.perf_counter()
    observe()
    if update_callback is not None:
        validation_seconds += time.perf_counter() - observation_started
    epoch_idx = first_epoch
    for epoch in range(first_epoch, n_epochs if stop_after_epoch is None else stop_after_epoch):
        epoch_idx = epoch + 1
        epoch_loss_sum = None if saved_epoch_loss is None else saved_epoch_loss.to(device)
        epoch_loss_count = saved_epoch_count
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_started = time.perf_counter()

        generator = None if shuffle_seed is None else torch.Generator(device=target.device).manual_seed(shuffle_seed + epoch)
        perm = torch.randperm(len(target), device=target.device, generator=generator) if permutation is None else permutation.to(target.device)
        for start in range(next_start, len(target), batch_size):
            x = target[perm[start: start + batch_size]]
            if target_pin:
                x = x.pin_memory()
            x = x.to(device=device, dtype=dtype, non_blocking=pin)

            z = None
            if source is not None:
                idx = torch.randint(0, source.size(0), (x.size(0),), device=source.device)
                z = source.index_select(0, idx)
                if source_pin:
                    z = z.pin_memory()
                z = z.to(device=device, dtype=dtype, non_blocking=source_pin)

            opt.zero_grad(set_to_none=True)
            if hasattr(generative_model, "set_training_progress"):
                generative_model.set_training_progress(global_step + 1, n_epochs * steps_per_epoch)
            # Parameters and optimizer state stay FP32; autocast only changes eligible operations.
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                loss = generative_model.loss(x, z=z)
            if loss.ndim != 0:
                raise ValueError(f"generative_model.loss must return a scalar, got shape {tuple(loss.shape)}")
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch_idx}, update {global_step + 1}, lr={opt.param_groups[0]['lr']:.6g} (before backward).")
            # Disabled scaling is a no-op, keeping one update path for FP32, BF16 and FP16.
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if grad_clip_norm is not None or not use_fp16_amp:
                try:
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), max_norm=float('inf') if grad_clip_norm is None else grad_clip_norm,
                        error_if_nonfinite=not use_fp16_amp,
                    )
                except RuntimeError as error:
                    if 'non-finite' not in str(error):
                        raise
                    raise RuntimeError(f"Non-finite gradients at epoch {epoch_idx}, update {global_step + 1}, lr={opt.param_groups[0]['lr']:.6g} (gradient norm): {error}") from error
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            stepped = scaler.get_scale() >= scale
            if use_fp16_amp:
                stats["amp_skipped_updates"] += int(not stepped)
            # Overflow recovery must not advance the learning rate or EMA without an optimizer step.
            if stepped:
                scheduler.step()
            global_step += 1
            if ema_net is not None and stepped:
                with torch.no_grad():
                    for average, parameter in zip(ema_net.parameters(), net.parameters(), strict=True):
                        average.lerp_(parameter, 1 - ema_decay)
                    for average, buffer in zip(ema_net.buffers(), net.buffers(), strict=True):
                        average.copy_(buffer)

            loss_value = loss.detach()
            epoch_loss_sum = loss_value if epoch_loss_sum is None else epoch_loss_sum + loss_value
            epoch_loss_count += 1
            if update_callback is not None and (global_step % callback_every_updates == 0 or global_step == n_epochs * steps_per_epoch):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                optimization_seconds += time.perf_counter() - epoch_started
                save_resume(epoch, start + len(x), perm, epoch_loss_sum, epoch_loss_count)
                callback_started = time.perf_counter()
                observe()
                callback_seconds = time.perf_counter() - callback_started
                validation_seconds += callback_seconds
                epoch_started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        optimization_seconds += time.perf_counter() - epoch_started

        # Epoch-end bookkeeping is deliberately light.
        should_record = epoch_idx % stats_freq_epochs == 0 or epoch_idx == n_epochs
        should_log = freq_logging > 0 and (epoch_idx % freq_logging == 0 or epoch_idx == n_epochs)
        should_checkpoint = ckpt_path is not None and epoch_idx % ckpt_freq_epochs == 0

        if should_record or should_log or should_checkpoint:
            if epoch_loss_sum is None or epoch_loss_count == 0:
                last_epoch_loss = float("nan")
            else:
                last_epoch_loss = float(epoch_loss_sum / epoch_loss_count)

        metrics = {}
        if (validation is not None or validation_fn is not None) and (should_record or should_log):
            validation_started = time.perf_counter()
            validation_loss = 0.0
            net.eval()
            generative_model._net = ema_net or net
            rng_devices = ([device.index if device.index is not None else torch.cuda.current_device()]
                           if device.type == "cuda" else [])
            # Fixed diffusion noise makes changes in validation loss comparable across epochs.
            with torch.inference_mode(), torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(0)
                if validation_fn is not None:
                    metrics = validation_fn(generative_model)
                    metrics = metrics if isinstance(metrics, dict) else {validation_metric: float(metrics)}
                else:
                    for start in range(0, len(validation), batch_size):
                        x = validation[start: start + batch_size]
                        if validation_pin:
                            x = x.pin_memory()
                        x = x.to(device=device, dtype=dtype, non_blocking=validation_pin)

                        z = None
                        if source is not None:
                            idx = torch.randint(0, source.size(0), (x.size(0),), device=source.device)
                            z = source.index_select(0, idx)
                            if source_pin:
                                z = z.pin_memory()
                            z = z.to(device=device, dtype=dtype, non_blocking=source_pin)

                        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                            loss = generative_model.loss(x, z=z)
                        if loss.ndim != 0:
                            raise ValueError(f"generative_model.loss must return a scalar, got shape {tuple(loss.shape)}")
                        validation_loss += float(loss) * len(x)
            generative_model._net = net
            last_validation_loss = metrics[validation_metric] if metrics else validation_loss / len(validation)
            if not math.isfinite(last_validation_loss):
                raise RuntimeError(f"Non-finite validation score at epoch {epoch_idx}.")
            metrics = metrics or {"validation_loss": last_validation_loss}
            if last_validation_loss < best_validation_loss - early_stopping_min_delta:
                best_epoch, best_validation_loss = epoch_idx, last_validation_loss
                epochs_without_improvement = 0
                if restore_best:
                    best_state = deepcopy((ema_net or net).state_dict())
            else:
                epochs_without_improvement += 1
            net.train()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            validation_seconds += time.perf_counter() - validation_started

        if should_record:
            stats["epoch"].append(epoch_idx)
            stats["training_loss"].append(last_epoch_loss)
            if validation is not None or validation_fn is not None:
                stats["validation_loss"].append(last_validation_loss)
            history.append({"epoch": epoch_idx, "updates": global_step, "loss": last_epoch_loss, "lr": opt.param_groups[0]["lr"],
                            "elapsed_seconds": elapsed_before_resume + time.perf_counter() - started,
                            "optimization_seconds": optimization_seconds, "validation_seconds": validation_seconds,
                            **({"smoothing_std": generative_model.smoothing_std} if hasattr(generative_model, "smoothing_std") else {}), **metrics})
            if log_grad_norm:
                grad_sq_sum = 0.0
                for param in net.parameters():
                    if param.grad is not None:
                        grad_sq_sum += float(param.grad.detach().pow(2).sum())
                grad_norm = math.sqrt(grad_sq_sum) if grad_sq_sum > 0.0 else None
                stats["grad_norm"].append(float("nan") if grad_norm is None else grad_norm)

        if should_log:
            lr_now = opt.param_groups[0]["lr"]
            labels = {"validation_loss": "val-loss", "validation_objective": "val-loss", "training_sw2": "tr-SW2", "validation_sw2": "val-SW2"}
            values = {validation_metric: last_validation_loss} if validation is not None or validation_fn is not None else {}
            values.update(metrics)
            fields = [f"{label}={values[name]:.3e}" if name.endswith("sw2") else f"{label}={values[name]:.3g}"
                      for name, label in labels.items() if name in values]
            fields.extend(f"{name}={value:.3g}" for name, value in values.items() if name not in labels)
            validation_log = " " + " ".join(fields) if fields else ""
            smoothing_log = f" smoothing={generative_model.smoothing_std:.2g}" if hasattr(generative_model, "smoothing_std") else ""
            logger.info("epoch %d/%d tr-loss=%.4g%s lr=%.2g%s", epoch_idx, n_epochs, last_epoch_loss, validation_log, lr_now, smoothing_log)

        if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
            logger.info("train | early stop at epoch %d | best epoch %d | validation %.6f",
                        epoch_idx, best_epoch, best_validation_loss)
            break

        if should_checkpoint:
            _save_ckpt(ckpt_path, ckpt_keep_last, epoch_idx, epoch_idx * steps_per_epoch,
                       last_epoch_loss, net, opt, scheduler, train_config, scaler if use_fp16_amp else None)
        save_resume(epoch + 1, 0, None, None, 0)
        next_start, permutation, saved_epoch_loss, saved_epoch_count = 0, None, None, 0

    if validation is not None or validation_fn is not None:
        stats.update({"best_epoch": best_epoch, "best_validation_loss": best_validation_loss})
    prefix_run = stop_after_epoch is not None and epoch_idx < n_epochs
    if best_state is not None and not prefix_run:
        net.load_state_dict(best_state)
        logger.info("train | restored best validation weights from epoch %d", best_epoch)
    elif ema_net is not None and not prefix_run:
        net.load_state_dict(ema_net.state_dict())

    if ckpt_path is not None:
        _save_ckpt(ckpt_path, ckpt_keep_last, epoch_idx, epoch_idx * steps_per_epoch,
                   last_epoch_loss, net, opt, scheduler, train_config, scaler if use_fp16_amp else None)

    logger.info("train | done")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stats.update({"epochs": epoch_idx, "updates": global_step, "train_seconds": elapsed_before_resume + time.perf_counter() - started,
                  "optimization_seconds": optimization_seconds, "validation_seconds": validation_seconds, "history": history})
    return generative_model, {"train_config": train_config, "stats": stats}


def _save_ckpt(ckpt_path, ckpt_keep_last, epoch_idx, global_step, last_loss, net, opt, scheduler, train_config, scaler=None) -> None:
    """Persist a checkpoint and rotate old ones."""
    if ckpt_path is None:
        return

    fname = ckpt_path / f"ckpt_epoch_{epoch_idx:04d}.pt"
    torch.save({
        "epoch": epoch_idx,
        "global_step": global_step,
        "loss": float(last_loss),
        "model_state": net.state_dict(),
        "opt_state": opt.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "train_config": train_config,
        **({"grad_scaler": scaler.state_dict()} if scaler is not None else {}),
    }, fname)

    last = ckpt_path / "ckpt_last.pt"
    try:
        if last.exists() or last.is_symlink():
            last.unlink()
        last.symlink_to(fname.name)
    except Exception:
        torch.save(torch.load(fname), last)

    if ckpt_keep_last > 0:
        ckpts = sorted(ckpt_path.glob("ckpt_epoch_*.pt"))
        for path in ckpts[: max(len(ckpts) - ckpt_keep_last, 0)]:
            try:
                path.unlink()
            except Exception:
                pass
