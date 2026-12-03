"""MetricsTracker sample/epoch accounting under data parallelism.

Every trainer (train_pi / train_gr00t_n1_5 / train_gr00t_n1_7) constructs
MetricsTracker with the GLOBAL batch size (per-GPU batch * world_size).
``step()`` must therefore add exactly that global batch per step and must not
multiply by world_size again.
"""

torch = __import__("pytest").importorskip("torch")
dist = torch.distributed

from flagos_robo.train.utils.logging_utils import AverageMeter, MetricsTracker

PER_GPU_BATCH = 16
WORLD_SIZE = 6
GLOBAL_BATCH = PER_GPU_BATCH * WORLD_SIZE  # 96, as passed by the trainers
NUM_FRAMES = 52042
NUM_EPISODES = 428


def _tracker(initial_step=0):
    return MetricsTracker(
        GLOBAL_BATCH,
        NUM_FRAMES,
        NUM_EPISODES,
        {"loss": AverageMeter("loss", ":.3f")},
        initial_step=initial_step,
    )


def _fake_world(monkeypatch, world_size):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: world_size)


def test_step_counts_global_batch_once_under_ddp(monkeypatch):
    _fake_world(monkeypatch, WORLD_SIZE)
    t = _tracker()
    for _ in range(10):
        t.step()
    assert t.samples == 10 * GLOBAL_BATCH  # 960, not 5760
    assert abs(t.epochs - 960 / NUM_FRAMES) < 1e-12
    assert abs(t.episodes - 960 / (NUM_FRAMES / NUM_EPISODES)) < 1e-9


def test_step_matches_resume_initialisation(monkeypatch):
    """Stepping 10 times from 0 must equal resuming at step 10."""
    _fake_world(monkeypatch, WORLD_SIZE)
    fresh = _tracker()
    for _ in range(10):
        fresh.step()
    resumed = _tracker(initial_step=10)
    assert fresh.samples == resumed.samples
    assert fresh.epochs == resumed.epochs


def test_single_process_unchanged(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    t = _tracker()
    t.step()
    assert t.samples == GLOBAL_BATCH
