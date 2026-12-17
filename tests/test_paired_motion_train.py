import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from pytorch_advanced_mode.models.paired_motion import PairedMotionNet
from pytorch_advanced_mode.training import paired_motion_train as pmt


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    return pmt.synthetic_archives(tmp_path_factory.mktemp("p1"), seconds=32)


def _rewrite(source, target, **changes):
    with np.load(source, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays.update(changes)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    return target


def test_log_ratio_removes_static_per_carrier_gain_but_rejects_negative_amplitude():
    torch.manual_seed(3)
    model = PairedMotionNet()
    amplitude = 5 + 3 * torch.rand(2, 128, 4, 192)
    nodes = torch.ones(2, 128, 4, dtype=torch.bool)
    carriers = torch.ones(2, 4, 192, dtype=torch.bool)
    gain = 0.5 + 4 * torch.rand(1, 1, 4, 192)  # static per-link, per-carrier gain on (1 + amplitude)

    reference = model(amplitude, nodes, carriers)
    rescaled = model(gain * (1 + amplitude) - 1, nodes, carriers)

    for key in reference:
        torch.testing.assert_close(rescaled[key], reference[key], rtol=1e-4, atol=1e-5)
    amplitude[0, 3, 1, 7] = -0.5
    with pytest.raises(ValueError, match="negative amplitude"):
        model(amplitude, nodes, carriers)


def test_reader_loads_gated_labels_and_rejects_contract_violations(archives, tmp_path):
    running, empty = pmt.read_archive(archives[0]), pmt.read_archive(archives[2])
    assert (running.activity, len(running.labelled), len(running.negatives)) == ("running", 25, 0)
    assert (empty.activity, len(empty.labelled), len(empty.negatives)) == ("empty_belt", 0, 25)

    with np.load(archives[0]) as data:
        targets, mask = data["targets"], data["target_mask"]
        local_ok, runner, negative = data["local_ok"].copy(), data["runner_target"].copy(), data["negative_mask"].copy()
    local_ok[4] = False
    runner[0], negative[0] = False, True
    cases = {
        "failed the local RF checks": (archives[0], {"local_ok": local_ok}),
        "empty-belt archives cannot carry": (archives[2], {"targets": targets, "target_mask": mask}),
        "only empty-belt archives provide negative": (archives[0], {"runner_target": runner, "negative_mask": negative}),
        "method_version must be": (archives[0], {"method_version": "0.9"}),
    }
    for i, (message, (source, change)) in enumerate(cases.items()):
        with pytest.raises(ValueError, match=message):
            pmt.read_archive(_rewrite(source, tmp_path / str(i) / pmt.ARCHIVE, **change))
    with np.load(archives[0]) as data:
        arrays = {key: data[key] for key in data.files if key != "runner_mask"}
    np.savez_compressed(tmp_path / "missing.npz", **arrays)
    with pytest.raises(ValueError, match="missing P1 keys: \\['runner_mask'\\]"):
        pmt.read_archive(tmp_path / "missing.npz")


def test_training_refuses_without_three_eligible_days_or_with_two_athletes(archives, tmp_path):
    sessions, errors = pmt.load_sessions(archives[:6])
    out = tmp_path / "model.pt"

    code, report = pmt.train(sessions, errors, out=out)

    assert (code, report["status"], out.exists()) == (2, "REFUSED", False)
    assert "2 of 3 required days" in report["reasons"][0]
    assert pmt.main([str(p) for p in archives[:6]]) == 2

    sessions, _ = pmt.load_sessions(archives)
    assert pmt.readiness(sessions)["ready"]
    sessions[0].athlete = "ATHLETE_002"
    assert any("2 athletes" in reason for reason in pmt.readiness(sessions)["reasons"])


def test_leave_one_day_out_never_trains_on_the_held_out_day(archives, monkeypatch):
    sessions, _ = pmt.load_sessions(archives)
    days = pmt.readiness(sessions)["eligible_days"]
    seen = []

    def fake_fit(items, **_):
        seen.append({s.day for s, _ in items})
        return PairedMotionNet().eval(), pmt.label_stats(items), [1.0]

    monkeypatch.setattr(pmt, "fit", fake_fit)
    folds = pmt.leave_one_day_out(sessions, days, pmt.DEFAULTS)

    assert [f["held_out_day"] for f in folds] == days
    assert all(fold["held_out_day"] not in trained for fold, trained in zip(folds, seen))
    assert all(len(trained) == 2 for trained in seen)
    assert all(f["test_windows"] == 3 * 4 for f in folds)  # four non-overlapping windows per session


def _full_batch_loss(model, items, stats):
    batch = default_collate([pmt.Windows(items)[i] for i in range(len(items))])
    with torch.no_grad():
        outputs = model(batch["amplitude"], batch["node_mask"], batch["subcarrier_mask"])
        return float(pmt.masked_loss(outputs, batch, torch.tensor(stats["scale"]))[0])


def test_fit_reduces_loss_and_checkpoint_round_trip_is_exact(archives, tmp_path):
    sessions, _ = pmt.load_sessions(archives[:3])
    items = pmt.select(sessions, {sessions[0].day})[::2]
    hp = {"batch_size": 8, "lr": 3e-3, "weight_decay": 0.0, "seed": 1}

    untrained, stats, _ = pmt.fit(items, epochs=0, **hp)  # same seed: identical initialization
    model, _, history = pmt.fit(items, epochs=10, **hp)
    path = pmt.save_checkpoint(tmp_path / "ckpt.pt", model, {"synthetic": True, "label_stats": stats})
    restored, meta = pmt.load_checkpoint(path)

    assert len(history) == 10
    assert _full_batch_loss(model, items, stats) < 0.75 * _full_batch_loss(untrained, items, stats)
    assert meta == {"synthetic": True, "label_stats": stats}
    expected, actual = pmt.predict(model, items[:4]), pmt.predict(restored, items[:4])
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    with pytest.raises(FileExistsError):
        pmt.save_checkpoint(path, restored, meta)
