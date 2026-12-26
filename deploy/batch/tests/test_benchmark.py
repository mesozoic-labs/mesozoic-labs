"""Packing decisions need paired seeds, distinct processes and measured publication outcomes."""

import json
import os
import sys
import time

import pytest

from deploy.batch import benchmark

SPECIES = "allosaurus_fragilis"


def _worker(folder, species, seed):
    assert not {"GCS_BUCKET", "MESO_DRIVE", "GOOGLE_APPLICATION_CREDENTIALS"} & os.environ.keys()
    assert os.environ["MESOZOIC_LOGS_ROOT"] == str(folder)
    assert species == SPECIES
    # Exercise the local measurement harness without launching training or accessing a cloud.
    (folder / "pid").write_text(str(os.getpid()))
    time.sleep(0.2)
    return dict(
        recipe_sha256=f"sha256:{seed:064x}",
        science="passed" if seed == 42 else "failed",
        publication="verified",
        execution="completed",
        steps=50000,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="the local resource probe reads /proc")
def test_collect_isolated_local_workers(tmp_path, monkeypatch):
    from deploy.batch.benchmark_local import collect

    for key in ("GCS_BUCKET", "GOOGLE_APPLICATION_CREDENTIALS", "MESO_DRIVE"):
        monkeypatch.setenv(key, "must not reach any worker")
    out = tmp_path / "bench"
    data = collect(out, SPECIES, [42, 60], worker=_worker)
    assert data == json.loads((out / "measurements.json").read_bytes())
    assert len({path.read_text() for path in out.glob("*/*/pid")}) == 4
    result = benchmark.compare(data)
    for arm in ("singles", "packed"):
        assert result[arm]["verified_results"] == 2
        assert result[arm]["cpu_seconds"] > 0
        assert result[arm]["peak_mib_per_vm"] > 0
    with pytest.raises(FileExistsError):
        collect(out, SPECIES, [42, 60], worker=_worker)
    with pytest.raises(ValueError):
        collect(tmp_path / "swim", "keuppia_levante", [42, 60], worker=_worker)


@pytest.fixture
def measurements():
    def vm(seeds, duration):
        return dict(
            species=SPECIES,
            budget=50000,
            machine="fixture",
            vm_seconds=duration + 20,
            task_seconds=duration,
            cpu_seconds=duration * len(seeds),
            peak_mib=3000 * len(seeds),
            memory_mib=14000,
            timeout_seconds=72000,
            workers=[
                dict(
                    seed=s,
                    recipe_sha256=f"sha256:{s:064x}",
                    steps=50000,
                    elapsed_seconds=duration - 10,
                    execution="completed",
                    publication="verified",
                    science="passed",
                    clean_resets=40,
                )
                for s in seeds
            ],
        )

    return dict(singles=[vm([42], 1000), vm([60], 1100)], packed=vm([60, 42], 1300))


def test_compare_matches_by_seed_and_counts_shared_vm_once(measurements):
    result = benchmark.compare(measurements)
    assert not result["alarms"]
    assert result["elapsed_ratio_by_seed"][42] == pytest.approx(1290 / 990)
    assert result["singles"]["vm_hours_per_result"] == pytest.approx(2140 / 7200)
    assert result["packed"]["vm_hours_per_result"] == pytest.approx(1320 / 7200)
    assert result["vm_hours_saved_fraction"] == pytest.approx(1 - 1320 / 2140)


@pytest.mark.parametrize(
    "key,value", [("recipe_sha256", "sha256:" + "b" * 64), ("seed", 42), ("elapsed_seconds", float("nan"))]
)
def test_no_comparison_across_different_recipes_or_invalid_workers(measurements, key, value):
    measurements["packed"]["workers"][0][key] = value
    with pytest.raises(ValueError):
        benchmark.compare(measurements)


@pytest.mark.parametrize("key,value", [("machine", "different"), ("budget", 1), ("species", "keuppia_levante")])
def test_only_compare_equivalent_machines_and_workloads(measurements, key, value):
    measurements["packed"][key] = value
    with pytest.raises(ValueError):
        benchmark.compare(measurements)


def test_failed_publication_and_changed_quality_prevent_recommendation(measurements, tmp_path, monkeypatch, capsys):
    vm = measurements["packed"]
    vm.update(peak_mib=15000, timeout_seconds=1301)
    vm["workers"][0]["publication"] = "unconfirmed"
    vm["workers"][1]["clean_resets"] = 37
    path = tmp_path / "run.json"
    path.write_text(json.dumps(measurements))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--compare", str(path)])
    with pytest.raises(SystemExit) as exit_info:
        benchmark.main()
    assert exit_info.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["packed"]["verified_results"] == 1
    assert result["vm_hours_saved_fraction"] is None
    assert len(result["alarms"]) == 4


def test_preflight_counts_queued_and_packed_seeds(tmp_path, monkeypatch, capsys):
    jobs = [dict(state=state, seeds=[42]) for state in ("SCHEDULED", "ALLOCATED", "SUBMITTED", "QUEUED")]
    jobs.extend(
        [dict(state="RUNNING", seeds=[42, 60, 80]), dict(state="HELD", seeds=[60, 80]), dict(state="SUCCEEDED")]
    )
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps(jobs))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--plan", str(path)])
    benchmark.main()
    assert json.loads(capsys.readouterr().out) == dict(occupied=7, reserved=2, remaining=0)
    with pytest.raises(ValueError, match="nine|9-seed"):
        benchmark.capacity(jobs + [dict(state="SUBMITTED", seeds=[80])])
    with pytest.raises(ValueError, match="Unconfirmed"):
        benchmark.capacity([dict(state="UNKNOWN")])


@pytest.mark.skipif(sys.platform != "linux", reason="the local resource probe reads /proc")
@pytest.mark.parametrize("case", ["passed", "failed", "fault", "foreign"])
def test_local_measurement_reads_verified_worker_result(monkeypatch, tmp_path, case):
    from deploy.batch import benchmark_local, gcs, worker
    from deploy.batch.tests.fake_bucket import FakeBucket
    from environments.shared import result_bundle
    from environments.shared.run_layout import ARTIFACT_LAYOUT, stage_file

    manifest = {"status": "failed" if case in ("failed", "fault") else "complete", "run_id": "local-42"}
    provenance = dict(
        repository_commit="fixture", run_id="local-42", training_seed=60 if case == "foreign" else 42, species=SPECIES
    )

    def finish(client, targets, **options):
        assert type(client) is FakeBucket and targets is None
        assert options["kind"] == "quick_test" and options["checkpoint_every"] == options["eval_freq"] == 50000
        tree = worker.destination(options["species"], options["kind"])
        run = tmp_path / tree / options["run_id"]
        stage = run / "stages" / "01_hold"
        stage.mkdir(parents=True)
        (run / "provenance.json").write_text(json.dumps(dict(artifact_layout=ARTIFACT_LAYOUT)))
        progress = stage_file(stage, "progress.json")
        progress.parent.mkdir(exist_ok=True)
        progress.write_text('{"timesteps": 57344, "budget_timesteps": 50000}')
        panel = stage_file(stage, "hold_heading_report.json")
        panel.parent.mkdir(exist_ok=True)
        panel.write_text('{"result":{"n_clean_seeds": 37}}')
        client.data[f"{gcs.ROOT}/logs/{tree}/{run.name}/{gcs.MANIFEST}"] = json.dumps(manifest).encode()
        if case == "fault":
            raise RuntimeError("unexpected worker failure")

    monkeypatch.setattr(worker, "run", finish)
    monkeypatch.setattr(result_bundle, "verify_artifact_manifest", lambda run: manifest)
    monkeypatch.setattr(result_bundle, "load_provenance", lambda run: provenance)
    if case == "foreign":
        with pytest.raises(ValueError, match="Local publication mismatch"):
            benchmark_local._quick_test(tmp_path, SPECIES, 42)
        return
    if case == "fault":
        with pytest.raises(RuntimeError, match="unexpected worker failure"):
            benchmark_local._quick_test(tmp_path, SPECIES, 42)
        return
    result = benchmark_local._quick_test(tmp_path, SPECIES, 42)
    assert result["steps"] == 57344 and result["clean_resets"] == 37
    assert result["science"] == case and result["publication"] == "verified"
