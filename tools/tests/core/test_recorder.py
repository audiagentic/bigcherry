"""Recorder snapshot v1: pure platform tooling, no engine or GPU."""

from __future__ import annotations

import copy
import json

import pytest
from bigcherry.core import measurement_producers, recorder, run_records


def field(name="copies", *, kind="counter", typ="u64", unit="entries",
          phase="other", better="neutral", comparable=False):
    return {
        "name": name, "type": typ, "unit": unit, "kind": kind,
        "phase": phase, "better": better, "comparable": comparable,
    }


def fixture():
    return {
        "recorder_schema": 1,
        "engine_instance": 17,
        "process": {
            "start_mono_ns": 10, "generation": 1,
            "model_instance": "model_1", "clock_domain": "steady",
        },
        "capture": {
            "sequence": 1, "start_mono_ns": 100,
            "end_mono_ns": 110, "final": False,
        },
        "providers": [
            {
                "namespace": "experiment.tier-offload", "data_version": 1,
                "status": "ok",
                "fields": [
                    field(),
                    field("load", kind="gauge", typ="f64", unit="percent",
                          phase="prefill", better="lower", comparable=True),
                ],
                "values": {"copies": 12, "load": 3.5},
            },
            {
                "namespace": "scheduler.steps", "data_version": 2,
                "status": "ok",
                "fields": [
                    field("decode_steps", phase="decode", unit="steps",
                          better="higher", comparable=True),
                    field("idle", kind="gauge", typ="bool", unit="state"),
                ],
                "values": {"decode_steps": 9, "idle": False},
            },
        ],
        "complete": True,
    }


def test_schema_is_versioned_and_valid_snapshot_roundtrip():
    schema = recorder.load_schema()
    assert schema["$id"].endswith("recorder-snapshot:v1")
    assert schema["properties"]["recorder_schema"]["const"] == 1
    source = fixture()
    result = recorder.validate_snapshot(json.dumps(source).encode())
    assert result == source
    assert recorder.validate_snapshot(result) == source


@pytest.mark.parametrize("bad", [
    "12", None, True, -1, 1 << 64, 1.2, float("nan"), float("inf"),
    [], {"a": 1},
])
def test_bad_scalar_isolated(bad):
    source = fixture()
    source["providers"][0]["values"]["copies"] = bad
    result = recorder.validate_snapshot(source)
    assert result["providers"][0]["status"] == "error"
    assert result["providers"][0]["reason"] == "invalid_payload"
    assert result["providers"][0]["values"] == {}
    assert result["providers"][1] == source["providers"][1]
    assert result["complete"] is False


def test_f64_nonfinite_and_unrepresentable_integer_are_isolated():
    for bad in (float("nan"), float("inf"), -float("inf"), 1 << 60):
        source = fixture()
        source["providers"][0]["values"]["load"] = bad
        result = recorder.validate_snapshot(source)
        assert result["providers"][0]["status"] == "error"
        assert result["providers"][1]["status"] == "ok"


def test_unknown_field_and_duplicate_field_declaration_isolated():
    source = fixture()
    source["providers"][0]["values"]["undeclared"] = 99
    assert recorder.validate_snapshot(source)["providers"][0]["status"] == "error"
    source = fixture()
    source["providers"][0]["fields"].append(copy.deepcopy(source["providers"][0]["fields"][0]))
    result = recorder.validate_snapshot(source)
    assert result["providers"][0]["status"] == "error"
    assert result["providers"][1]["status"] == "ok"


def test_duplicate_namespace_is_fatal_not_last_wins():
    source = fixture()
    source["providers"][1]["namespace"] = source["providers"][0]["namespace"]
    with pytest.raises(recorder.RecorderError, match="duplicate provider namespace"):
        recorder.validate_snapshot(source)


def test_duplicate_json_field_key_invalidates_only_one_provider():
    raw = json.dumps(fixture())
    raw = raw.replace('"copies": 12', '"copies": 12, "copies": 13', 1)
    result = recorder.validate_snapshot(raw)
    assert result["providers"][0]["status"] == "error"
    assert result["providers"][1]["status"] == "ok"


def test_a_repeated_root_key_rejects_the_snapshot():
    for extra in ('"providers": []', '"sequence_of_nothing": 1, "sequence_of_nothing": 2'):
        raw = json.dumps(fixture()).rstrip()[:-1] + ", " + extra + "}"
        with pytest.raises(recorder.RecorderError, match="duplicate envelope JSON key"):
            recorder.validate_snapshot(raw)


def test_missing_is_absent_zero_is_measured():
    source = fixture()
    del source["providers"][0]["values"]["copies"]
    validated = recorder.validate_snapshot(source)
    assert "copies" not in validated["providers"][0]["values"]
    source["providers"][0]["values"]["copies"] = 0
    assert recorder.validate_snapshot(source)["providers"][0]["values"]["copies"] == 0


def test_unavailable_and_oversize_provider_do_not_discard_other_providers():
    for status, reason in (("unavailable", "not_ready"), ("oversize", "over_budget"),
                           ("not_reached", "not_registered")):
        source = fixture()
        source["providers"][0].update(status=status, reason=reason, values={})
        result = recorder.validate_snapshot(source)
        assert result["providers"][0]["status"] == status
        assert result["providers"][1]["values"]["decode_steps"] == 9
        assert result["complete"] is False


def test_envelope_and_declaration_limits():
    source = fixture()
    source["capture"]["end_mono_ns"] = 99
    with pytest.raises(recorder.RecorderError, match="precedes"):
        recorder.validate_snapshot(source)
    source = fixture()
    source["providers"][0]["fields"][0]["unit"] = "bytes in a sentence"
    result = recorder.validate_snapshot(source)
    assert result["providers"][0]["status"] == "error"
    source = fixture()
    source["process"]["generation"] = True
    with pytest.raises(recorder.RecorderError):
        recorder.validate_snapshot(source)


def end_fixture():
    source = fixture()
    source["capture"] = {
        "sequence": 2, "start_mono_ns": 120,
        "end_mono_ns": 130, "final": True,
    }
    source["providers"][0]["values"]["copies"] = 20
    source["providers"][0]["values"]["load"] = 2.0
    source["providers"][1]["values"]["decode_steps"] = 11
    source["providers"][1]["values"]["idle"] = True
    return source


def test_window_deltas_and_end_gauges():
    window = recorder.window_delta(fixture(), end_fixture())
    assert window["providers"][0]["values"] == {"copies": 8, "load": 2.0}
    assert window["providers"][1]["values"] == {"decode_steps": 2, "idle": True}


def test_missing_counter_does_not_turn_into_zero_delta():
    start, end = fixture(), end_fixture()
    del start["providers"][0]["values"]["copies"]
    assert "copies" not in recorder.window_delta(start, end)["providers"][0]["values"]
    del end["providers"][1]["values"]["decode_steps"]
    assert "decode_steps" not in recorder.window_delta(start, end)["providers"][1]["values"]


@pytest.mark.parametrize("change, match", [
    (lambda a, b: b.update(engine_instance=18), "process identity"),
    (lambda a, b: b["process"].update(generation=2), "process identity"),
    (lambda a, b: b["providers"][0].update(data_version=3), "version"),
    (lambda a, b: b["providers"][0]["fields"][0].update(unit="bytes"), "declaration"),
    (lambda a, b: b["providers"][0]["values"].update(copies=11), "backwards"),
    (lambda a, b: b["capture"].update(sequence=1), "sequence"),
    (lambda a, b: b["providers"].pop(), "set changed"),
])
def test_window_refusals(change, match):
    first, last = fixture(), end_fixture()
    change(first, last)
    with pytest.raises(recorder.RecorderError, match=match):
        recorder.window_delta(first, last)


def test_partial_window_does_not_project_failed_provider():
    start, end = fixture(), end_fixture()
    end["providers"][0]["status"] = "unavailable"
    end["providers"][0]["reason"] = "not_ready"
    end["providers"][0]["values"] = {}
    window = recorder.window_delta(start, end)
    assert not window["complete"]
    assert window["providers"][0]["values"] == {}
    assert window["providers"][1]["values"]["decode_steps"] == 2


def test_projection_is_generic_and_uses_phase_direction_and_units():
    metrics, specs = recorder.project_metrics(
        recorder.window_delta(fixture(), end_fixture()),
        counter_aggregation="window_delta",
    )
    assert set(metrics) == {"decode", "prefill", "ttft"}
    prefill_name = next(iter(metrics["prefill"]))
    decode_name = next(iter(metrics["decode"]))
    assert metrics["prefill"][prefill_name] == 2.0
    assert metrics["decode"][decode_name] == 2
    assert specs["prefill"][prefill_name] == {
        "direction": "lower", "gated": False, "unit": "percent",
        "aggregation": "end_value",
        "definition": "recorder:experiment.tier-offload.load:v1:gauge",
    }
    assert specs["decode"][decode_name]["aggregation"] == "window_delta"
    assert specs["decode"][decode_name]["direction"] == "higher"
    assert all(not spec["gated"] for group in specs.values() for spec in group.values())
    # No namespace dispatch or projected bool/neutral diagnostic counters.
    source = end_fixture()
    source["providers"][0]["namespace"] = "new.provider"
    source["providers"][0]["fields"][0]["better"] = "higher"
    source["providers"][0]["fields"][0]["comparable"] = True
    metrics2, _ = recorder.project_metrics(source)
    assert metrics2["other"] and next(iter(metrics2["other"].values())) == 20
    assert next(iter(metrics2["other"])) != decode_name


def test_projection_metric_names_are_collision_free():
    source = fixture()
    source["providers"][0]["namespace"] = "a.b"
    source["providers"][1]["namespace"] = "a-b"
    assert recorder._metric_name("a.b", "x") != recorder._metric_name("a-b", "x")
    assert recorder._metric_name("a_b", "x") != recorder._metric_name("a.b", "x")
    recorder.project_metrics(source)


def test_size_is_declaration_derived_and_does_not_pick_arbitrary_limit():
    source = fixture()
    a = recorder.worst_case_serialized_size(source)
    compact = json.dumps(recorder.validate_snapshot(source), ensure_ascii=True,
                         sort_keys=True, separators=(",", ":")).encode("ascii")
    assert a >= len(compact)
    extra = copy.deepcopy(source)
    extra["providers"][1]["fields"].append(field("another_count", unit="entries"))
    extra["providers"][1]["values"]["another_count"] = 0
    assert recorder.worst_case_serialized_size(extra) > a
    huge = copy.deepcopy(source)
    huge["providers"][0]["values"]["copies"] = (1 << 64) - 1
    huge["providers"][0]["values"]["load"] = -float.fromhex("0x1.fffffffffffffp+1023")
    encoded = json.dumps(huge, ensure_ascii=True, sort_keys=True,
                         separators=(",", ":")).encode("ascii")
    assert a >= len(encoded)


def test_publish_extensions_and_original_snapshot_as_sha_bound_input(tmp_path):
    raw = json.dumps(fixture(), separators=(",", ":")).encode()
    extension = {"experiment.tier-offload": {"schema_version": 1, "data": {"complete": True}}}
    kwargs = {
        "work_root": tmp_path, "run_id": "run-1",
        "recorded_at": "2026-12-01T00:00:00Z",
        "identity": {
            "engine": "engine-a", "build_id": "build",
            "binary_sha256": "a" * 64, "source_revision": "rev",
            "model": "model", "layout": "single",
        },
        "workload": {"name": "fixture", "definition": {}},
        "metrics": {"decode": {}, "prefill": {}, "ttft": {}},
        "effective_config": b"config", "argv": ["engine", "--run"],
        "environment": {}, "power_settings": {},
        "inputs": {"recorder_snapshot_v1": raw},
        "host_facts": {}, "feature_states": [],
        "metric_specs": {"decode": {}, "prefill": {}, "ttft": {}},
    }
    digest = measurement_producers.publish(**kwargs, extensions=extension)
    store = run_records.RunRecordStore(tmp_path)
    record = store.get_record(digest)
    assert record["extensions"] == extension
    assert store.get_blob(record["provenance"]["inputs"][0]["blob"]) == raw
    old = measurement_producers.publish(**{**kwargs, "run_id": "run-2"})
    assert "extensions" not in store.get_record(old)
    projected, projected_specs = recorder.project_metrics(
        recorder.window_delta(fixture(), end_fixture()),
        counter_aggregation="window_delta",
    )
    measured = measurement_producers.publish(
        **{**kwargs, "run_id": "run-3", "metrics": projected,
           "metric_specs": projected_specs},
    )
    assert store.get_record(measured)["metric_specs"] == projected_specs
    for invalid in (
        {"not valid": {"schema_version": 1, "data": {}}},
        {"example.test": {"schema_version": "bad", "data": {}}},
        {"example.test": {"schema_version": 1, "data": {}, "extra": 1}},
    ):
        with pytest.raises(run_records.RecordError):
            measurement_producers.publish(**kwargs, extensions=invalid)


def owner_s2_fixture(run_dir, snapshot=None):
    sample = fixture() if snapshot is None else snapshot
    raw = json.dumps(sample, separators=(",", ":")).encode()
    statuses = [
        {k: entry[k] for k in ("namespace", "status", "reason") if k in entry}
        for entry in recorder.validate_snapshot(raw)["providers"]
    ]
    receipt = {
        "status": "available", "file": "recorder.snapshot.v1.json",
         "size_bytes": len(raw), "complete": sample["complete"],
        "providers": statuses, "captured_before_stop": True,
    }
    session = {"recorder": receipt}
    (run_dir / "session.json").write_text(json.dumps(session))
    (run_dir / receipt["file"]).write_bytes(raw)
    return session, raw


def test_owner_s2_final_snapshot_ingestion_and_provider_projection(tmp_path):
    session, raw = owner_s2_fixture(tmp_path)
    extension, source, metrics, specs = recorder.read_owner_snapshot(
        tmp_path, session, required=("experiment.tier-offload", "scheduler.steps")
    )
    assert source == raw
    assert extension["schema_version"] == 1
    assert extension["data"]["status"] == "available"
    assert len(extension["data"]["providers"]) == 2
    assert metrics["prefill"] and metrics["decode"]
    assert all(not s["gated"] for fields in specs.values() for s in fields.values())

    # The regular MRC01 producer binds the exact bytes with its existing blob
    # writer; no secondary digest, producer registry or metrics-field switch.
    kwargs = {
        "work_root": tmp_path, "run_id": "recorder-s2",
        "recorded_at": "2026-12-02T00:00:00Z",
        "identity": {
            "engine": "engine-a", "build_id": "build",
            "binary_sha256": "a" * 64, "source_revision": "rev",
            "model": "model", "layout": "single",
        },
        "workload": {"name": "fixture", "definition": {}},
        "metrics": {"decode": {}, "prefill": {}, "ttft": {}},
        "effective_config": b"config", "argv": ["engine", "--run"],
        "environment": {}, "power_settings": {},
        "inputs": {}, "host_facts": {}, "feature_states": [],
        "metric_specs": {"decode": {}, "prefill": {}, "ttft": {}},
        "recorder_run_dir": tmp_path,
        "required_recorder_providers": ("scheduler.steps",),
    }
    digest = measurement_producers.publish(**kwargs)
    store = run_records.RunRecordStore(tmp_path)
    doc = store.get_record(digest)
    assert doc["extensions"]["engine_recorder"] == extension
    assert doc["metrics"]["decode"] == metrics["decode"]
    assert doc["metric_specs"]["prefill"] == specs["prefill"]
    ref = next(item["blob"] for item in doc["provenance"]["inputs"]
               if item["role"] == "engine_recorder_snapshot")
    assert store.get_blob(ref) == raw


def test_owner_s2_failed_optional_provider_is_not_a_missing_required_zero(tmp_path):
    sample = fixture()
    sample["providers"][0].update(
        status="unavailable", reason="not_ready", values={}
    )
    sample["complete"] = False
    session, raw = owner_s2_fixture(tmp_path, sample)
    extension, source, metrics, _ = recorder.read_owner_snapshot(
        tmp_path, session, required=("scheduler.steps",)
    )
    assert source == raw
    assert extension["data"]["complete"] is False
    assert len(metrics["decode"]) == 1
    assert not metrics["prefill"]
    with pytest.raises(recorder.RecorderError, match="required recorder provider"):
        recorder.read_owner_snapshot(
            tmp_path, session, required=("experiment.tier-offload",)
        )


def test_owner_s2_failure_receipts_and_atomic_write_refusals(tmp_path):
    session, raw = owner_s2_fixture(tmp_path)
    for reason in ("not_ready", "process_exited", "timeout",
                   "capture_incomplete", "snapshot_error"):
        unavailable = {"recorder": {"status": "unavailable", "reason": reason}}
        extension, source, metrics, specs = recorder.read_owner_snapshot(
            tmp_path, unavailable
        )
        assert source is None and metrics == {} and specs == {}
        assert extension["data"]["reason"] == reason
        with pytest.raises(recorder.RecorderError, match="required recorder"):
            recorder.read_owner_snapshot(
                tmp_path, unavailable, required=("scheduler.steps",)
            )
    file_path = tmp_path / "recorder.snapshot.v1.json"
    file_path.write_bytes(raw[:-1])
    with pytest.raises(recorder.RecorderError, match="size differs"):
        recorder.read_owner_snapshot(tmp_path, session)
    file_path.unlink()
    with pytest.raises(recorder.RecorderError, match="missing or unsafe"):
        recorder.read_owner_snapshot(tmp_path, session)
    other = tmp_path / "backing"
    other.write_bytes(raw)
    file_path.symlink_to(other)
    with pytest.raises(recorder.RecorderError, match="missing or unsafe"):
        recorder.read_owner_snapshot(tmp_path, session)
    file_path.unlink()
    file_path.write_bytes(raw)
    tampered = json.loads(json.dumps(session))
    tampered["recorder"]["providers"][0]["status"] = "error"
    with pytest.raises(recorder.RecorderError, match="differs"):
        recorder.read_owner_snapshot(tmp_path, tampered)


def test_owner_s2_concurrent_snapshot_reads_are_stable(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    session, raw = owner_s2_fixture(tmp_path)
    def read():
        return recorder.read_owner_snapshot(tmp_path, session)[1]
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(lambda _: read(), range(50))) == [raw] * 50


def test_fixed_width_histogram_wire_contract_and_computed_bound():
    source = fixture()
    decl = field("restore_landed_hist", typ="bins1p", unit="batches")
    decl["max_items"] = 4
    source["providers"][0]["data_version"] = 2
    source["providers"][0]["fields"].append(decl)
    source["providers"][0]["values"]["restore_landed_hist"] = [0, 2, 0, 7]
    validated = recorder.validate_snapshot(source)
    assert validated["providers"][0]["values"]["restore_landed_hist"] == [0, 2, 0, 7]
    encoded = json.dumps(validated, separators=(",", ":")).encode()
    assert len(encoded) < recorder.worst_case_serialized_size(encoded)

    for invalid in ([0, 2, 0], [0, 2, 0, -1], [0, 2, 0, 1 << 64],
                    [0, True, 0, 7], "0,2,0,7", 5):
        wrong = copy.deepcopy(source)
        wrong["providers"][0]["values"]["restore_landed_hist"] = invalid
        assert recorder.validate_snapshot(wrong)["providers"][0]["status"] == "error"
    bad = copy.deepcopy(source)
    del bad["providers"][0]["fields"][-1]["max_items"]
    assert recorder.validate_snapshot(bad)["providers"][0]["status"] == "error"
    bad = copy.deepcopy(source)
    bad["providers"][0]["fields"][0]["max_items"] = 2
    assert recorder.validate_snapshot(bad)["providers"][0]["status"] == "error"
