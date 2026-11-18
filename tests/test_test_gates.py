"""Reject missing and overlapping coverage before any numerical sweep starts."""

from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import pytest

from conftest import (CATEGORIES, CI_SHARDS, category_map, validate_shards,
                      pytest_collection_modifyitems)


def test_ci_shards_partition_every_category():
    validate_shards(CATEGORIES, CI_SHARDS)


@pytest.mark.parametrize('shards', [[], ['core', 'core or solvers']])
def test_missing_or_overlapping_shards_fail_collection(shards):
    with pytest.raises(pytest.UsageError, match='expected exactly one'):
        validate_shards({'core': ['test_example.py']}, shards)


def test_a_file_cannot_belong_to_two_categories():
    with pytest.raises(pytest.UsageError, match='multiple test categories'):
        category_map({'core': ['test_example.py'], 'solvers': ['test_example.py']})


def test_an_uncategorized_collected_file_is_rejected():
    item = SimpleNamespace(fspath=SimpleNamespace(basename='test_new_driver.py'))
    with pytest.raises(pytest.UsageError, match='lacks a test category'):
        pytest_collection_modifyitems(None, [item])


def test_gate_fingerprint_includes_non_python_test_inputs(tmp_path, monkeypatch):
    gate = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/validate_test_gate.py'))
    fixture = tmp_path / 'oracle.json'
    fixture.write_text('{"step": 1}\n')
    monkeypatch.setattr(subprocess, 'check_output', lambda *args, **kwargs: b'oracle.json\0')
    first = gate['gate_fingerprint'](tmp_path)
    fixture.write_text('{"step": 2}\n')
    assert gate['gate_fingerprint'](tmp_path) != first


def test_gate_requires_fresh_junit_output(tmp_path, monkeypatch):
    gate = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/validate_test_gate.py'))
    stale = tmp_path / 'full.xml'
    stale.write_text('<testsuites><testsuite tests="1"><testcase name="old"/></testsuite></testsuites>')
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=0))
    run = gate['run_gate']('full', None, 1, tmp_path, {})
    assert 'report_error' in run
    assert 'junit' not in run and 'tests_count' not in run
    assert not stale.exists()
