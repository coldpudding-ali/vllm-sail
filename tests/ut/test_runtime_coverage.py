# SPDX-License-Identifier: Apache-2.0
"""Prevent runtime tests from falling between bare CPU UT and Pin UT."""

from pathlib import Path
from textwrap import dedent

import pytest

from tests.support.runtime_coverage import (
    PIN_MARKS,
    orphaned_tests,
    unrouted_tests,
    unrouted_ut_tests,
)

TESTS = Path(__file__).resolve().parents[1]

# Existing gaps at #551 (92a9251c). Remove entries as they are routed to Pin UT.
# Keep exact names even for modules skipped during collection, so a new test in
# one of those modules cannot silently inherit its siblings' exemption.
_KNOWN_GAPS = {
    "test_gdn_prefill_backends.py::test_the_installed_patch_binds_forward_pla_to_the_real_upstream_module",
    "test_kimi_k3_dsa_front_end.py::test_attention_op_receives_the_strided_column_slice",
    "test_kimi_k3_dsa_front_end.py::test_body_never_copies_the_query",
    "test_kimi_k3_dsa_front_end.py::test_both_gemms_run_on_the_packed_weights",
    "test_kimi_k3_dsa_front_end.py::test_cache_dtype_selects_the_prologue",
    "test_kimi_k3_dsa_front_end.py::test_delegates_to_upstream_off_ppu",
    "test_kimi_k3_dsa_front_end.py::test_install_replaces_target_and_records_the_original",
    "test_kimi_k3_dsa_front_end.py::test_platform_is_only_touched_inside_the_bodies",
    "test_kimi_k3_dsa_front_end.py::test_reapplication_is_rejected",
    "test_mla_mqa_query_concat.py::test_dcp_non_pcp_gathers_the_finished_tensor",
    "test_mla_mqa_query_concat.py::test_dcp_pcp_gathers_the_finished_tensor",
    "test_mla_mqa_query_concat.py::test_in_place_path_returns_one_contiguous_tensor",
    "test_mla_mqa_query_concat.py::test_pcp_without_extra_gather_returns_the_local_tensor",
    "test_nvtx_profiling.py::test_real_torch_attention_dump_restores_values_layout_and_native_parameters",
    "test_nvtx_profiling.py::test_real_torch_input_snapshot_roundtrip",
    "test_sparse_mla_fp8_prefill.py::test_an_unsupported_layout_fails_before_any_kernel_runs",
    "test_sparse_mla_fp8_prefill.py::test_copy_is_skipped_only_when_the_kernel_owns_the_buffer",
    "test_sparse_mla_fp8_prefill.py::test_install_replaces_targets_and_records_the_originals",
    "test_sparse_mla_fp8_prefill.py::test_kernel_delegates_to_upstream_when_the_flag_is_off",
    "test_sparse_mla_fp8_prefill.py::test_kernel_delegates_to_upstream_when_the_route_was_not_switched",
    "test_sparse_mla_fp8_prefill.py::test_mixed_batch_route_is_forced_off_when_enabled",
    "test_sparse_mla_fp8_prefill.py::test_mixed_batch_route_keeps_upstream_when_the_flag_is_off",
    "test_sparse_mla_fp8_prefill.py::test_mixed_batch_route_rejects_an_unsupported_deployment",
    "test_sparse_mla_fp8_prefill.py::test_paged_cache_rows_are_flattened_for_the_quantized_kernel",
    "test_sparse_mla_fp8_prefill.py::test_plain_prefill_keeps_the_head_padding_and_the_copy",
    "test_sparse_mla_fp8_prefill.py::test_platform_is_only_touched_inside_the_bodies",
    "test_sparse_mla_fp8_prefill.py::test_quantized_kernel_derives_topk_length_when_upstream_has_none",
    "test_sparse_mla_fp8_prefill.py::test_quantized_kernel_raises_when_a_call_breaks_the_contract",
    "test_sparse_mla_fp8_prefill.py::test_reapplication_is_rejected",
    "test_sparse_mla_fp8_prefill.py::test_separate_path_keeps_upstream_shapes_when_the_flag_is_off",
    "test_sparse_mla_fp8_prefill.py::test_shardq_prefill_hands_the_kernel_the_workspace_and_skips_the_copy",
    "test_sparse_mla_fp8_prefill.py::test_shardq_prefill_still_copies_when_the_kernel_allocates",
    "test_step5_sm80_routes.py::test_sm80_missing_launchers_report_no_compiled_op",
    "test_step5_sparse_cases.py::test_real_torch_special_topk_inputs_replay_without_synthetic_content",
    "test_step5_sparse_cases.py::test_real_torch_topk_dump_load_and_replay_uses_values_and_layout",
    "test_step5_static_experts.py::test_megamoe_full_logical_bank_loads_rank63_weights_and_scales",
}


def test_no_orphaned_runtime_tests():
    orphans = orphaned_tests(TESTS)
    assert not orphans, (
        "CI does not collect these tests. Move runtime unit tests to tests/ut/ "
        "with @pytest.mark.requires_runtime or device E2E tests to tests/e2e/:\n"
        + "\n".join(orphans)
    )


def test_runtime_importorskip_is_routed_to_pin_ut():
    gaps = unrouted_ut_tests(TESTS / "ut")
    assert not gaps - _KNOWN_GAPS, (
        "torch/vllm/triton importorskip skips bare CPU UT and Pin UT deselects these "
        "tests. Add @pytest.mark.requires_runtime or a suitable Pin UT marker:\n"
        + "\n".join(sorted(gaps - _KNOWN_GAPS))
    )
    assert not _KNOWN_GAPS - gaps, (
        "Remove resolved entries from _KNOWN_GAPS:\n"
        + "\n".join(sorted(_KNOWN_GAPS - gaps))
    )


def test_orphan_detection(tmp_path):
    tests = tmp_path / "tests"
    for folder in ("ut", "e2e", "tensor", "integration", "new_suite"):
        nested = tests / folder / "nested"
        nested.mkdir(parents=True)
        for name in ("test_math.py", "math_test.py", "helper.py"):
            (nested / name).touch()
    (tests / "root_test.py").touch()
    assert orphaned_tests(tests) == [
        "tests/integration/nested/math_test.py",
        "tests/integration/nested/test_math.py",
        "tests/new_suite/nested/math_test.py",
        "tests/new_suite/nested/test_math.py",
        "tests/root_test.py",
        "tests/tensor/nested/math_test.py",
        "tests/tensor/nested/test_math.py",
    ]


def test_suffix_modules_and_triton_are_checked(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    source = """
        def test_kernel():
            pytest.importorskip("triton")
        def test_language():
            pytest.importorskip("triton.language")
        def test_cpu():
            pytest.importorskip("triton_tools")
    """
    for name in ("kernel_test.py", "helpers.py"):
        (nested / name).write_text(dedent(source), encoding="utf-8")
    assert unrouted_ut_tests(tmp_path) == {
        "nested/kernel_test.py::test_kernel",
        "nested/kernel_test.py::test_language",
    }


def test_module_and_class_helpers_have_independent_names():
    source = """
        def _runtime():
            return pytest.importorskip("vllm")
        def _cpu(): pass
        def test_same_name():
            _runtime()
        class TestHelpers:
            def _runtime(self): pass
            @classmethod
            def _cpu(cls):
                return pytest.importorskip("torch")
            def test_same_name(self):
                self._runtime()
                _cpu()
            def test_global(self):
                _runtime()
            def test_self(self):
                self._cpu()
            @classmethod
            def test_cls(cls):
                cls._cpu()
    """
    assert unrouted_tests(dedent(source)) == {
        "test_same_name",
        "TestHelpers::test_global",
        "TestHelpers::test_self",
        "TestHelpers::test_cls",
    }


def test_class_usefixtures_and_fixture_aliases():
    source = """
        @pytest.fixture(name="runtime")
        def _installed():
            pytest.importorskip("vllm")
        def test_direct(runtime): pass
        def test_cpu(): pass
        @pytest.mark.usefixtures("runtime")
        class TestRuntime:
            def test_inherited(self): pass
            @pytest.mark.requires_runtime
            def test_marked(self): pass
        class TestLocal:
            @pytest.fixture(autouse=True, name="local_runtime")
            def _local(self, runtime): pass
            def test_autouse(self): pass
    """
    assert unrouted_tests(dedent(source)) == {
        "test_direct",
        "TestRuntime::test_inherited",
        "TestLocal::test_autouse",
    }


@pytest.mark.parametrize("marker", sorted(PIN_MARKS), ids="marker-{}".format)
def test_pin_mark_inheritance(marker):
    mark = f"pytest.mark.{marker}"
    assert not unrouted_tests(
        f"pytestmark = [pytest.mark.other, {mark}]\n"
        "torch = pytest.importorskip('torch')\ndef test_math(): pass"
    )
    source = f"""
        @pytest.fixture
        def runtime():
            return pytest.importorskip(modname="vllm.platforms")

        @{mark}
        class TestRouted:
            def test_inherited(self, runtime): pass

        class TestMixed:
            @{mark}()
            def test_marked(self, runtime): pass
            def test_unmarked(self, runtime): pass

        @pytest.mark.parametrize("x", [pytest.param(1, marks=[{mark}])])
        def test_all(x, runtime): pass

        @pytest.mark.parametrize("x", [pytest.param(1, marks={mark}), 2])
        def test_partial(x, runtime): pass
    """
    assert unrouted_tests(dedent(source)) == {
        "TestMixed::test_unmarked",
        "test_partial",
    }


def test_module_skip_covers_every_unmarked_test():
    source = """
        torch = pytest.importorskip("torch.nn")
        @pytest.mark.ppu
        def test_device(): pass
        def test_math(): pass
    """
    assert unrouted_tests(dedent(source)) == {"test_math"}


def test_helpers_are_checked_at_their_call_sites():
    source = """
        def _helper():
            return pytest.importorskip("torch")
        @pytest.fixture
        def runtime():
            return _helper()
        @pytest.mark.usefixtures("runtime")
        def test_usefixtures(): pass
        def test_indirect(runtime): pass
        def test_direct():
            pytest.importorskip("vllm")
        def test_cpu():
            pytest.importorskip("vllm_sail")
            pytest.importorskip("torchvision")
            class Stub:
                def unused(self):
                    pytest.importorskip("torch")
        @pytest.mark.requires_runtime
        def test_marked():
            _helper()
    """
    assert unrouted_tests(dedent(source)) == {
        "test_indirect",
        "test_direct",
        "test_usefixtures",
    }


def test_runtime_autouse_fixture_covers_unmarked_tests():
    source = """
        @pytest.fixture(autouse=True)
        def installed():
            pytest.importorskip("vllm")
        @pytest.mark.requires_runtime
        def test_marked(): pass
        def test_missing(): pass
    """
    assert unrouted_tests(dedent(source)) == {"test_missing"}
