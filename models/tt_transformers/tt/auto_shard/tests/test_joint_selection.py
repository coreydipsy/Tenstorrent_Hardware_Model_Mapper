from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.cost_model import joint_selection


def test_host_only_precision_is_deferred_until_device_construction():
    host_args = object()
    with patch.object(
        joint_selection.block_execution,
        "precision_identity",
        side_effect=AttributeError("ModelArgs has no attribute compute_kernel_config_lofi"),
    ):
        assert joint_selection._preopen_precision(host_args, 28) is None


def test_unrelated_precision_attribute_errors_are_not_hidden():
    with patch.object(
        joint_selection.block_execution,
        "precision_identity",
        side_effect=AttributeError("unexpected precision configuration failure"),
    ):
        try:
            joint_selection._preopen_precision(object(), 1)
        except AttributeError as error:
            assert "unexpected" in str(error)
        else:
            raise AssertionError("unrelated precision errors must propagate")
