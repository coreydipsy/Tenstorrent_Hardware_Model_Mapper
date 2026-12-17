from models.tt_transformers.tt.auto_shard.cost_model.block_execution import program_candidates


def test_program_candidates_retains_shape_valid_mlp_grid_and_block_tuples():
    candidates = program_candidates(
        mlp_shapes=((1, 1, 32, 256), (1, 1, 256, 1024), (1, 1, 1024, 256)),
        hardware_grid=(8, 8),
        mlp_budget=262144,
        capacity=1499136,
        input_dtype="bf16", projection_dtype="bf8", product_dtype="bf8",
    )
    assert candidates
    assert all(c.policy.mlp_layout == "width_sharded" for c in candidates)
    assert len({c.policy.mlp_core_grid for c in candidates}) > 1
    assert all("__blocks_" in c.name for c in candidates)


def test_program_candidates_retains_shape_valid_attention_grid_and_block_tuples():
    candidates = program_candidates(
        attention_shapes=((1, 1, 32, 256), (1, 1, 256, 512), (1, 1, 256, 256)),
        hardware_grid=(8, 8),
        attention_budget=262144,
        capacity=1499136,
        input_dtype="bf16", projection_dtype="bf8",
        num_heads=2, num_kv_heads=1, head_dim=128,
    )
    assert candidates
    assert all(c.policy.attention_layout == "width_sharded" for c in candidates)
    assert len({c.policy.attention_core_grid for c in candidates}) > 1
    assert all("__blocks_" in c.name for c in candidates)
