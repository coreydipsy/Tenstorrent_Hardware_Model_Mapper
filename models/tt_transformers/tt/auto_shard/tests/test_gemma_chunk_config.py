from models.tt_transformers.tt.auto_shard.cost_model.workload_config import chunk_limits_from_config


def test_chunk_resolver_preserves_subclass_for_super_and_does_not_mutate_host():
    class Base:
        def get_max_prefill_chunk_size(self):
            return {'N150':1024,'N300':2048,'N150x4':4096}[self.device_name]
    class GemmaLike(Base):
        base_model_name='gemma-3-27b'
        model_name='gemma-3-27b-it'
        arch_name='wormhole_b0'
        device_name='CPU'
        def get_max_prefill_chunk_size(self):
            return super().get_max_prefill_chunk_size()
    host=GemmaLike()
    assert chunk_limits_from_config(host)==((1,1024),(2,2048),(4,4096))
    assert host.device_name=='CPU'
