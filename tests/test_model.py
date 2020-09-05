from search_rank.model import build_pipeline

def test_build():
    assert 'clf' in build_pipeline().named_steps
