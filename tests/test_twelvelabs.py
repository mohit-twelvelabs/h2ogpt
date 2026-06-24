"""Tests for the opt-in TwelveLabs video understanding / embedding backend.

Live tests are gated on TWELVELABS_API_KEY (skipped when unset). Get a free key
at https://twelvelabs.io. The no-network tests run always.
"""
import os

import pytest

from tests.utils import wrap_test_forked

have_twelvelabs_key = os.environ.get('TWELVELABS_API_KEY') is not None

# A short public sample video that TwelveLabs fetches server-side.
SAMPLE_VIDEO_URL = (
    "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/720/"
    "Big_Buck_Bunny_720_10s_1MB.mp4"
)


@wrap_test_forked
def test_twelvelabs_embeddings_requires_key_no_network():
    # No-network: missing key must raise a clear error, not silently no-op.
    from src.utils_langchain import TwelveLabsEmbeddings
    old = os.environ.pop('TWELVELABS_API_KEY', None)
    try:
        with pytest.raises(ValueError):
            TwelveLabsEmbeddings(model_name='marengo3.0', api_key=None)
    finally:
        if old is not None:
            os.environ['TWELVELABS_API_KEY'] = old


@wrap_test_forked
def test_twelvelabs_video_loader_requires_key_no_network():
    from src.vision.twelvelabs_video import TwelveLabsVideoLoader
    old = os.environ.pop('TWELVELABS_API_KEY', None)
    try:
        with pytest.raises(ValueError):
            TwelveLabsVideoLoader([SAMPLE_VIDEO_URL], api_key=None)
    finally:
        if old is not None:
            os.environ['TWELVELABS_API_KEY'] = old


@pytest.mark.skipif(not have_twelvelabs_key, reason="needs TWELVELABS_API_KEY")
@wrap_test_forked
def test_twelvelabs_embeddings_live():
    from src.utils_langchain import TwelveLabsEmbeddings
    emb = TwelveLabsEmbeddings(model_name='marengo3.0')
    vec = emb.embed_query("a cat playing piano")
    assert isinstance(vec, list) and len(vec) == 512
    assert all(isinstance(x, float) for x in vec[:8])


@pytest.mark.skipif(not have_twelvelabs_key, reason="needs TWELVELABS_API_KEY")
@wrap_test_forked
def test_twelvelabs_get_embedding_prefix_live():
    # Exercise the registry seam: hf_embedding_model='twelvelabs:...'.
    from src.gpt_langchain import get_embedding
    from src.utils_langchain import TwelveLabsEmbeddings
    emb = get_embedding(False, hf_embedding_model='twelvelabs:marengo3.0')
    assert isinstance(emb, TwelveLabsEmbeddings)


@pytest.mark.skipif(not have_twelvelabs_key, reason="needs TWELVELABS_API_KEY")
@wrap_test_forked
def test_twelvelabs_video_loader_live():
    from src.vision.twelvelabs_video import TwelveLabsVideoLoader
    docs = TwelveLabsVideoLoader([SAMPLE_VIDEO_URL], model_name='pegasus1.5').load()
    assert len(docs) == 1
    assert docs[0].page_content.strip()
    assert docs[0].metadata['source'] == SAMPLE_VIDEO_URL
