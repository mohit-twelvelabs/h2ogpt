"""
Opt-in TwelveLabs Pegasus video-understanding loader for h2oGPT.

Pegasus analyzes a video directly (audio + visuals + temporal context) and
returns a natural-language description, which is far lighter than the local
fiftyone frame-extraction + per-frame captioning path. The video is uploaded
to TwelveLabs (or fetched server-side from a public URL); no local GPU or
heavy vision dependencies are needed.

Requires the official `twelvelabs` SDK (``pip install twelvelabs``) and a
``TWELVELABS_API_KEY``. Grab a free key at https://twelvelabs.io.

This is entirely opt-in: nothing here runs unless explicitly invoked, and it
does not change any existing video ingestion behavior.
"""
import os
from typing import List, Optional

from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document

# Pegasus requires max_tokens in [512, 98304]; keep a sensible default.
DEFAULT_MAX_TOKENS = 2048
DEFAULT_PROMPT = (
    "Describe this video in detail, including the visible actions, objects, "
    "people, setting, on-screen text, and any spoken content."
)


class TwelveLabsVideoLoader(BaseLoader):
    """Load a video as a text Document using TwelveLabs Pegasus.

    Args:
        videos: A single local path / public URL or a list of them.
        model_name: Pegasus model, e.g. "pegasus1.5".
        prompt: Instruction passed to Pegasus.
        max_tokens: Max output tokens (must be >= 512).
        api_key: TwelveLabs API key; falls back to TWELVELABS_API_KEY env var.
    """

    def __init__(
        self,
        videos,
        model_name: str = "pegasus1.5",
        prompt: str = DEFAULT_PROMPT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        api_key: Optional[str] = None,
    ):
        if isinstance(videos, str):
            videos = [videos]
        self.videos = videos
        self.model_name = model_name
        self.prompt = prompt
        self.max_tokens = max(int(max_tokens), 512)
        self.api_key = api_key or os.environ.get("TWELVELABS_API_KEY")
        if not self.api_key:
            raise ValueError(
                "TwelveLabs video understanding requires a TWELVELABS_API_KEY "
                "env var (or api_key argument). Get a free key at "
                "https://twelvelabs.io."
            )
        try:
            from twelvelabs import TwelveLabs
        except ImportError as e:
            raise ImportError(
                "twelvelabs package not found, please install it with "
                "`pip install twelvelabs`"
            ) from e
        self._client = TwelveLabs(api_key=self.api_key)

    def _video_context(self, video):
        from twelvelabs.types.video_context import (
            VideoContext_AssetId,
            VideoContext_Url,
        )

        if isinstance(video, str) and video.startswith(("http://", "https://")):
            # Public URL: TwelveLabs fetches it server-side, no upload needed.
            return VideoContext_Url(url=video)
        # Local file: upload as an asset, then analyze by asset id.
        with open(video, "rb") as f:
            asset = self._client.assets.create(method="direct", file=f)
        return VideoContext_AssetId(asset_id=asset.id)

    def _analyze(self, video) -> str:
        res = self._client.analyze(
            model_name=self.model_name,
            video=self._video_context(video),
            prompt=self.prompt,
            max_tokens=self.max_tokens,
        )
        return res.data or ""

    def load(self) -> List[Document]:
        docs: List[Document] = []
        for video in self.videos:
            text = self._analyze(video)
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": video,
                        "parser": "TwelveLabsVideoLoader: %s" % self.model_name,
                    },
                )
            )
        return docs
