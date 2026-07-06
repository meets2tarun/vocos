from typing import List, Optional

import torch

from vocos.heads import ISTFTHead
from vocos.models import VocosBackbone
from vocos.pretrained import Vocos


class StreamingVocos:
    """
    Stateful streaming runtime around a causal `Vocos` model (i.e. one whose backbone was built
    with `causal=True`). Lets mel-spectrogram frames be pushed incrementally as they become
    available (e.g. from a streaming TTS acoustic model) and returns audio as soon as it's
    determined, instead of requiring the whole utterance up front.

    This class contains no model math of its own — it only threads the stateful `conv_state`
    (see `VocosBackbone.forward`) and ISTFT overlap-add state (see `ISTFTHead`/`ISTFT`) across
    calls, so there is a single source of truth for the underlying computation shared with the
    offline/training forward pass.

    Example:
        stream = StreamingVocos(vocos)
        for mel_chunk in mel_chunks:
            audio_chunk = stream.push(mel_chunk)  # (B, C, L) mel -> (B, K) audio
            ...
        audio_tail = stream.flush()
    """

    def __init__(self, vocos: Vocos):
        assert isinstance(vocos.backbone, VocosBackbone) and vocos.backbone.causal, (
            "StreamingVocos requires a VocosBackbone constructed with causal=True"
        )
        assert isinstance(vocos.head, ISTFTHead), "StreamingVocos currently only supports ISTFTHead"
        self.vocos = vocos
        self._conv_state: Optional[List[torch.Tensor]] = None
        self._istft_state = None

    def reset(self) -> None:
        """Clears all streaming state, e.g. before starting a new, unrelated utterance."""
        self._conv_state = None
        self._istft_state = None

    @torch.inference_mode()
    def push(self, mel_chunk: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            mel_chunk (Tensor): Newly available mel-spectrogram frames, shape (B, C, L).
            **kwargs: Extra conditioning (e.g. `bandwidth_id`) forwarded to the backbone.

        Returns:
            Tensor: Newly available audio samples, shape (B, K). K is usually `L * hop_length`,
                except during the very start of the stream where a small, fixed number of samples
                are withheld to match the offline model's windowing convention (see `flush`).
        """
        if mel_chunk.shape[-1] == 0:
            return mel_chunk.new_zeros(mel_chunk.shape[0], 0)

        if self._istft_state is None:
            self._istft_state = self.vocos.head.init_streaming_state(
                mel_chunk.shape[0], device=mel_chunk.device, dtype=mel_chunk.dtype
            )

        hidden, self._conv_state = self.vocos.backbone(
            mel_chunk, conv_state=self._conv_state, return_state=True, **kwargs
        )

        audio_chunks = []
        for t in range(hidden.shape[1]):
            audio_hop, self._istft_state = self.vocos.head.forward_chunk(hidden[:, t, :], self._istft_state)
            audio_chunks.append(audio_hop)
        return torch.cat(audio_chunks, dim=1)

    @torch.inference_mode()
    def flush(self) -> torch.Tensor:
        """Drains the ISTFT overlap-add tail at the end of a stream. Call `reset` afterwards."""
        assert self._istft_state is not None, "flush() called before any push()"
        return self.vocos.head.flush(self._istft_state)
