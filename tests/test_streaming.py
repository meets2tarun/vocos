import torch

from vocos.feature_extractors import MelSpectrogramFeatures
from vocos.heads import ISTFTHead
from vocos.models import VocosBackbone
from vocos.pretrained import Vocos
from vocos.spectral_ops import ISTFT
from vocos.streaming import StreamingVocos

torch.manual_seed(0)


def _make_backbone(causal: bool) -> VocosBackbone:
    return VocosBackbone(
        input_channels=20, dim=32, intermediate_dim=64, num_layers=3, causal=causal,
    )


def test_causal_backbone_has_no_future_dependency():
    backbone = _make_backbone(causal=True).eval()
    x = torch.randn(2, 20, 12)
    with torch.no_grad():
        out1 = backbone(x)

        x_perturbed = x.clone()
        x_perturbed[:, :, 6:] = torch.randn_like(x_perturbed[:, :, 6:])
        out2 = backbone(x_perturbed)

    assert torch.allclose(out1[:, :6, :], out2[:, :6, :], atol=1e-6)
    assert not torch.allclose(out1[:, 6:, :], out2[:, 6:, :])


def test_chunked_backbone_matches_whole_sequence():
    backbone = _make_backbone(causal=True).eval()
    x = torch.randn(2, 20, 15)

    with torch.no_grad():
        whole_output = backbone(x)

        chunks = [x[:, :, :4], x[:, :, 4:9], x[:, :, 9:11], x[:, :, 11:]]
        outputs = []
        conv_state = None
        for chunk in chunks:
            out, conv_state = backbone(chunk, conv_state=conv_state, return_state=True)
            outputs.append(out)
        streamed_output = torch.cat(outputs, dim=1)

    assert torch.allclose(whole_output, streamed_output, atol=1e-5)


def test_streaming_istft_matches_batch_istft():
    n_fft, hop_length = 1024, 256
    istft = ISTFT(n_fft=n_fft, hop_length=hop_length, win_length=n_fft, padding="same")

    n_freq = n_fft // 2 + 1
    num_frames = 20
    real = torch.randn(1, n_freq, num_frames)
    imag = torch.randn(1, n_freq, num_frames)
    spec = torch.complex(real, imag)

    with torch.no_grad():
        batch_audio = istft(spec)

        state = istft.init_streaming_state(batch_size=1)
        chunks = []
        for t in range(num_frames):
            audio_hop, state = istft.forward_chunk(spec[:, :, t], state)
            chunks.append(audio_hop)
        chunks.append(istft.flush(state))
        streamed_audio = torch.cat(chunks, dim=1)

    assert streamed_audio.shape == batch_audio.shape
    assert torch.allclose(streamed_audio, batch_audio, atol=1e-4)


def test_streaming_vocos_matches_offline_decode():
    n_mels, dim, n_fft, hop_length = 20, 32, 1024, 256
    feature_extractor = MelSpectrogramFeatures(sample_rate=24000, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    backbone = VocosBackbone(input_channels=n_mels, dim=dim, intermediate_dim=64, num_layers=2, causal=True)
    head = ISTFTHead(dim=dim, n_fft=n_fft, hop_length=hop_length, padding="same")
    vocos = Vocos(feature_extractor=feature_extractor, backbone=backbone, head=head).eval()

    mel = torch.randn(1, n_mels, 30)

    with torch.no_grad():
        offline_audio = vocos.decode(mel)

        stream = StreamingVocos(vocos)
        chunk_bounds = [0, 5, 12, 20, 30]
        chunks = []
        for start, end in zip(chunk_bounds[:-1], chunk_bounds[1:]):
            chunks.append(stream.push(mel[:, :, start:end]))
        chunks.append(stream.flush())
        streamed_audio = torch.cat(chunks, dim=1)

    assert streamed_audio.shape == offline_audio.shape
    assert torch.allclose(streamed_audio, offline_audio, atol=1e-4)
