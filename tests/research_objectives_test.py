import torch

from research_objectives import (
    AttentionUnmixer,
    BranchSimilarity,
    CrossSampleStructuralSimilarity,
    EmbeddingReconstruction,
    TokenMLPSeparator,
    reconstruction_loss,
    unmixing_loss,
)


def test_reconstruction_shape_and_gradients():
    module = EmbeddingReconstruction(embedding_dim=512, bottleneck_dim=64)
    x = torch.randn(4, 512, requires_grad=True)
    loss = reconstruction_loss(x, module(x))
    loss.backward()
    assert module.encoder[0].weight.grad is not None
    assert x.grad is not None


def test_attention_unmixer_recovers_two_output_shapes():
    module = AttentionUnmixer(embedding_dim=512, num_tokens=32, model_dim=32, heads=4)
    a = torch.randn(4, 512, requires_grad=True)
    b = torch.randn(4, 512, requires_grad=True)
    mixed, context = module.mix_pair(a, b)
    recovered = module(mixed, context)
    assert mixed.shape == (4, 32, 16)
    assert context.shape == (4, 2, 16)
    assert recovered.shape == (4, 2, 512)
    unmixing_loss(a, b, recovered).backward()
    assert module.input_proj.weight.grad is not None
    assert a.grad is not None
    assert b.grad is not None


def test_token_mixing_is_randomized_and_non_attention_baseline_matches_shape():
    module = AttentionUnmixer(embedding_dim=512, num_tokens=32, model_dim=32, heads=4)
    a = torch.randn(2, 512)
    b = torch.randn(2, 512)
    torch.manual_seed(1)
    mixed_a, context_a = module.mix_pair(a, b)
    torch.manual_seed(2)
    mixed_b, context_b = module.mix_pair(a, b)
    assert not torch.equal(mixed_a, mixed_b)
    assert torch.equal(context_a, context_b)
    baseline = TokenMLPSeparator(embedding_dim=512, num_tokens=32)
    assert baseline(mixed_a, context_a).shape == (2, 2, 512)


def test_similarity_loss_has_gradient_and_is_finite():
    module = BranchSimilarity(branch_dim=256, projection_dim=32)
    fft = torch.randn(16, 256, requires_grad=True)
    stft = torch.randn(16, 256, requires_grad=True)
    loss = module(fft, stft)
    assert torch.isfinite(loss)
    loss.backward()
    assert fft.grad is not None
    assert stft.grad is not None


def test_cross_sample_structural_similarity_has_gradient():
    module = CrossSampleStructuralSimilarity(embedding_dim=512, num_tokens=32)
    embedding = torch.randn(8, 512, requires_grad=True)
    machine_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    loss = module(embedding, machine_ids)
    assert torch.isfinite(loss)
    loss.backward()
    assert embedding.grad is not None


def test_reconstruction_gradient_reaches_shared_encoder():
    shared = torch.nn.Linear(512, 512)
    decoder = EmbeddingReconstruction(embedding_dim=512, bottleneck_dim=64)
    x = torch.randn(4, 512)
    original = shared(x)
    loss = reconstruction_loss(original, decoder(original))
    loss.backward()
    assert shared.weight.grad is not None
    assert torch.isfinite(shared.weight.grad).all()
