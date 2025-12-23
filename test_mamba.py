
import torch
from model import GPT, GPTConfig

def test_mamba_forward():
    print("Testing Mamba Forward Pass...")
    config = GPTConfig(
        n_layer=2,
        n_head=4,
        n_embd=64,
        block_size=128,
        vocab_size=100,
        use_mamba=True,
        d_state=16,
        d_conv=4,
        expand=2
    )
    model = GPT(config)
    print("Model created.")
    print("Mamba params present:", any("A_log" in n for n, _ in model.named_parameters()))
    

    x = torch.randint(0, 100, (2, 32)) # (B, T)
    targets = torch.randint(0, 100, (2, 32))
    logits, loss = model(x, targets)
    print("Forward pass successful.")
    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())
    assert logits.shape == (2, 32, 100)
    assert loss is not None

if __name__ == "__main__":
    test_mamba_forward()
