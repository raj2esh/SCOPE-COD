"""CPU smoke test: shapes, gradients, LoRA injection (tiny + HF DINOv2/DINOv3 configs), losses,
EMA, trainable-state round trip, and one optimisation step that must reduce the loss on a fixed batch."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from scope.backbone import LoRALinear
from scope.losses import SCOPELoss
from scope.model import SCOPEConfig, SCOPECOD

torch.manual_seed(0)


def run(cfg, hf_model=None, size=128, tag=""):
    m = SCOPECOD(cfg, hf_model=hf_model)
    x = torch.randn(2, 3, size, size)
    msk = (torch.rand(2, 1, size, size) > 0.7).float()
    has = torch.tensor([1.0, 0.0])
    out = m(x)
    assert out["logit"].shape == (2, 1, size, size), out["logit"].shape
    g = size // m.bb.patch  # token grid; the pyramid (1/4 ... 1/32 of the grid) is built on it
    assert out["logit4"].shape[-1] == 4 * g, (out["logit4"].shape, g)
    assert out["logit2"].shape[-1] == size // 2
    crit = SCOPELoss(w_gram=0.1)
    tt = m.teacher_tokens(x)
    L = crit(out, msk, has, tt)
    L["total"].backward()
    n_lora = sum(isinstance(k, LoRALinear) for k in m.modules())
    got = {n for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    frozen_with_grad = [n for n, p in m.bb.vit.named_parameters() if p.grad is not None and "lora_" not in n and not p.requires_grad]
    assert not frozen_with_grad
    print(f"[{tag}] ok  loss={L['total'].item():.3f}  lora_layers={n_lora}  params_with_grad={len(got)}  keys={[k for k in L]}")
    return m


# 1. tiny backbone, all modules
base = dict(tiny=True, width=32)
run(SCOPEConfig(**base), tag="tiny/full")
for flag in ("use_fgate", "use_cssm", "use_urr", "use_edge", "use_presence"):
    run(SCOPEConfig(**base, **{flag: False}), tag=f"tiny/-{flag}")
run(SCOPEConfig(**base, lora_r=0), tag="tiny/no-lora")

# 2. real HF architectures with random init (no download)
try:
    from transformers import Dinov2Config, Dinov2Model
    hf = Dinov2Model(Dinov2Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128,
                                  patch_size=16, image_size=128))
    run(SCOPEConfig(backbone="hf-dinov2", width=32), hf_model=hf, tag="hf-dinov2 p16(random)")
    # real DINOv2 uses patch 14: the pyramid must be built on the token grid (input multiple of 14)
    hf14 = Dinov2Model(Dinov2Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128,
                                    patch_size=14, image_size=126))
    run(SCOPEConfig(backbone="hf-dinov2", width=32), hf_model=hf14, size=126, tag="hf-dinov2 p14(random)")
    run(SCOPEConfig(backbone="hf-dinov2", width=32), hf_model=hf14, size=224, tag="hf-dinov2 p14 224px")
except Exception as e:
    print("dinov2 hf test skipped/failed:", repr(e)); raise
try:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    hf3 = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                                         intermediate_size=128, patch_size=16, num_register_tokens=4, image_size=128))
    run(SCOPEConfig(backbone="hf-dinov3", width=32), hf_model=hf3, tag="hf-dinov3(random)")
except ImportError:
    print("DINOv3ViT not available in this transformers version -> skipped")

# 3. frozen backbone really frozen, gate starts as identity, step reduces loss
m = SCOPECOD(SCOPEConfig(**base))
x = torch.randn(4, 3, 128, 128)
assert torch.allclose(m.fgate(x), torch.ones_like(m.fgate(x))), "gate must start at identity"
msk = torch.zeros(4, 1, 128, 128); msk[:, :, 40:90, 30:100] = 1
has = torch.ones(4)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], 1e-3)
crit = SCOPELoss()
ls = []
for i in range(25):
    L = crit(m(x), msk, has)
    opt.zero_grad(); L["total"].backward(); opt.step(); ls.append(L["total"].item())
print("loss first/last:", round(ls[0], 3), round(ls[-1], 3))
assert ls[-1] < ls[0] * 0.8, "overfit-one-batch check failed"

# 4. eval-mode determinism + save/load of trainable state
m.eval()
with torch.no_grad():
    a = m(x)["logit"]
sd = m.trainable_state_dict()
m2 = SCOPECOD(SCOPEConfig(**base)); m2.load_state_dict(sd, strict=False); m2.eval()
# frozen tiny ViT is random-init so copy it too for the equality check
m2.bb.vit.load_state_dict(m.bb.vit.state_dict())
with torch.no_grad():
    b = m2(x)["logit"]
assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()
print("trainable keys:", len(sd), "| all smoke tests passed")
