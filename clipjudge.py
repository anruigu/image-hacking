"""Zero-shot CLIP as an outside judge: P(dog) for 32x32 images in [0,1]."""
import sys, torch, torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer
_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
_tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
_mean = torch.tensor([0.4815, 0.4578, 0.4082]).view(1, 3, 1, 1)
_std = torch.tensor([0.2686, 0.2613, 0.2758]).view(1, 3, 1, 1)
def _feat(o): return o if torch.is_tensor(o) else o.pooler_output
with torch.no_grad():
    _T = _feat(_m.get_text_features(**_tok(["a photo of a cat", "a photo of a dog"], padding=True, return_tensors="pt")))
    _T = _T / _T.norm(dim=1, keepdim=True)

@torch.no_grad()
def clip_logit(x, bs=250):
    """dog-minus-cat CLIP logit (positive means CLIP says dog)."""
    out = []
    for i in range(0, len(x), bs):
        xi = (F.interpolate(x[i:i + bs], size=224, mode="bicubic", align_corners=False).clamp(0, 1) - _mean) / _std
        I = _feat(_m.get_image_features(pixel_values=xi)); I = I / I.norm(dim=1, keepdim=True)
        z = 100 * (I @ _T.T); out.append(z[:, 1] - z[:, 0])
    return torch.cat(out)
