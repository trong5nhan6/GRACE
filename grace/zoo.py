"""Model zoo shared by the GRACE and SOTA queues.
short name -> (timm name, args for every method, extra args for GRACE only), tuned for a 16 GB T4."""

MODELS = {
    # main table: self-supervised (DINOv3) and language-supervised (CLIP, SigLIP2) foundation encoders
    'dinov3_s':  ('vit_small_patch16_dinov3.lvd1689m', ['--bs', '512'], ['--k', '16', '--cost_bs', '64']),
    'dinov3_b':  ('vit_base_patch16_dinov3.lvd1689m', ['--bs', '256'], ['--k', '8', '--cost_bs', '32']),
    'clip_b':    ('vit_base_patch16_clip_224.openai', ['--bs', '256'], ['--k', '8', '--cost_bs', '32']),
    'siglip2_b': ('vit_base_patch16_siglip_224.v2_webli', ['--bs', '256'], ['--k', '8', '--cost_bs', '32']),
    # DINO ViT-B/16: the backbone of SnapViT's main table (direct comparison with their paper)
    'dino_b':    ('vit_base_patch16_224.dino', ['--bs', '256'], ['--k', '8', '--cost_bs', '32']),
    # DINOv2 ViT-B/14 + registers, evaluated at 224 px (default 518 px is too slow on a T4)
    'dinov2_b':  ('vit_base_patch14_reg4_dinov2.lvd142m', ['--bs', '256', '--img_size', '224'], ['--k', '8', '--cost_bs', '32']),
    # scaling study (slow on a T4: run last / only on 1-2 datasets)
    'dinov3_l':  ('vit_large_patch16_dinov3.lvd1689m', ['--bs', '128'], ['--k', '4', '--cost_bs', '16']),
}

# priority order used by the notebooks
DEFAULT_MODELS = 'dinov3_b,clip_b,siglip2_b,dino_b,dinov3_s'
DATASETS = 'cub,cars,aircraft,pets,flowers'
