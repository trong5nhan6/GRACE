"""Model zoo shared by the GRACE and SOTA queues.
short name -> (timm name, args for every method, extra args for GRACE only), tuned for a 16 GB T4."""

MODELS = {
    # supervised ImageNet backbones (weakest frozen features for fine-grained retrieval)
    'deit_b':    ('deit_base_patch16_224.fb_in1k', ['--bs', '256'], ['--k', '8', '--cost_bs', '32']),
    'vit_b':     ('vit_base_patch16_224.augreg2_in21k_ft_in1k', ['--bs', '256'], ['--k', '8', '--cost_bs', '32']),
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
    'clip_l':    ('vit_large_patch14_clip_224.openai', ['--bs', '128'], ['--k', '4', '--cost_bs', '16']),
    'dinov2_l':  ('vit_large_patch14_reg4_dinov2.lvd142m', ['--bs', '128', '--img_size', '224'], ['--k', '4', '--cost_bs', '16']),
}

# models run by the notebooks, in ascending order of expected backbone quality
# (frozen-feature k-NN / retrieval on fine-grained data): DeiT-B < ViT-B < CLIP-B < SigLIP2-B < DINOv2-B
DEFAULT_MODELS = 'deit_b,vit_b,clip_b,siglip2_b,dinov2_b'
DATASETS = 'cub,cars,aircraft,pets,flowers'
