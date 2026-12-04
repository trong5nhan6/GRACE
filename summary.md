# GRACE results

Methods: 

`*` = re-implementation in the spirit of the method (their code targets BERT/LLMs); `†` = official code of the authors run on the same model / data / protocol (SnapViT NeurIPS 2025, VBP ICCV 2025 without fine-tuning, ToMe ICLR 2023: token merging, removes no parameters, matched on estimated compute; its "removed" column is the nominal budget).


## Retrieval: R@1 on held-out split C (full model in brackets)


## Classification: 20-NN top-1 accuracy, queries C vs labelled gallery G (full model in brackets)


## Retrieval agreement with the full model (fixed gallery G)


## Prototype (pseudo-class) agreement with the full model


## Measured speed-up (fp16, batch 128, same GPU type)

| dataset | model | budget | method | params removed | img/s | speedup |
|---|---|---|---|---|---|---|
