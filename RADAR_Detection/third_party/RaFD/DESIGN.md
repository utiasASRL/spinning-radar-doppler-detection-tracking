# Architecture decisions (Stage B / Stage C)

All stages share: RADIATE loader, native-256 crop, single 'vehicle' class, CenterNet-style
Gaussian heatmap targets, rotated-IoU VOC AP eval, Adam lr2e-4 wd1e-2 / 10 epochs.

## Stage B — CenterFormer transformer/DETR head (single-frame)
Goal: match CenterFormer baseline ~61.8/52.6/19.2.
- Backbone: ResNet-34 + deconv neck -> BEV feature F [B,C,64,64] (C=64, stride 4). (shared w/ A)
- Center proposal: conv heatmap on F -> top-K peak positions (K=100) = query centers.
- Query init: bilinear-sample F at each center -> query embedding [B,K,C] (+ 2D pos-enc of center).
- Transformer decoder (L=3 layers): each layer =
    self-attn over K queries  +  **deformable cross-attention** sampling F around each query's
    reference point (n_points=4 offsets per head, pure-PyTorch grid_sample; no custom CUDA).
- Per-query regression heads (shared MLP): sub-pixel offset (2), size (2), orientation (cos/sin),
    and a class/objectness score (1). Box center = query center + offset.
- Training: heatmap focal loss on the proposal heatmap (as Stage A) + query losses.
    Query-target assignment: match each query to the GT whose center-cell it sits on (center
    queries come from GT-seeded heatmap peaks -> use the same center-cell target as Stage A).
    Losses: L1 on offset/size/orientation at matched queries + focal on proposal heatmap +
    BCE objectness (pos = query near a GT center).
- Decode: query score (objectness*heatmap) ranks boxes.

## Stage C — full RaFD (multi-frame, flow-guided)
Adds to Stage B:
1. **Feature enhancement** (per frame): 2 Swin blocks on F (window 32x32, shifted, single-head).
2. **Flow branch** (pairwise t, t-τ):
   - encode each F via 2 weight-shared conv+BN -> E [B,C/2,64,64].
   - ego-align E_{t-τ} into t via affine warp from data/pose.relative_bev (bilinear).
   - 2 global cross-attention blocks between E_t and aligned E_{t-τ}.
   - 4D cost volume C[h,w,h',w'] = <E_t(h,w), E_{t-τ}(h',w')> (downsample to 32x32 to bound mem:
     32^4=1M). flow V̂ = G − softmax(C)·G  (expected-coordinate displacement), upsample to 64.
   - GT flow: per track present in both frames & center-in-crop, V_gt at its Gaussian region =
     (center_{t-τ} − center_t) in feature px (ego-compensated to match aligned features);
     background 0. Loss L_flow = smooth-L1 over valid pixels. EPE metric = mean L2 there.
3. **Flow-guided propagation**: deformable cross-attn where query reference point in frame t-τ =
   r_t − V̂(r_t); 2 blocks; propagate/aggregate F_{t-τ} features into the t query embeddings.
   Multi-frame (T=4): chain pairwise t←t-1←t-2←t-3, accumulating flow.
- Total loss L = L_det (Stage B) + λ·L_flow  (start λ=1).

## Compute strategy
- Model is small (~24M, <2GB). Run ONE experiment per GPU (4 parallel), not DataParallel.
- Detached (setsid nohup) long runs; per-epoch full test mAP logged to run out_dir/log.jsonl.

## Known tunables for the recursive-match loop
batch (8 vs 16 vs 32), lr schedule (const vs cosine/step), wd (Adam vs AdamW), pretrained on/off,
eval score_thr, K, gaussian min_overlap, loss weights (wh 0.1), rotated-NMS on/off,
crop normalization (/255 vs standardize), feature stride (4 vs 2), flow cost-volume resolution.
