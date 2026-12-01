# Image Processing Methods

This document describes all image pre-processing and post-processing methods implemented in this repository for ultrasound skin segmentation.

---

## Pipeline Overview

Data flows through three distinct stages before and after the model.

**Stage 1 — Transforms (cached):** Applied once when the dataset is first loaded and the result is written to disk. Changing any transform invalidates the cache and triggers recomputation.

**Stage 2 — Augmentations and normalisation (runtime):** Applied at every training iteration directly from the cached tensors. These operations are excluded from the cache key and can be modified freely without regenerating stored data.

**Stage 3 — Post-processing pipeline:** Applied to the predicted class-index masks after argmax. Each step operates on binary one-hot representations and passes its output to the next step in the chain.

The split between stages 1 and 2 is deliberate: it allows augmentation hyperparameters to be tuned without the overhead of re-reading and re-transforming the raw dataset.

---

## 1. Transforms (Cached Pre-processing)

Transforms are applied to the raw image and label pair during caching. Images are loaded from disk, normalised to the range [0, 1], and permuted to channel-first format (C × H × W) before any transform is applied.

### 1.1 Single Channel Encoding

Converts a three-channel label image — where all channels carry the same integer value — into a single-channel class map. The transform is applied exclusively to label images; input images pass through unchanged.

A mapping from raw pixel intensities to class indices must be provided. Any pixel value absent from the mapping raises an error at cache time. The three classes used in this project are:

- **0** — background
- **1** — SLEB (Subepidermal Low Echogenic Band)
- **2** — Epidermis

The default mapping is {0 → 0, 128 → 1, 255 → 2}, corresponding to the pixel values used in the annotation masks.

---

### 1.2 Image Resizing

Resizes both the input image and the label to a fixed spatial resolution. The interpolation method is configurable for images; labels are always resized with nearest-neighbour interpolation to ensure that no fractional class values are introduced.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Method | Bilinear | Interpolation mode applied to the input image (`bilinear`, `nearest`, or `bicubic`) |
| Width | — | Target width in pixels |
| Height | — | Target height in pixels |

The resolutions used across experiments are summarised below:

| Resolution (H × W) | Models |
|--------------------|--------|
| 64 × 128 | UNet, DeepLabV3+ |
| 128 × 256 | PAN, DPT (early runs) |
| 224 × 224 | All models (final experiments) |

---

### 1.3 One-Hot Encoding

Converts a class-index label into a one-hot tensor of shape (num\_classes × H × W), where each spatial position has a value of 1 in the channel corresponding to its class and 0 elsewhere. This transform is not used in the default pipeline — labels are stored as class indices and converted to one-hot internally by the loss function — but it is available for alternative configurations.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Class mapping | None | Maps pixel values to channel indices; if omitted, a default 1-indexed mapping is generated |
| Number of classes | None | Required when no class mapping is provided |

---

## 2. Augmentations (Runtime, Not Cached)

All augmentation classes operate on paired (image, label) tensors of shape C × H × W. Geometric augmentations apply the same random transformation to both image and label to maintain spatial alignment. Intensity augmentations are applied to the input image only; the label is returned unchanged.

---

### 2.1 Random Horizontal Flip

Randomly flips both the image and the label along the horizontal axis (left–right reflection).

| Parameter | Default | Description |
|-----------|---------|-------------|
| p | 0.5 | Probability of applying the flip |

---

### 2.2 Random Vertical Flip

Randomly flips both the image and the label along the vertical axis (top–bottom reflection).

| Parameter | Default | Description |
|-----------|---------|-------------|
| p | 0.5 | Probability of applying the flip |

---

### 2.3 Random Rotation

Randomly rotates both the image and the label by an angle drawn uniformly from [−degrees, +degrees]. The image is resampled with bilinear interpolation; the label is resampled with nearest-neighbour interpolation to preserve integer class values. Pixels outside the image boundary after rotation are filled with zeros.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Degrees | — | Maximum rotation angle in degrees |
| p | 1.0 | Probability of applying the rotation |

---

### 2.4 Random Elastic Deformation

Applies a spatially smooth random displacement field to both the image and the label, simulating the natural anatomical variability present in ultrasound acquisitions. This is typically the most impactful augmentation for medical image segmentation tasks.

A random displacement field is generated by sampling uniform noise and smoothing it with an average-pooling kernel of width proportional to the sigma parameter. The smoothed field is scaled by alpha and added to an identity sampling grid. The image is resampled with bilinear interpolation using reflection padding; the label is resampled with nearest-neighbour interpolation.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Alpha | 30.0 | Magnitude of displacement, in pixels |
| Sigma | 5.0 | Spatial smoothness of the displacement field; larger values produce broader, smoother deformations |
| p | 0.5 | Probability of applying the deformation |

---

### 2.5 Random Brightness

Multiplies all pixel values of the input image by a random scalar drawn uniformly from [1 − max\_delta, 1 + max\_delta].

| Parameter | Default | Description |
|-----------|---------|-------------|
| Max delta | 0.2 | Maximum relative brightness change (e.g. 0.2 corresponds to ±20 %) |
| p | 0.5 | Probability of applying the transform |

---

### 2.6 Random Contrast

Adjusts image contrast by scaling pixel deviations from the per-image mean. The transformation is x\_new = (x − mean) × factor + mean, where factor is drawn uniformly from [1 − max\_delta, 1 + max\_delta]. Values above the mean are amplified and values below the mean are attenuated (or vice versa), increasing or decreasing contrast respectively.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Max delta | 0.3 | Maximum relative contrast change |
| p | 0.5 | Probability of applying the transform |

---

### 2.7 Normalisation

Standardises the input image channel-wise by subtracting the mean and dividing by the standard deviation: x\_norm = (x − mean) / std. The label is returned unchanged.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Mean | [0.485, 0.456, 0.406] | Per-channel mean values (ImageNet statistics by default) |
| Std | [0.229, 0.224, 0.225] | Per-channel standard deviation values (ImageNet statistics by default) |

When training transformer-based models (DINOv3, JEPA) on ultrasound data, ultrasound-specific statistics are used instead: mean = 0.449, std = 0.226.

---

### 2.8 Encoder-Specific Preprocessing

Applies the normalisation function associated with a specific pretrained encoder, as provided by the segmentation\_models\_pytorch library. This ensures that input statistics match the distribution seen during the encoder's pretraining. Used for models with pretrained convolutional or transformer encoders (PAN with ResNet-34, DPT with ViT-B/16).

| Parameter | Default | Description |
|-----------|---------|-------------|
| Encoder name | — | Name of the pretrained encoder (e.g. resnet34, vit\_base\_patch16\_224) |
| Encoder weights | imagenet | Pretrained weight set used to determine the normalisation statistics |

---

## 3. Post-processing

All post-processing classes are defined in [src/models/postprocessing.py](src/models/postprocessing.py) and are orchestrated by [src/segmentation/postprocess.py](src/segmentation/postprocess.py).

The pipeline operates on binary one-hot masks of shape B × C × H × W. Class-index predictions are first converted to one-hot format, then each post-processor is applied in sequence. After the full pipeline, the final class-index mask is recovered by taking the argmax over the channel dimension.

After each pipeline step, background channel pixels that spatially overlap with any active foreground channel are suppressed, ensuring that the argmax operation always selects the correct foreground class.

---

### 3.1 Connected Component Analysis

Identifies spatially distinct foreground regions and removes those that do not meet a minimum size criterion. This step reduces false positive detections by eliminating small spurious blobs that are unlikely to correspond to anatomical structures.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Min size | None | Minimum component area in pixels; components smaller than this threshold are removed. Mutually exclusive with Keep largest. |
| Keep largest | True | When Min size is not set, retains only the single largest connected component per class |
| Connectivity | 1 | Defines neighbourhood adjacency: 1 for 4-connectivity (edge-sharing), 2 for 8-connectivity (edge- and corner-sharing) |

In the default pipeline, a minimum size of 50 pixels is used with Keep largest disabled, so all regions above the threshold are retained.

---

### 3.2 Hole Filling

Fills enclosed holes within foreground regions, reducing false negatives caused by interior areas that were incorrectly classified as background.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Min hole size | None | Minimum hole area in pixels to fill. When set to None, all holes are filled regardless of size. |

When no minimum size is specified, standard binary hole filling is applied. When a threshold is provided, only background regions (enclosed by foreground on all sides) with area at or above the threshold are filled.

---

### 3.3 Morphological Operations

Applies classical binary morphological operations to refine the shape and continuity of segmentation regions.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Operation | Opening | One of: dilation, erosion, opening, closing, morphological gradient |
| Kernel size | 5 | Side length of the square structuring element in pixels (must be odd) |
| Iterations | 1 | Number of times the operation is applied sequentially |

The available operations and their effects are:

- **Dilation** — expands foreground regions outward; fills small gaps between adjacent regions.
- **Erosion** — shrinks foreground regions inward; removes thin protrusions and small isolated blobs.
- **Opening** (erosion followed by dilation) — removes small noise blobs while largely preserving the shape and size of larger regions.
- **Closing** (dilation followed by erosion) — seals small holes and gaps along region boundaries without substantially changing region extent.
- **Morphological gradient** (dilation minus erosion) — extracts the boundary pixels of each region.

In the default pipeline, closing is applied with a 3 × 3 kernel to seal thin gaps along region boundaries introduced by the preceding steps.

---

### 3.4 Gaussian Smoothing

Applies Gaussian blur to the continuous logit or probability maps produced by the model. This smooths out high-frequency noise in the predicted distributions before the argmax decision is made. The kernel size is derived automatically from the sigma parameter as the nearest odd integer greater than or equal to 6σ + 1.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Sigma | 1.0 | Standard deviation of the Gaussian kernel in pixels |

**Important:** this operation must be applied to the continuous probability maps, before argmax is computed. It is incompatible with the default pipeline, which operates on binary one-hot masks after argmax.

---

### 3.5 Median Filtering

Applies a sliding-window median filter to the continuous logit or probability maps, independently for each class channel. Median filtering removes salt-and-pepper noise while better preserving edge sharpness than Gaussian smoothing. It is particularly well-suited to ultrasound images, which exhibit speckle noise that can produce isolated high-confidence mispredictions.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Kernel size | 3 | Side length of the square filter window in pixels (must be odd) |

**Important:** same pre-argmax constraint as Gaussian Smoothing.

---

### 3.6 Boundary Refinement

Expands segmentation boundaries outward by a configurable number of pixels, increasing recall at region edges where the model prediction may be uncertain.

For each refinement iteration, the binary mask is both dilated and eroded with the same square structuring element. The difference (dilated AND NOT eroded) defines the boundary band, which is then added to the original mask.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Iterations | 1 | Number of refinement passes |
| Boundary width | 2 | Radial expansion in pixels; determines the structuring element size as (2 × boundary\_width + 1) |

---

### 3.7 Multi-Class Connected Component Analysis

A variant of Connected Component Analysis that applies independent, per-class filtering settings. This allows different size thresholds or retention strategies to be configured for each segmentation class, accommodating the differing spatial characteristics of the SLEB and epidermis layers.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Class configs | — | Dictionary mapping class index to CCA parameters (min\_size, keep\_largest) |
| Connectivity | 1 | Connectivity used for all classes |

---

### 3.8 Convex Hull Post-processing

Replaces each connected foreground region with its convex hull, enforcing convex shape constraints on the predicted regions. This is applicable when the segmented structure is known to be convex, as it fills concavities and smooths highly irregular boundaries.

The convex hull is computed from the pixel coordinates of each foreground region and rasterised back onto the image grid. All pixels falling inside the hull polygon are set to foreground.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Skip background | True | When enabled, class index 0 (background) is left unchanged |

**Note:** this method was removed from the default pipeline after testing revealed that the convex hull of the SLEB region expands over the epidermis layer, causing the epidermis class to be erased from the output.

---

## 4. Test-Time Augmentation

Test-time augmentation (TTA) reduces prediction variance by averaging model outputs over multiple augmented views of each input image. Four passes are performed per image:

| Pass | Transform |
|------|-----------|
| 1 | Identity (no transformation) |
| 2 | Horizontal flip |
| 3 | Vertical flip |
| 4 | Horizontal and vertical flip |

For each pass, the spatial transformation is reversed before the softmax probabilities are accumulated, so all four predictions are in the original image orientation. The final prediction is obtained by taking the argmax of the mean probability map across the four passes.

TTA increases inference time by approximately a factor of four. It is disabled by default.

---

## 5. Default Post-processing Pipeline

The default post-processing pipeline applies three steps in the following order:

1. **Connected Component Analysis** (min\_size = 50 px, keep\_largest = false, connectivity = 4) — removes foreground regions smaller than 50 pixels.
2. **Hole Filling** (min\_hole\_size = none) — fills all enclosed holes within the cleaned regions.
3. **Morphological Closing** (kernel\_size = 3, iterations = 1) — seals any remaining thin gaps along region boundaries.

The ordering is intentional: CCA removes spurious blobs before hole filling, preventing small artefacts from being incorporated into filled regions; closing then addresses boundary discontinuities introduced or revealed by the preceding steps.

---

## 6. Augmentation Profiles by Model Family

The set of augmentations applied during training varies across model families to reflect the different inductive biases and pretraining conditions of each architecture.

| Model family | Geometric augmentations | Intensity augmentations | Normalisation |
|---|---|---|---|
| UNet, ResidualUNet, AttentionUNet | H-flip (p = 0.1), rotation ±6° (p = 0.1) | None | None |
| DINOv3, JEPA | H-flip (p = 0.1), V-flip (p = 0.1), rotation ±15° (p = 0.1), elastic deformation α = 120, σ = 8 (p = 0.1) | Brightness ±20 % (p = 0.2), contrast ±20 % (p = 0.2) | Mean = 0.449, std = 0.226 |
| PAN, DPT | Same as DINOv3 / JEPA | Same as DINOv3 / JEPA | Encoder-specific (ImageNet statistics via SMP) |

Validation sets receive no augmentations. Only the cached transforms (single channel encoding, resizing) and, where applicable, normalisation are applied at validation time.
