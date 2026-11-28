# UMD-muscle-pipeline

Hybrid deep-learning + geometry pipeline that measures **muscle architecture** from B-mode ultrasound images:

| Metric | Unit | Meaning |
|---|---|---|
| **PA** | degrees | Pennation angle – angle between the fascicles and the deep aponeurosis |
| **FL** | mm | Fascicle length – between the superficial and deep aponeuroses (extrapolated) |
| **MT** | mm | Muscle thickness – perpendicular distance between the two aponeuroses |

Everything lives in a single notebook: [`hybrid_muscle_pipeline.ipynb`](hybrid_muscle_pipeline.ipynb).

## How it works

```
image ─► bilateral filter ─► U-Net (aponeurosis) ─┐
                          └► U-Net (fascicles)   ─┴► masks resized to original resolution
      ─► cv2.fitLine geometry ─► 5-frame rolling median ─► physiological bound ─► submission.csv
```

1. **Pre-processing** – a bilateral filter smooths ultrasound speckle while keeping tissue edges sharp.
2. **Segmentation** – two lightweight U-Nets (~1.9 M parameters each), trained with a hybrid BCE + Dice loss,
   mixed precision, `ReduceLROnPlateau` and best-validation-Dice checkpointing.
3. **Geometry** – predicted masks are resized back to the original image size so angles are not distorted.
   - The two widest, vertically separated aponeurosis components are the superficial and deep aponeuroses; their inner
     borders are fitted with a robust (Huber) line fit.
   - Each fascicle component is fitted with a line; short, non-elongated or implausibly oriented ones are dropped and
     only the dominant tilt direction is kept. Medians over fascicles are reported.
4. **Post-processing**
   - Rolling median over each 5-frame cine-loop (NaN-aware, fills failed frames from neighbours).
   - Missing PA / MT values are imputed with the run median (flagged).
   - Consistency bound: `FL / (MT / sin(PA))` is clipped to `[0.90, 1.22]`; if FL could not be measured it is set to `MT / sin(PA)`.
5. **Export** – `submission.csv` (`image_id;pa_deg;fl_mm;mt_mm`) plus `pipeline_audit.csv` with raw, smoothed and final values
   and the flags for every image. The export refuses to write a file with missing rows or values.

## Data

The notebook expects one dataset folder containing:

```
apo_imgs_v1/      apo_masks_v1/      # aponeurosis images + masks
fasc_imgs_v1/     fasc_masks_v1/     # fascicle images + masks
test_images_v2/                      # test images
```

Images and masks are paired by file name (`<stem>` or `<stem>_mask`). The dataset root is found automatically under
`/kaggle/input` (on Kaggle) or `./input` (locally).

## Running

**On Kaggle:** add the datasets with *+ Add Input*, enable a GPU and run all cells.

**Locally:**

```bash
pip install torch opencv-python numpy pandas matplotlib pillow
# put the data under ./input, then:
jupyter notebook hybrid_muscle_pipeline.ipynb
```

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PIPELINE_INPUT_ROOT` | `/kaggle/input` or `./input` | where the data is |
| `PIPELINE_WORK_DIR` | `/kaggle/working` or `./working` | outputs, cached filtered images, weights |
| `PIPELINE_MM_PER_PIXEL` | read from TIFF metadata | pixel size in mm |
| `PIPELINE_EPOCHS` | `40` | training epochs per network |
| `PIPELINE_NUM_WORKERS` | `2` | DataLoader workers |

All other settings (image size, loss weights, thresholds, smoothing window, ratio bounds) are in the **Configuration** cell.

### Pixel size

FL and MT must be in millimetres. By default the pixel size is read per image from the TIFF / ImageJ calibration.
If the images carry none, set `MM_PER_PIXEL` or provide a `SPACING_CSV` (first column = file name, plus an `mm_per_pixel`
column); otherwise the inference step stops with an error instead of silently reporting pixels.

## Assumptions

- The aponeurosis mask contains **both** aponeuroses (probe at the top of the image: superficial above, deep below).
- The fascicle mask contains the visible fascicle segments.
- Cine-loops are 5 consecutive files in natural file-name order (or set `LOOP_GROUP_REGEX`).
