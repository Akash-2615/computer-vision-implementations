# Computer Vision (CV) Lab Implementations

A structured collection of **14 Computer Vision implementations** (11 Jupyter notebooks and 3 Python scripts) covering classical image processing, geometric transforms, depth-guided segmentation, feature matching & registration, OCR + vision-language captioning, video object detection/instance segmentation, industrial surface defect detection, and CNN image classification.

Every implementation lives in its own dedicated directory named after its CV approach, with matching `<approach>_input/` and `<approach>_output/` directories, portable relative paths inside every `.ipynb` and `.py` file, and a single deduplicated copy of the shared NEU-DET steel defect dataset.

---

## Directory Structure

```text
CV LAB/
├── README.md
├── shared_neu_det_surface_defect_dataset/               # Shared NEU-DET dataset (1,800 images + Pascal VOC XML)
│   ├── train/
│   └── validation/
│
├── interactive_2d_affine_transformations/               # Ex 1: Interactive 2D Affine Transformations GUI
│   └── interactive_2d_affine_transformations.ipynb
│
├── image_restoration_blending_morphing_laplacian/       # Ex 2: Blending, Morphing & Laplacian Edge Restoration
│   ├── image_restoration_blending_morphing_laplacian.ipynb
│   ├── image_restoration_blending_morphing_laplacian_input/
│   │   ├── image_restoration_blending_morphing_laplacian_input_damaged.png
│   │   └── image_restoration_blending_morphing_laplacian_input_reference.png
│   └── image_restoration_blending_morphing_laplacian_output/
│       └── image_restoration_blending_morphing_laplacian_output_restored.jpg
│
├── feature_detectors_comparison_sift_akaze_orb/         # Ex 3: SIFT vs AKAZE vs ORB Feature Comparison
│   ├── feature_detectors_comparison_sift_akaze_orb.ipynb
│   └── feature_detectors_comparison_sift_akaze_orb_input/
│       ├── feature_detectors_comparison_sift_akaze_orb_input_landmark1.jpeg
│       └── feature_detectors_comparison_sift_akaze_orb_input_landmark2.jpeg
│
├── monocular_depth_midas_watershed_segmentation/        # Ex 4: MiDaS Depth Estimation + Watershed Detection
│   ├── monocular_depth_midas_watershed_segmentation.ipynb
│   └── monocular_depth_midas_watershed_segmentation_input/
│       └── monocular_depth_midas_watershed_segmentation_input.png
│
├── rgbd_fused_watershed_grabcut_segmentation/           # Classical RGB-D Fused Watershed + GrabCut Pipeline
│   └── rgbd_fused_watershed_grabcut_segmentation.ipynb
│
├── ocr_easyocr_blip_captioning_prompted/                # Ex 5 (Prompted): BLIP ("a photo of") + EasyOCR
│   ├── ocr_easyocr_blip_captioning_prompted.ipynb
│   └── ocr_easyocr_blip_captioning_prompted_input/
│       ├── ocr_easyocr_blip_captioning_prompted_input_landmark.jpeg
│       └── ocr_easyocr_blip_captioning_prompted_input_scene_sign.jpeg
│
├── ocr_easyocr_blip_captioning_unconditional/           # Ex 5 (Unconditional): BLIP + EasyOCR
│   ├── ocr_easyocr_blip_captioning_unconditional.ipynb
│   └── ocr_easyocr_blip_captioning_unconditional_input/
│       ├── ocr_easyocr_blip_captioning_unconditional_input_landmark.jpeg
│       └── ocr_easyocr_blip_captioning_unconditional_input_defect_infographic.png
│
├── ocr_easyocr_blip_captioning_script/                  # Standalone Python Script: BLIP + EasyOCR
│   ├── ocr_easyocr_blip_captioning_script.py
│   ├── ocr_easyocr_blip_captioning_script_input/
│   │   └── ocr_easyocr_blip_captioning_script_input_landmark.jpeg
│   └── ocr_easyocr_blip_captioning_script_output/
│       └── ocr_easyocr_blip_captioning_script_output_landmark.jpeg
│
├── traffic_video_yolov3_maskrcnn_segmentation/          # Ex 6: YOLOv3 + Mask R-CNN on Traffic Video
│   ├── traffic_video_yolov3_maskrcnn_segmentation.ipynb
│   └── traffic_video_yolov3_maskrcnn_segmentation_input/
│       ├── traffic_video_yolov3_maskrcnn_segmentation_input_video.mp4
│       ├── traffic_video_yolov3_maskrcnn_segmentation_input_video_alt.mp4
│       ├── traffic_video_yolov3_maskrcnn_segmentation_input_yolov3.cfg
│       ├── traffic_video_yolov3_maskrcnn_segmentation_input_yolov3.weights
│       └── traffic_video_yolov3_maskrcnn_segmentation_input_coco.names
│
├── industrial_defect_detection_resnet34_fpn/            # Ex 7 (Notebook): ResNet34-FPN + Focal Loss on NEU-DET
│   ├── industrial_defect_detection_resnet34_fpn.ipynb
│   └── industrial_defect_detection_resnet34_fpn_output/
│       └── industrial_defect_detection_resnet34_fpn_output_weights.pth
│
├── industrial_defect_detection_yolov8/                  # Ex 7 (Python): YOLOv8n Fine-Tuning on NEU-DET
│   ├── industrial_defect_detection_yolov8.py
│   ├── industrial_defect_detection_yolov8_input/
│   │   └── industrial_defect_detection_yolov8_input_yolov8n.pt
│   └── industrial_defect_detection_yolov8_output/
│       ├── industrial_defect_detection_yolov8_output_yolo_dataset/
│       ├── industrial_defect_detection_yolov8_output_run/
│       ├── industrial_defect_detection_yolov8_output_ultralytics_runs/
│       ├── industrial_defect_detection_yolov8_output_per_class_ap50.png
│       ├── industrial_defect_detection_yolov8_output_inference_grid.png
│       ├── industrial_defect_detection_yolov8_output_inference_display.png
│       └── industrial_defect_detection_yolov8_output_training_curves.png
│
├── homography_registration_flipbook_sift_orb/           # Ex 8 (Notebook): SIFT/ORB + RANSAC Chaining & Flip-Book
│   ├── homography_registration_flipbook_sift_orb.ipynb
│   ├── homography_registration_flipbook_sift_orb_input/
│   │   ├── homography_registration_flipbook_sift_orb_input_cathedral_images/   (70 cathedral images)
│   │   ├── homography_registration_flipbook_sift_orb_input_landmark1.jpeg
│   │   └── homography_registration_flipbook_sift_orb_input_landmark2.jpeg
│   └── homography_registration_flipbook_sift_orb_output/
│       ├── homography_registration_flipbook_sift_orb_output_synthetic.gif
│       ├── homography_registration_flipbook_sift_orb_output_synthetic_frames/   (24 PNGs)
│       ├── homography_registration_flipbook_sift_orb_output_cathedral_images/   (70 JPGs)
│       └── homography_registration_flipbook_sift_orb_output_cathedral.gif
│
├── multi_detector_feature_matching_flipbook/            # Ex 8 (Python): SIFT + ORB + GFTT Benchmark & Flip-Book
│   ├── multi_detector_feature_matching_flipbook.py
│   ├── multi_detector_feature_matching_flipbook_input/                          (optional real image sequence)
│   └── multi_detector_feature_matching_flipbook_output/                         (GIF, MP4, match panels, charts)
│
└── fashion_mnist_cnn_classification/                    # Ex 11: Custom Deep CNN on Fashion-MNIST
    ├── fashion_mnist_cnn_classification.ipynb
    └── fashion_mnist_cnn_classification_output/
        ├── fashion_mnist_cnn_classification_output_model.keras
        └── fashion_mnist_cnn_classification_output_training_log.csv
```

---

## Quick Reference Index

| # | CV Approach Folder | Code File | Original File | Core Techniques / Models | Input Path (relative to implementation folder) | Output Path (relative to implementation folder) |
|---|---|---|---|---|---|---|
| 1 | `interactive_2d_affine_transformations` | `interactive_2d_affine_transformations.ipynb` | `1.ipynb` | 2D homogeneous affine matrix (`T × Sh × R × S`), `cv2.warpAffine`, OpenCV mouse & keyboard GUI | Synthetic `500x500` canvas generated in memory | Live OpenCV GUI window (no disk output) |
| 2 | `image_restoration_blending_morphing_laplacian` | `image_restoration_blending_morphing_laplacian.ipynb` | `ex 2.ipynb` | Alpha blending, linear morphing, Gaussian unsharp masking, Laplacian edge enhancement, PSNR & SSIM | `image_restoration_blending_morphing_laplacian_input/image_restoration_blending_morphing_laplacian_input_damaged.png`, `..._reference.png` | `image_restoration_blending_morphing_laplacian_output/image_restoration_blending_morphing_laplacian_output_restored.jpg` |
| 3 | `feature_detectors_comparison_sift_akaze_orb` | `feature_detectors_comparison_sift_akaze_orb.ipynb` | `3.ipynb` | SIFT (`NORM_L2`), AKAZE (`NORM_HAMMING`), ORB (`NORM_HAMMING`), `BFMatcher(crossCheck=True)` | `feature_detectors_comparison_sift_akaze_orb_input/feature_detectors_comparison_sift_akaze_orb_input_landmark1.jpeg`, `..._landmark2.jpeg` | Inline plots & pandas comparison table |
| 4 | `monocular_depth_midas_watershed_segmentation` | `monocular_depth_midas_watershed_segmentation.ipynb` | `4.ipynb` | `MiDaS_small` (`torch.hub`), Otsu thresholding, distance transform + `peak_local_max`, `cv2.watershed` | `monocular_depth_midas_watershed_segmentation_input/monocular_depth_midas_watershed_segmentation_input.png` | Inline depth map & Watershed detection plots |
| 5 | `rgbd_fused_watershed_grabcut_segmentation` | `rgbd_fused_watershed_grabcut_segmentation.ipynb` | `RGBD_MultiObject_Detection_Segmentation.ipynb` | Telea depth inpainting, bilateral filtering, depth-guided seeding, fused `skimage.segmentation.watershed`, `cv2.grabCut`, IoU/Dice eval | Synthetic RGB-D generator (`USE_REAL_DATA=False`; optional `rgbd_fused_watershed_grabcut_segmentation_input/your_rgb.png` & `your_depth.png`) | Inline visualizations & IoU/Dice evaluation tables |
| 6 | `ocr_easyocr_blip_captioning_prompted` | `ocr_easyocr_blip_captioning_prompted.ipynb` | `5.ipynb` | `Salesforce/blip-image-captioning-base` (prompted `"a photo of"`, `num_beams=5`) + `easyocr` | `ocr_easyocr_blip_captioning_prompted_input/ocr_easyocr_blip_captioning_prompted_input_landmark.jpeg`, `..._scene_sign.jpeg` | Inline caption & OCR bounding-box plots |
| 7 | `ocr_easyocr_blip_captioning_unconditional` | `ocr_easyocr_blip_captioning_unconditional.ipynb` | `5_out.ipynb` | `Salesforce/blip-image-captioning-base` (unconditional) + `easyocr` | `ocr_easyocr_blip_captioning_unconditional_input/ocr_easyocr_blip_captioning_unconditional_input_landmark.jpeg`, `..._defect_infographic.png` | Inline caption & OCR bounding-box plots |
| 8 | `ocr_easyocr_blip_captioning_script` | `ocr_easyocr_blip_captioning_script.py` | `ocr_image_captioning.py` | `Salesforce/blip-image-captioning-base` (unconditional) + `easyocr` CLI script | `ocr_easyocr_blip_captioning_script_input/ocr_easyocr_blip_captioning_script_input_landmark.jpeg` | `ocr_easyocr_blip_captioning_script_output/ocr_easyocr_blip_captioning_script_output_landmark.jpeg` |
| 9 | `traffic_video_yolov3_maskrcnn_segmentation` | `traffic_video_yolov3_maskrcnn_segmentation.ipynb` | `6.ipynb` | OpenCV DNN YOLOv3 + PyTorch `maskrcnn_resnet50_fpn` | `traffic_video_yolov3_maskrcnn_segmentation_input/traffic_video_yolov3_maskrcnn_segmentation_input_video.mp4` (+ `_yolov3.cfg`, `_yolov3.weights`, `_coco.names`, `_video_alt.mp4`) | Inline live Jupyter video frame rendering |
| 10 | `industrial_defect_detection_resnet34_fpn` | `industrial_defect_detection_resnet34_fpn.ipynb` | `7.ipynb` | Custom ResNet34 + FPN (`P3–P6`) + Focal Loss + Smooth L1 detector | `../shared_neu_det_surface_defect_dataset` | `industrial_defect_detection_resnet34_fpn_output/industrial_defect_detection_resnet34_fpn_output_weights.pth` |
| 11 | `industrial_defect_detection_yolov8` | `industrial_defect_detection_yolov8.py` | `EX7.py` / `new/EX7.py` | VOC-to-YOLO converter + Ultralytics `YOLOv8n` fine-tuning & evaluation | `../shared_neu_det_surface_defect_dataset` + `industrial_defect_detection_yolov8_input/industrial_defect_detection_yolov8_input_yolov8n.pt` | `industrial_defect_detection_yolov8_output/` (YOLO dataset, weights, AP/loss plots, inference grids) |
| 12 | `homography_registration_flipbook_sift_orb` | `homography_registration_flipbook_sift_orb.ipynb` | `8.ipynb` | SIFT/ORB + Lowe ratio test + RANSAC homography chaining, temporal median, ORB cathedral registration | Synthetic sequence + `homography_registration_flipbook_sift_orb_input/homography_registration_flipbook_sift_orb_input_landmark1.jpeg`, `..._landmark2.jpeg`, `..._cathedral_images/` (70 images) | `homography_registration_flipbook_sift_orb_output/` (`..._synthetic.gif`, `..._synthetic_frames/`, `..._cathedral_images/`, `..._cathedral.gif`) |
| 13 | `multi_detector_feature_matching_flipbook` | `multi_detector_feature_matching_flipbook.py` | `EX8.py` / `new/EX8.py` | SIFT (FLANN), ORB (BFMatcher), GFTT+ORB (Harris + ORB), RANSAC homography, alpha-blended flip-book | Optional `multi_detector_feature_matching_flipbook_input/` (falls back to 10-frame sunrise-to-sunset generator) | `multi_detector_feature_matching_flipbook_output/` (GIF, MP4, contact sheet, match pairs, performance charts) |
| 14 | `fashion_mnist_cnn_classification` | `fashion_mnist_cnn_classification.ipynb` | `11.ipynb` | TensorFlow/Keras custom 3-block Conv2D+BN+Dropout+GAP CNN + Cosine LR Decay | Auto-downloaded via `tf.keras.datasets.fashion_mnist.load_data()` | `fashion_mnist_cnn_classification_output/fashion_mnist_cnn_classification_output_model.keras` & `..._training_log.csv` |

---

## Prerequisites & Execution Notes

### Python Environment
Key libraries used across the lab implementations:
- **Core CV & Image Processing**: `opencv-python`, `numpy`, `pillow`, `scikit-image`, `scipy`, `matplotlib`, `imageio`
- **Deep Learning & Object Detection**: `torch`, `torchvision`, `tensorflow`, `ultralytics`
- **OCR & Vision-Language**: `easyocr`, `transformers`
- **Data / Config**: `pandas`, `pyyaml`, `scikit-learn`

### Running Implementations
- **Jupyter Notebooks (`.ipynb`)**: Open the notebook directly inside its approach folder (or run `jupyter notebook` / VS Code Jupyter from within that approach folder) so relative input/output paths resolve cleanly.
- **Python Scripts (`.py`)**: Each Python script resolves paths via `Path(__file__).resolve().parent`, so it can be run from either the repository root or inside its own folder:
  ```bash
  python3 ocr_easyocr_blip_captioning_script/ocr_easyocr_blip_captioning_script.py
  python3 industrial_defect_detection_yolov8/industrial_defect_detection_yolov8.py
  python3 multi_detector_feature_matching_flipbook/multi_detector_feature_matching_flipbook.py
  ```

---

## End-to-End Implementation Details

### 1. Interactive 2D Affine Transformations
- **File**: `interactive_2d_affine_transformations/interactive_2d_affine_transformations.ipynb` *(originally `1.ipynb`)*
- **CV Approach**: Real-time interactive 2D geometric affine transformation visualizer using homogeneous transformation matrices in OpenCV.
- **End-to-End Workflow**:
  1. Generates a `500 × 500` white RGB canvas with a centered `150 × 100` filled rectangle.
  2. Builds four `3 × 3` homogeneous matrices around canvas center `(250, 250)`:
     - Translation `T(tx, ty)`
     - Rotation `R(angle)` via `cv2.getRotationMatrix2D`
     - Scaling `S(scale_factor)`
     - Shearing `Sh(shear_x, shear_y)`
  3. Composes the combined matrix `M = T × Sh × R × S`, slices the `2 × 3` affine matrix, and applies `cv2.warpAffine(..., borderValue=(255, 255, 255))`.
  4. Handles real-time keyboard (`W/A/S/D` or Arrow keys for translation, `Q/E` for rotation, `+/-` for zoom, `ESC` to quit) and mouse callbacks (left-drag translate, right-drag shear) inside `"Interactive Window"`.
- **Input Path**: None (generated synthetically at runtime).
- **Output Path**: None written to disk (displays interactive OpenCV GUI window; includes extra macOS `cv2.waitKey(1)` after `cv2.destroyAllWindows()`).

---

### 2. Image Restoration via Blending, Morphing & Laplacian Edge Enhancement
- **File**: `image_restoration_blending_morphing_laplacian/image_restoration_blending_morphing_laplacian.ipynb` *(originally `ex 2.ipynb`)*
- **CV Approach**: Classical reference-guided image restoration combining weighted blending, multi-step linear morphing, Gaussian unsharp masking, and Laplacian high-frequency edge reinjection.
- **End-to-End Workflow**:
  1. Loads `damaged` and `reference` images (`1536 × 1024`), converts BGR→RGB, and resizes `reference` to match `damaged`.
  2. Demonstrates alpha blending (`image_blending(..., alpha=0.6)`) and 11-step linear morphing (`morph_images(..., steps=10)`), selecting the `50%` blend (`morphs[5]`).
  3. Applies Gaussian unsharp masking (`sigmaX=3`, weights `1.8` and `-0.8`) via `edge_enhancement()`.
  4. Extracts grayscale Laplacian edges (`cv2.Laplacian(..., cv2.CV_64F)`), converts to RGB, and blends `0.9 * enhanced + 0.1 * lap_rgb` to produce `final_restored`.
  5. Evaluates grayscale **PSNR** and **SSIM** (`skimage.metrics`) against `reference`, then writes the final JPEG.
- **Input Paths**:
  - `image_restoration_blending_morphing_laplacian_input/image_restoration_blending_morphing_laplacian_input_damaged.png`
  - `image_restoration_blending_morphing_laplacian_input/image_restoration_blending_morphing_laplacian_input_reference.png`
- **Output Path**:
  - `image_restoration_blending_morphing_laplacian_output/image_restoration_blending_morphing_laplacian_output_restored.jpg`
- **Observed Metrics**: `PSNR: 22.23`, `SSIM: 0.9269`.

---

### 3. Feature Detectors Comparison: SIFT, AKAZE & ORB
- **File**: `feature_detectors_comparison_sift_akaze_orb/feature_detectors_comparison_sift_akaze_orb.ipynb` *(originally `3.ipynb`)*
- **CV Approach**: Comparative benchmark of classical floating-point and binary local feature detectors/descriptors on a multi-view cathedral landmark pair.
- **End-to-End Workflow**:
  1. Loads `landmark1.jpeg` (`1500 × 1125`) and `landmark2.jpeg` (`2667 × 4000`) in grayscale (`cv2.IMREAD_GRAYSCALE`).
  2. Runs `detectAndCompute` + `cv2.BFMatcher(norm, crossCheck=True)` + distance sorting via `compare_detectors()`, visualizing the top 50 matches:
     - **SIFT** (`cv2.SIFT_create()`, `NORM_L2`)
     - **SURF** (attempted via `cv2.xfeatures2d.SURF_create()`, gracefully skipped when unavailable due to patent restrictions)
     - **AKAZE** (`cv2.AKAZE_create()`, `NORM_HAMMING`, open-source SURF alternative)
     - **ORB** (`cv2.ORB_create(nfeatures=2000)`, `NORM_HAMMING`)
  3. Aggregates keypoint counts, match counts, and runtime into a `pandas.DataFrame`.
- **Input Paths**:
  - `feature_detectors_comparison_sift_akaze_orb_input/feature_detectors_comparison_sift_akaze_orb_input_landmark1.jpeg`
  - `feature_detectors_comparison_sift_akaze_orb_input/feature_detectors_comparison_sift_akaze_orb_input_landmark2.jpeg`
- **Output Path**: Inline matplotlib match visualizations & comparison table (no files written to disk).
- **Observed Benchmark Results** (from saved notebook output):
  - `SIFT`: 10,208 / 106,867 keypoints, 5,740 matches, `16.9739 s`
  - `AKAZE`: 5,051 / 66,368 keypoints, 3,427 matches, `2.7209 s`
  - `ORB`: 2,000 / 2,000 keypoints, 591 matches, `0.3708 s`

---

### 4. Monocular Depth Estimation (MiDaS) & Watershed Segmentation
- **File**: `monocular_depth_midas_watershed_segmentation/monocular_depth_midas_watershed_segmentation.ipynb` *(originally `4.ipynb`)*
- **CV Approach**: Single-image RGB-to-Depth prediction using a pretrained `MiDaS_small` neural network followed by depth-guided Watershed instance segmentation and bounding-box extraction.
- **End-to-End Workflow**:
  1. Loads the indoor tabletop RGB image (`1401 × 1042`).
  2. Loads `intel-isl/MiDaS` (`MiDaS_small` + `small_transform`) from `torch.hub`, predicts relative inverse depth, bicubic-interpolates to original resolution, and normalizes to `0–255` `uint8`.
  3. Applies Otsu thresholding (`cv2.THRESH_BINARY + cv2.THRESH_OTSU`) to isolate foreground depth regions.
  4. Computes sure background (3× dilation with `5 × 5` kernel) and sure foreground using Euclidean distance transform (`cv2.distanceTransform`) + `skimage.feature.peak_local_max` (`min_distance=20, threshold_rel=0.2`) + `scipy.ndimage.binary_dilation(..., iterations=15)`.
  5. Generates markers via `cv2.connectedComponents`, executes `cv2.watershed(segmented_img, markers)`, extracts contours (`area > 200`), and draws labeled bounding boxes.
- **Input Path**:
  - `monocular_depth_midas_watershed_segmentation_input/monocular_depth_midas_watershed_segmentation_input.png`
- **Output Path**: Inline matplotlib figures (original RGB, MiDaS depth map, detected bounding boxes; no files written to disk).

---

### 5. Classical RGB-D Fused Watershed & GrabCut Multi-Object Segmentation
- **File**: `rgbd_fused_watershed_grabcut_segmentation/rgbd_fused_watershed_grabcut_segmentation.ipynb` *(originally `RGBD_MultiObject_Detection_Segmentation.ipynb`)*
- **CV Approach**: Training-free classical RGB-D multi-object detection and instance segmentation pipeline combining depth inpainting, RGB+Depth gradient fusion, marker-controlled Watershed, and per-instance GrabCut refinement, packaged into `RGBDObjectDetector`.
- **End-to-End Workflow**:
  1. **Data Generation / Loading**: `make_synthetic_scene()` renders 3D primitives (`box`, `circle`, `ellipse`) at depths `400–2000 mm` with sensor Gaussian noise and edge/random depth holes (`0.0`). Optional `load_rgbd_pair(rgb_path, depth_path, depth_scale)` supports real RealSense/Kinect/NYU-Depth/SUN RGB-D pairs when `USE_REAL_DATA = True`.
  2. **Preprocessing (`preprocess_rgbd`)**: Telea depth hole inpainting (`cv2.INPAINT_TELEA`), bilateral depth smoothing (`d=9, sigmaColor=0.08, sigmaSpace=9`), non-local means RGB denoising (`cv2.fastNlMeansDenoisingColored`), and Sobel gradient magnitudes (`rgb_grad`, `depth_grad`).
  3. **Depth-Guided Seeding (`depth_guided_markers`)**: Thresholds depth gradient at the 90th percentile to form discontinuity walls and splits connected interior regions using `distance_transform_edt` + `peak_local_max`.
  4. **Fused Watershed (`fused_watershed`)**: Runs `skimage.segmentation.watershed` on `0.5 * norm(rgb_grad) + 1.0 * norm(depth_grad)` and removes tiny fragments (`< 400 px`) and border-spanning background planes (`remove_background_fragments`).
  5. **GrabCut Refinement (`refine_with_grabcut`)**: Refines each coarse instance ROI with `cv2.grabCut` (`GC_INIT_WITH_MASK`, 5 iterations) with fallback safety checks.
  6. **3D Size & Evaluation**: Computes bounding boxes, centroids, median depth, pinhole metric dimensions (`focal_px=615.0`), compactness shape classification (`round` vs `angular`), and greedy one-to-one IoU/Dice evaluation (`evaluate`). Also includes a guarded (`ENABLE_DEEP_LEARNING_DEMO = False`) Torchvision `maskrcnn_resnet50_fpn` extension section.
- **Input Path**: Self-contained synthetic generator by default (`USE_REAL_DATA = False`); optional real RGB-D placeholders point to `rgbd_fused_watershed_grabcut_segmentation_input/your_rgb.png` and `rgbd_fused_watershed_grabcut_segmentation_input/your_depth.png`.
- **Output Path**: Inline visualizations, detection tables, and evaluation metrics (no files written to disk).
- **Observed Metrics** (synthetic 7-object scene, `seed=42`): `Precision @ IoU>=0.5: 1.000`, `Recall @ IoU>=0.5: 0.714`, `Mean IoU (matched): 0.998`, `Mean Dice (matched): 0.999`.

---

### 6. Prompted BLIP Image Captioning & EasyOCR
- **File**: `ocr_easyocr_blip_captioning_prompted/ocr_easyocr_blip_captioning_prompted.ipynb` *(originally `5.ipynb`)*
- **CV Approach**: Vision-language image captioning using **BLIP-base** conditioned with a steering prompt (`"a photo of"`) and beam search, combined with **EasyOCR** scene text localization and recognition.
- **End-to-End Workflow**:
  1. Loads `Salesforce/blip-image-captioning-base` (`BlipProcessor`, `BlipForConditionalGeneration`) on `cuda` / `mps` / `cpu`.
  2. Generates conditional captions using `text = "a photo of"`, `max_new_tokens=80`, `num_beams=5`, `length_penalty=1.0`, `repetition_penalty=1.3`.
  3. Initializes `easyocr.Reader(["en"])` and runs `reader.readtext(image_path)`.
  4. Draws polygon bounding boxes + recognized text overlays onto the image with the generated caption as plot title.
- **Input Paths**:
  - `ocr_easyocr_blip_captioning_prompted_input/ocr_easyocr_blip_captioning_prompted_input_landmark.jpeg`
  - `ocr_easyocr_blip_captioning_prompted_input/ocr_easyocr_blip_captioning_prompted_input_scene_sign.jpeg`
- **Output Path**: Inline matplotlib visualizations and console OCR logs (no files written to disk).
- **Observed Captions**:
  - Landmark: `"a photo of people walking in the rain in front of a cathedral"`
  - Scene sign: `"a photo of a man on top of a building"`

---

### 7. Unconditional BLIP Image Captioning & EasyOCR
- **File**: `ocr_easyocr_blip_captioning_unconditional/ocr_easyocr_blip_captioning_unconditional.ipynb` *(originally `5_out.ipynb`)*
- **CV Approach**: Unconditional **BLIP-base** image captioning paired with **EasyOCR** bounding-box text detection, evaluated on both a landmark photograph and a text-dense industrial defect infographic.
- **End-to-End Workflow**:
  1. Loads `Salesforce/blip-image-captioning-base` on `cuda` / `mps` / `cpu`.
  2. Generates unconditional captions (`processor(image, return_tensors="pt")`, `max_new_tokens=50`).
  3. Extracts English text polygons and confidence scores using `easyocr.Reader(["en"])`.
  4. Plots each image with red OCR polygon bounding boxes, text labels, and generated caption title.
- **Input Paths**:
  - `ocr_easyocr_blip_captioning_unconditional_input/ocr_easyocr_blip_captioning_unconditional_input_landmark.jpeg`
  - `ocr_easyocr_blip_captioning_unconditional_input/ocr_easyocr_blip_captioning_unconditional_input_defect_infographic.png`
- **Output Path**: Inline matplotlib visualizations and console OCR logs (no files written to disk).
- **Observed Captions**:
  - Landmark: `"a group of people walking around a city"`
  - Infographic: `"a diagram of the industrial sector"` (with dense EasyOCR text extraction across titles, metrics, and tech stack icons).

---

### 8. Standalone Python Script: BLIP Captioning & EasyOCR
- **File**: `ocr_easyocr_blip_captioning_script/ocr_easyocr_blip_captioning_script.py` *(originally `ocr_image_captioning.py`)*
- **CV Approach**: Non-interactive CLI/headless Python script implementing unconditional **BLIP-base** captioning + **EasyOCR** text extraction and exporting the captioned figure to disk.
- **End-to-End Workflow**:
  1. Resolves paths relative to `Path(__file__).resolve().parent` (`BASE_DIR`).
  2. Loads `ocr_easyocr_blip_captioning_script_input_landmark.jpeg`, generates an unconditional BLIP caption (`max_new_tokens=50`), and extracts text via `easyocr.Reader(['en'])`.
  3. Saves the captioned figure via `plt.savefig(...)` instead of blocking on GUI display.
- **Input Path**:
  - `ocr_easyocr_blip_captioning_script_input/ocr_easyocr_blip_captioning_script_input_landmark.jpeg`
- **Output Path**:
  - `ocr_easyocr_blip_captioning_script_output/ocr_easyocr_blip_captioning_script_output_landmark.jpeg`

---

### 9. Traffic Video Object Detection & Instance Segmentation (YOLOv3 + Mask R-CNN)
- **File**: `traffic_video_yolov3_maskrcnn_segmentation/traffic_video_yolov3_maskrcnn_segmentation.ipynb` *(originally `6.ipynb`)*
- **CV Approach**: Side-by-side comparison of single-stage Darknet **YOLOv3** object detection (OpenCV DNN) and two-stage **Mask R-CNN ResNet50-FPN** instance segmentation (PyTorch/Torchvision) on traffic video frames.
- **End-to-End Workflow**:
  1. Checks for (and downloads if missing) `yolov3.cfg`, `yolov3.weights`, and `coco.names` inside `traffic_video_yolov3_maskrcnn_segmentation_input/`.
  2. **Part 1 — YOLOv3**: Loads Darknet weights with `cv2.dnn.readNet`, reads frames from `1920 × 1080` traffic video (`660` frames, `23.98 fps`), builds `416 × 416` blobs (`1/255` scale `0.00392`), runs forward pass, applies confidence (`> 0.5`) filtering and `cv2.dnn.NMSBoxes(..., 0.5, 0.4)`, and renders live bounding boxes in Jupyter.
  3. **Part 2 — Mask R-CNN**: Loads `maskrcnn_resnet50_fpn(pretrained=True)` on `cuda`/`mps`/`cpu`, processes video frames via `F.to_tensor`, overlays per-instance binary masks (`mask > 0.5`, alpha `0.5`) and COCO labels (`score > 0.5`) live in Jupyter.
- **Input Paths**:
  - Active video: `traffic_video_yolov3_maskrcnn_segmentation_input/traffic_video_yolov3_maskrcnn_segmentation_input_video.mp4` (`1920 × 1080`, 660 frames)
  - Alternate sample video (kept for experimentation): `traffic_video_yolov3_maskrcnn_segmentation_input/traffic_video_yolov3_maskrcnn_segmentation_input_video_alt.mp4` (`768 × 432`, 377 frames)
  - Model configs/weights: `..._yolov3.cfg`, `..._yolov3.weights` *(237 MB; excluded from Git via `.gitignore` due to GitHub's 100 MB limit—auto-downloaded by Cell 1 if missing)*, `..._coco.names`
- **Output Path**: Live inline Jupyter frame display (`IPython.display.clear_output` + `PIL.Image`; no files saved to disk).

---

### 10. Industrial Surface Defect Detection — Custom ResNet34-FPN + Focal Loss
- **File**: `industrial_defect_detection_resnet34_fpn/industrial_defect_detection_resnet34_fpn.ipynb` *(originally `7.ipynb`)*
- **CV Approach**: Custom RetinaNet-style single-stage object detector in PyTorch built with a pretrained **ResNet34** backbone, 4-level **Feature Pyramid Network (P3–P6)**, shared 4-layer conv classification/regression towers, **Focal Loss** (`α=0.25, γ=2.0`), and **Smooth L1** box regression on the **NEU-DET** steel surface defect dataset.
- **Classes (6)**: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.
- **End-to-End Workflow**:
  1. `NEUDefectDataset` recursively pairs `images/` and Pascal VOC XML `annotations/`, resizing `200 × 200` images to `256 × 256` with horizontal/vertical flip and brightness/contrast/sharpness augmentations (`1,439` train paired / `360` validation).
  2. Extracts `C3/C4/C5` from `ResNet34`, computes `P3–P6` (`strides [8, 16, 32, 64]`, `128` channels), and generates `12` anchors per location (`scales [24, 48, 96, 192] × ratios [0.5, 1.0, 2.0]`).
  3. Trains for `50` epochs (`batch_size=8`) using `AdamW` with differential learning rates (`backbone lr=1e-5`, `FPN+head lr=1e-4`), `CosineAnnealingLR`, and gradient clipping (`10.0`), saving the lowest-loss checkpoint.
  4. Evaluates validation **mAP@0.5** (`score_thresh=0.35`, `nms_thresh=0.45`) and plots training loss curves, GT-vs-prediction grids, and per-class AP@0.5.
- **Input Path**:
  - `../shared_neu_det_surface_defect_dataset` (shared deduplicated NEU-DET dataset)
- **Output Path**:
  - `industrial_defect_detection_resnet34_fpn_output/industrial_defect_detection_resnet34_fpn_output_weights.pth`
- **Observed Results** (saved notebook outputs):
  - Best training loss: `0.4044` (epoch 45)
  - Validation `mAP@0.5 = 22.90%` (`crazing: 22.1%`, `inclusion: 9.1%`, `patches: 8.2%`, `pitted_surface: 73.9%`, `rolled-in_scale: 19.5%`, `scratches: 4.5%`).

---

### 11. Industrial Surface Defect Detection — YOLOv8n
- **File**: `industrial_defect_detection_yolov8/industrial_defect_detection_yolov8.py` *(consolidated from `EX7.py` and `new/EX7.py`)*
- **CV Approach**: End-to-end **Ultralytics YOLOv8n** fine-tuning pipeline on **NEU-DET**, including Pascal VOC XML → YOLO TXT dataset conversion, `dataset.yaml` generation, training, validation, and visualization.
- **End-to-End Workflow**:
  1. `prepare_dataset()` & `write_yaml()`: Converts Pascal VOC `.xml` bounding boxes from `shared_neu_det_surface_defect_dataset/` into normalized YOLO `.txt` labels and copies images into `..._yolo_dataset/` with `dataset.yaml` (skips conversion if already generated).
  2. `train_model()`: Fine-tunes `yolov8n.pt` (`epochs=30`, `imgsz=200`, `batch=16`, `optimizer="AdamW"`, `lr0=1e-3`, `patience=10`, `mosaic=0.5`) or loads existing `best.pt` if already trained.
  3. `evaluate_model()`: Runs `model.val()` and exports `per_class_ap50.png`.
  4. `run_inference()`: Stratified samples 12 validation images (`2` per class) and writes `inference_grid.png` and `inference_display.png`.
  5. `plot_training_curves()`: Reads `results.csv` and plots `training_curves.png`.
- **Input Paths**:
  - `../shared_neu_det_surface_defect_dataset`
  - `industrial_defect_detection_yolov8_input/industrial_defect_detection_yolov8_input_yolov8n.pt`
- **Output Paths** (inside `industrial_defect_detection_yolov8_output/`):
  - `industrial_defect_detection_yolov8_output_yolo_dataset/` (`dataset.yaml`, `train/`, `validation/`)
  - `industrial_defect_detection_yolov8_output_run/` (`weights/best.pt`, `weights/last.pt`, `results.csv`, `results.png`, `args.yaml`, `confusion_matrix*.png`, `Box*_curve.png`, batch visualizations)
  - `industrial_defect_detection_yolov8_output_ultralytics_runs/` (`detect/val/` validation plots & `mlflow/` tracking artifacts)
  - `industrial_defect_detection_yolov8_output_per_class_ap50.png`
  - `industrial_defect_detection_yolov8_output_inference_grid.png`
  - `industrial_defect_detection_yolov8_output_inference_display.png`
  - `industrial_defect_detection_yolov8_output_training_curves.png`
- **Observed Results** (from `results.csv` epoch 30): `mAP@0.50 = 0.7302`, `mAP@0.50:0.95 = 0.3833`, `Precision = 0.7060`, `Recall = 0.6402`.

---

### 12. Homography Image Registration & Flip-Book Animation (SIFT / ORB + RANSAC)
- **File**: `homography_registration_flipbook_sift_orb/homography_registration_flipbook_sift_orb.ipynb` *(originally `8.ipynb`)*
- **CV Approach**: Feature-based geometric image registration and flip-book animation using **SIFT/ORB** keypoint matching, Lowe's ratio test, **RANSAC homography estimation**, homography chaining, and temporal median compositing.
- **End-to-End Workflow**:
  1. **Part A — Synthetic Sequence Registration (Cells 1–11)**: Generates 24 (`400 × 600`) synthetic textured frames with sinusoidal drift, rotation, scale, and brightness jitter (`gt_Ms`). Extracts SIFT keypoints (`nfeatures=3000`, ORB fallback), matches consecutive pairs with `BFMatcher` + Lowe ratio (`0.75`), estimates pairwise RANSAC homographies (`ransac_thresh=5.0`), chains accumulated homographies `H_accum` back to frame 0, warps with `cv2.warpPerspective`, plots MAE improvement & sharp temporal median composite, displays a `FuncAnimation` side-by-side flip-book, and exports both `..._synthetic.gif` (`1759.3 KB`) and `24` aligned PNGs.
  2. **Part B — Real Landmark Pair Demo (Cell 12)**: Registers `landmark2.jpeg` onto `landmark1.jpeg` and visualizes RANSAC inliers and a 50/50 blend.
  3. **Part C — Cathedral Image Dataset ORB Registration (Cell 13)**: Loads `70` Gothic cathedral images (Chartres, Cologne, Milan, Notre-Dame, St. Vitus), matches consecutive pairs with `ORB(nfeatures=5000)` + `BFMatcher(NORM_HAMMING, crossCheck=True)` (top 100 matches), sequentially registers with `cv2.findHomography(..., cv2.RANSAC, 5.0)`, writes `70` aligned JPEGs (`aligned_000.jpg..aligned_069.jpg`), and exports `..._cathedral.gif`.
- **Input Paths**:
  - `homography_registration_flipbook_sift_orb_input/homography_registration_flipbook_sift_orb_input_landmark1.jpeg`
  - `homography_registration_flipbook_sift_orb_input/homography_registration_flipbook_sift_orb_input_landmark2.jpeg`
  - `homography_registration_flipbook_sift_orb_input/homography_registration_flipbook_sift_orb_input_cathedral_images/` (70 JPEGs)
- **Output Paths** (inside `homography_registration_flipbook_sift_orb_output/`):
  - `homography_registration_flipbook_sift_orb_output_synthetic.gif`
  - `homography_registration_flipbook_sift_orb_output_synthetic_frames/` (`frame_000.png` .. `frame_023.png`)
  - `homography_registration_flipbook_sift_orb_output_cathedral_images/` (`aligned_000.jpg` .. `aligned_069.jpg`)
  - `homography_registration_flipbook_sift_orb_output_cathedral.gif`
- **Observed Results**: Synthetic sequence MAE reduced from `24.95` to `11.58` (`53.6%` improvement).

---

### 13. Multi-Detector Feature Matching Benchmark & Flip-Book Animation (SIFT, ORB, GFTT+ORB)
- **File**: `multi_detector_feature_matching_flipbook/multi_detector_feature_matching_flipbook.py` *(consolidated from `EX8.py` and `new/EX8.py`)*
- **CV Approach**: Automated Python pipeline comparing **SIFT** (with FLANN KDTree), **ORB** (BFMatcher Hamming), and **GFTT+ORB** (Harris corners via `cv2.GFTTDetector_create` + ORB binary descriptors) for pairwise RANSAC homography registration and alpha-blended flip-book generation (GIF + MP4).
- **End-to-End Workflow**:
  1. Loads `≥ 3` real images from `multi_detector_feature_matching_flipbook_input/` if present; otherwise generates a 10-frame (`480 × 640`) sunrise-to-sunset landscape sequence (`dawn → noon → dusk`) with static houses, trees, hills, and road keypoints.
  2. Benchmarks all 3 detectors across all 9 consecutive frame pairs (`RATIO_THRESH=0.75`, `MIN_MATCH_COUNT=10`, `RANSAC_THRESH=5.0`), saving green-inlier/red-outlier match panels (`27` JPGs).
  3. Generates keypoint comparison grid, best-detector 3-panel registration visualization, and 4-panel performance charts (good matches, RANSAC inliers, inlier ratio, runtime in ms).
  4. Builds an alpha-blended flip-book (`BLEND_STEPS=5` transition frames per pair = 55 total frames) and exports GIF, MP4 (`mp4v`, `10 fps`), and contact sheet PNG.
- **Input Path**:
  - `multi_detector_feature_matching_flipbook_input/` *(optional `.jpg`/`.png` sequence; synthetic sunrise-to-sunset generator used when empty)*
- **Output Paths** (inside `multi_detector_feature_matching_flipbook_output/`):
  - `multi_detector_feature_matching_flipbook_output_input_sequence.png`
  - `multi_detector_feature_matching_flipbook_output_keypoints_comparison.png`
  - `multi_detector_feature_matching_flipbook_output_matches_{SIFT|ORB|GFTT}_pair00..08.jpg`
  - `multi_detector_feature_matching_flipbook_output_registration_panel.png`
  - `multi_detector_feature_matching_flipbook_output_performance_charts.png`
  - `multi_detector_feature_matching_flipbook_output_animation.gif`
  - `multi_detector_feature_matching_flipbook_output_animation.mp4`
  - `multi_detector_feature_matching_flipbook_output_contact_sheet.png`

---

### 14. Fashion-MNIST Clothing Classification — Custom Deep CNN
- **File**: `fashion_mnist_cnn_classification/fashion_mnist_cnn_classification.ipynb` *(originally `11.ipynb`)*
- **CV Approach**: Supervised multi-class image classification on **Fashion-MNIST** (10 clothing classes, `28 × 28` grayscale) using a custom regularised CNN in TensorFlow/Keras (`324,842` parameters).
- **End-to-End Workflow**:
  1. Auto-downloads Fashion-MNIST (`60,000` train / `10,000` test) via `keras.datasets.fashion_mnist.load_data()` and performs EDA (sample grid, class prototypes, class balance chart).
  2. Normalizes pixels to `[0, 1]`, reshapes to `(28, 28, 1)`, and builds a `tf.data` training pipeline with on-the-fly `RandomFlip('horizontal')`, `RandomRotation(10/360)`, `RandomTranslation(0.10)`, and `RandomZoom(0.10)`.
  3. Defines `FashionCNN`: 3 double-`Conv2D(32/64/128)` + `BatchNormalization` + `ReLU` + `Dropout(0.25)` blocks (first two with `MaxPooling2D(2)`) → `GlobalAveragePooling2D` → `Dense(256)` + `BN` + `ReLU` + `Dropout(0.50)` → `Dense(10, softmax)` with `L2(1e-4)` weight decay.
  4. Compiles with `Adam` + `CosineDecay(lr_init=1e-3)` and trains for up to `30` epochs (`batch_size=128`) with `EarlyStopping(patience=7)`, `ModelCheckpoint`, and `CSVLogger`.
  5. Evaluates test accuracy/loss, confusion matrices (counts & normalized recall), per-class accuracy, confidence histograms, Conv2D feature map visualizations, and top-10 confused class pairs.
- **Input Path**: Auto-downloaded at runtime via `tf.keras.datasets.fashion_mnist.load_data()`.
- **Output Paths** (inside `fashion_mnist_cnn_classification_output/`):
  - `fashion_mnist_cnn_classification_output_model.keras`
  - `fashion_mnist_cnn_classification_output_training_log.csv`
- **Observed Results**:
  - Best validation/test accuracy: `92.43%` (`Test Loss: 0.2540`, achieved at epoch `25`)
  - Easiest class: `Bag` (`99.5%`), Hardest class: `Shirt` (`74.8%`, primarily confused with `T-shirt/top` and `Coat`).

---

## Deduplication & Path Standardization Notes
- Consolidated duplicate `EX7.py` / `new/EX7.py` and `EX8.py` / `new/EX8.py` into single portable scripts using `Path(__file__).resolve().parent` (replacing prior hardcoded Windows and `/Users/akash/Desktop/new` paths).
- Deduplicated the two identical `NEU-DET` directories into `shared_neu_det_surface_defect_dataset/` and removed stale Windows `labels.cache` files in `industrial_defect_detection_yolov8_output_yolo_dataset/` so Ultralytics regenerates valid local caches automatically.
- Copied lightweight shared sample images (`landmark1.jpeg`, `landmark2.jpeg`) into each approach's `_input/` directory so every implementation folder is self-contained.
