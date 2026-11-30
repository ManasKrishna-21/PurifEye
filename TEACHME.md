# TEACHME: The Technical & Deep Learning Guide to PurifEye

This guide is a comprehensive educational resource for understanding the real-world environmental challenges, software engineering best practices, deep learning architectures, and visual entity relationships implemented across the **PurifEye** platform.

It is written so that an instructor can read it and explain it directly to students. Each major topic includes some of these:

* 🗣️ **Say it simply:** a plain-language explanation you can read aloud.
* 🧑‍🏫 **Instructor note:** a teaching tip or analogy.
* ❓ **Ask the class:** a question to start discussion.

> 🧑‍🏫 **Instructor note:** Analogies are only teaching aids. The technical text, tables, formulas and diagrams carry the precise details.

---

## 📑 Table of Contents

1. [The Real-World Problem: River Plastic & Oceanic Discharge](#1-the-real-world-problem-river-plastic--oceanic-discharge)
2. [How It Works](#2-how-it-works)
3. [System Entity-Relationship (ER) Diagram](#3-system-entity-relationship-er-diagram)
4. [Environment Setup & Execution Guide](#4-environment-setup--execution-guide)
5. [Technical DO's and DON'Ts](#5-technical-dos-and-donts)
6. [Visual System Diagrams](#6-visual-system-diagrams)
7. [Deep Learning Models & Computer Vision Techniques](#7-deep-learning-models--computer-vision-techniques)
8. [Self-Assessment & Conceptual Review](#8-self-assessment--conceptual-review)

---

## 1. The Real-World Problem: River Plastic & Oceanic Discharge

> 🗣️ **Say it simply:** A lot of ocean plastic travels there through rivers. If we can spot plastic bottles while they are still in a river, there is a chance to stop them before they break into tiny pieces in the sea.

### 1.1 The Source of Ocean Plastics

Scientific research indicates that **over 80% of marine plastic waste enters the oceans through approximately 1,000 major rivers worldwide**. Rivers serve as municipal and industrial drainage channels, washing mismanaged consumer plastic from high-density urban areas directly into open seas.

Once polyethylene terephthalate (PET) bottles enter open ocean gyres (large, circular ocean current systems), three things happen:

* **Solar UV Photo-Oxidation:** Intense ultraviolet light breaks polymer bonds, causing the plastic to become brittle.
  * *In simple words:* Sunlight weakens the plastic until it cracks easily.
* **Mechanical Wave Kinetics:** Wave action continuously pulverizes brittle plastic into microscopic fragments (<5 mm).
  * *In simple words:* Waves keep breaking the weak plastic into smaller and smaller pieces.
* **Bio-Accumulation:** Microplastics enter the marine trophic web, absorbing hydrophobic toxins (e.g., PCBs, DDT) and eventually entering the human food supply.
  * *In simple words:* Tiny pieces pick up harmful chemicals, sea life takes them in, and they can reach our food.

**The Solution:** Interception at the river transect (a line or cross-section across the river where we observe). Removing one intact plastic bottle from a river prevents thousands of microscopic fragments from contaminating ocean ecosystems.

> ❓ **Ask the class:** Which is easier to collect: one whole bottle, or thousands of tiny pieces of it? Why?

---

### 1.2 Hydrodynamic & Computer Vision Challenges

Detecting floating plastic bottles in freshwater waterways presents severe computer vision obstacles that standard benchmark datasets (such as COCO or Pascal VOC) never encounter.

> 🗣️ **Say it simply:** Finding a bottle on a desk is easy. Finding a small, clear bottle in moving, shiny, muddy water is much harder.

```mermaid
flowchart TD
    A["Raw River Camera Feed"] --> B["Water Surface Glint & Sun Reflection"]
    A --> C["Turbidity & Muddy Sediment Shifts"]
    A --> D["Partial Submersion & Clear Plastic Refraction"]
    A --> E["Bio-Fouling, Foam Rafts & Debris Mats"]
    A --> F["Extreme Scale Variance (97% Small Distant Objects)"]
    
    B --> G["False Positives on White Glare Waves"]
    C --> G
    D --> H["Low Contrast Edge Disappearance"]
    E --> H
    F --> I["Sub-pixel Blur when Downsampled to 512x512"]
    
    G --> J["PurifEye Robust Invariance & Tiling Engine"]
    H --> J
    I --> J
```

**How to read this diagram:** Start at the top with the camera feed. The second row shows what makes the scene difficult. The third row shows the resulting detection problems. All of them lead to what PurifEye's invariance and tiling engine is designed to handle.

1. **Specular Glint & Water Reflections:** Direct vertical sunlight produces intense white glare spots that mimic clear or translucent bottle contours.
   * *In simple words:* A bright spot on the water can look like a bottle.
2. **Variable Water Turbidity:** Water color ranges from translucent mountain streams to dense silt-heavy volcanic brown (e.g., in Java and Indonesia) and algae green. Detectors cannot rely on static background colors.
   * *In simple words:* The background color changes from river to river, so the model cannot expect one color.
3. **Refractive Index Matching:** Clean PET plastic has a refractive index ($n \approx 1.57$) close to water ($n \approx 1.33$). Once a bottle fills with water and submerges, its boundaries become nearly invisible.
   * *In simple words:* A clear bottle full of water can almost disappear into the river.
4. **Extreme Small Object Dominance:** Data audits on the 5,592-image river dataset reveal that **96.99% of annotated bottles are smaller than $32 \times 32$ pixels or occupy less than 1% of the frame**. A naive downscaling of a 4K camera frame ($3840 \times 2160$) down to $512 \times 512$ collapses a 15-pixel distant bottle into a fraction of a single pixel, making standard detectors fail completely.
   * *In simple words:* Most bottles look tiny in the picture. Shrinking the picture makes them even harder to see.

> ❓ **Ask the class:** What happens to a very small word in a photo when you shrink the photo?

---

## 2. How It Works

> 🗣️ **Say it simply:** PurifEye looks at a river picture or video, finds the bottles, follows each one as it moves, and counts it when it crosses a counting line.

### 2.1 The Journey from Camera to Count

| Step | What happens | Simple explanation |
|---|---|---|
| **1. Capture** | An image or a video/camera frame is taken in as input. | The system gets a picture to look at. |
| **2. Tiling (high-resolution images)** | The frame is split into a $3 \times 3$ grid of overlapping tiles, each $640 \times 640$ px with 20% overlap. | Look at smaller sections so tiny bottles are not lost. |
| **3. Detection** | A model, such as YOLOv8 Nano, predicts bounding boxes. The AutoML TFLite model is the baseline for comparison. | The model draws boxes where it thinks bottles are. |
| **4. Remap & Merge** | Tile coordinates are converted back to full-frame coordinates. Class-aware NMS and fragment stitching combine duplicate or split detections. | Put the pieces back together and clean up repeated boxes. |
| **5. Tracking (video)** | A Centroid & IoU tracker matches detections with existing tracks or creates new ones. | Give each bottle an ID and follow it. |
| **6. Transect Counting** | A tracked bottle is counted when it crosses the virtual transect line and has not been counted before. | Each tracked bottle is counted at the line, not in every frame. |
| **7. Display** | Boxes, bottle IDs and the counter are drawn and streamed to the web dashboard. | The user sees the results. |

> 🧑‍🏫 **Instructor note:** This table is the big picture. Tiling applies to high-resolution processing, while tracking and counting apply to moving video. Sections 6 and 7 explain each part in detail.

### 2.2 A Classroom Analogy

Imagine a student standing on a bridge and counting floating bottles:

1. The student **looks** at the river (capture).
2. For faraway objects, the student **checks one section at a time** (tiling).
3. The student **points** at each bottle (detection).
4. If one bottle was noticed in two neighboring sections, the student **treats it as one** (merging).
5. The student **remembers** which bottle is which (tracking).
6. The student **adds one** when a new bottle passes an imaginary line (transect counting).

> ❓ **Ask the class:** If the student counted every bottle each time they blinked, what would happen to the total?

---

## 3. System Entity-Relationship (ER) Diagram

This diagram represents the data domain entities, their attributes, and their relational mappings from raw capture to model evaluation.

> 🗣️ **Say it simply:** An ER diagram is a map of the information in a system. It shows **what** we keep track of and **how** those things are connected.

```mermaid
erDiagram
    RIVER_SESSION ||--o{ RAW_IMAGE : captures
    RAW_IMAGE ||--o{ ANNOTATION_BOX : contains
    RAW_IMAGE ||--o{ IMAGE_TILE : sliced_into
    IMAGE_TILE ||--o{ TILE_DETECTION : detects
    TILE_DETECTION }o--|| ANNOTATION_BOX : maps_to
    RAW_IMAGE ||--o{ PREDICTION : infers
    PREDICTION ||--o{ TRACKED_OBJECT : associates
    MODEL_VARIANT ||--o{ EVALUATION_RUN : evaluated_in
    EVALUATION_RUN ||--o{ METRIC_RESULT : outputs
    MODEL_VARIANT ||--o{ EXPORT_ARTIFACT : exports

    RIVER_SESSION {
        string session_id PK
        string country
        string river_name
        datetime recorded_at
    }

    RAW_IMAGE {
        string image_id PK
        string session_id FK
        string file_path
        int width
        int height
        string split_assignment
    }

    ANNOTATION_BOX {
        int box_id PK
        string image_id FK
        string class_name
        float xmin
        float ymin
        float xmax
        float ymax
        boolean is_small
    }

    IMAGE_TILE {
        string tile_id PK
        string image_id FK
        int tile_x
        int tile_y
        int tile_w
        int tile_h
    }

    PREDICTION {
        int pred_id PK
        string image_id FK
        float conf_score
        float bbox_coords
        string model_source
    }

    TRACKED_OBJECT {
        int track_id PK
        int first_frame
        int last_frame
        float current_centroid
        boolean transect_counted
    }

    MODEL_VARIANT {
        string model_id PK
        string architecture
        string weights_file
        int input_resolution
    }

    METRIC_RESULT {
        string metric_id PK
        float precision
        float recall
        float map50
        float map50_95
        float latency_ms
    }
```

### 3.1 How to Read the Symbols

| Symbol / Term | Meaning |
|---|---|
| **Entity** (a box) | A thing we store information about, such as an image |
| **Attribute** (a line inside a box) | One detail about that thing, such as its width |
| **PK** (Primary Key) | The unique ID of a record |
| **FK** (Foreign Key) | An ID that points to a record in another entity |
| `\|\|--o{` | Exactly one on the left, zero or many on the right |
| `}o--\|\|` | Zero or many on the left, exactly one on the right |

### 3.2 The Relationships in Plain English

| Relationship | Read it as |
|---|---|
| `RIVER_SESSION` → `RAW_IMAGE` | One river session captures zero or many images. |
| `RAW_IMAGE` → `ANNOTATION_BOX` | One image contains zero or many labelled boxes. |
| `RAW_IMAGE` → `IMAGE_TILE` | One image can be sliced into zero or many tiles. |
| `IMAGE_TILE` → `TILE_DETECTION` | One tile can have zero or many detections. |
| `TILE_DETECTION` → `ANNOTATION_BOX` | Many tile detections can map to one annotation box. As drawn, each detection maps to exactly one. |
| `RAW_IMAGE` → `PREDICTION` | One image can have zero or many predictions. |
| `PREDICTION` → `TRACKED_OBJECT` | As drawn, one prediction associates with zero or many tracked objects. |
| `MODEL_VARIANT` → `EVALUATION_RUN` | One model variant can be evaluated in zero or many runs. |
| `EVALUATION_RUN` → `METRIC_RESULT` | One run can output zero or many metric results. |
| `MODEL_VARIANT` → `EXPORT_ARTIFACT` | One model variant can export zero or many files (artifacts). |

> 🧑‍🏫 **Instructor note:** Teach it as two stories. The **data story** runs from river session to tracked object. The **model story** runs from model variant to evaluation runs, metrics and exports. `TILE_DETECTION`, `EVALUATION_RUN` and `EXPORT_ARTIFACT` appear without listed attributes.

> ❓ **Ask the class:** Which attribute tells us which river session an image came from?

---

## 4. Environment Setup & Execution Guide

PurifEye is strictly engineered to run on **standard consumer CPUs without requiring an expensive GPU**.

> 🗣️ **Say it simply:** You do not need a costly graphics card to run this project.

### 4.1 Tooling & Requirements

| Requirement | Details |
|---|---|
| **Operating System** | Windows 10/11, Ubuntu 20.04+, or macOS |
| **CPU** | Any modern x86_64 or ARM64 processor (Intel Core i5/i7/i9, AMD Ryzen, Apple Silicon) |
| **Python Runtime** | Python 3.12 standalone managed via [`uv`](https://docs.astral.sh/uv/) |
| **Memory** | Minimum 8 GB RAM (16 GB recommended for 3x3 tiled batch processing) |

> 🧑‍🏫 **Instructor note:** `uv` is a tool that manages Python, the project environment and the dependencies.

---

### 4.2 Step-by-Step Installation

| Step | Purpose |
|---|---|
| 1 | Install `uv`. Use only the command for your operating system. |
| 2 | Download (clone) the project and enter its folder. |
| 3 | Set up the environment with the pinned (fixed-version) dependencies. |
| 4 | Run the tests to check the setup. |

```powershell
# 1. Install uv (if not already installed)
# On Windows:
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# On Linux / macOS:
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone the repository and navigate into the root directory
git clone https://github.com/ManasKrishna-21/PurifEye.git
cd PurifEye

# 3. Synchronize environment and install pinned dependencies
uv sync

# 4. Verify test suite (11 unit tests covering conversion, tiling, and metrics)
uv run pytest tests/ -v
```

---

### 4.3 Running the System

#### A. Launch the Interactive Web Dashboard

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser. The dashboard provides:

| Dashboard section | What it provides | How to introduce it |
|---|---|---|
| **Live Detect** | Real-time webcam/stream detection and bottle counting | "Watch it work live." |
| **Image Analyzer** | Single-image inference with tiling options | "Test one picture." |
| **Model Lab** | Side-by-side comparison of YOLOv8 Nano vs. AutoML TFLite | "Compare the two models." |
| **Evaluation** | Standardized test metrics and PR curves | "Measure how well they perform." |
| **Dataset Explorer** | Geographic distribution and contact sheets | "See where the data comes from and preview it." |
| **Edge Benchmarks** | Export matrix across runtimes | "Compare exported versions across runtimes." |

#### B. Run the Automated Resumable Pipeline

**Resumable** means an interrupted run is designed to be continued.

```powershell
# Quick 2-minute smoke verification run:
uv run python pipeline.py --smoke

# Full production training and evaluation run:
uv run python pipeline.py
```

> 🧑‍🏫 **Instructor note:** A **smoke run** is a quick check that things work. Its numbers are not full production benchmarks. In class, start with the smoke run.

---

## 5. Technical DO's and DON'Ts

Following strict engineering rules ensures reproducible research, code hygiene, and deployment reliability.

> 🗣️ **Say it simply:** These rules help others repeat our work, keep the project clean, and help it run reliably.

| Category | ✅ DO | ❌ DON'T |
|---|---|---|
| **Package Tooling** | Use `uv sync`, `uv run`, `uv add`. All dependencies are locked in `uv.lock`. | Never use raw `pip install` or activate external global Python environments. |
| **Data Partitioning** | Group images by **river session/scene ID** into train, validation, and frozen test splits. | Never randomly shuffle images across splits! Same-scene images taken seconds apart cause severe spatial and temporal data leakage. |
| **Data Augmentation** | Apply river-appropriate augmentations: water turbidity color jitter, solar glint glare patches, and mild rotation ($\pm 15^\circ$). | Never apply vertical flips (`flipud`)! River water flows horizontally and bottles float on top of water—vertical flipping violates fluid gravity physics. |
| **High-Resolution Processing** | Use **$3 \times 3$ overlapped tiling** ($640 \times 640$ px with 20% stride overlap) and remap coordinates back to the full frame. | Never downsample $4\text{K}$ images directly to $512 \times 512$ for distant bottle detection. This destroys 97% of small objects. |
| **Concurrency & Streaming** | Use standard Python `threading.Thread` and single-slot `queue.Queue` with stale-frame dropping for live video. | Never use `async/await` for CPU compute-bound vision loops, and never use unbounded queues that cause live video lag. |
| **TFLite Windows CPU** | Use `OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES` when initializing TFLite models. | Do not initialize standard XNNPACK delegates blindly on Windows CPU builds where multi-thread allocation can trigger runtime exceptions. |
| **Metrics Reporting** | Always report test split name, confidence threshold, IoU threshold, and exact hardware configuration alongside metrics. | Never fabricate metrics or present smoke-test subset numbers as full production benchmarks. |
| **Design System** | Use the strict **Ocean Blue & Deep Blue Design Tokens** (Canvas: `#060E1F`, Cards: `#0A1836`, Accent: `#38BDF8`, Primary: `#0284C7`). | Never introduce random green, orange, or olive color schemes into plots or web dashboard components. |

### 5.1 Key Ideas in Plain Words

* **Data leakage:** The test accidentally contains information very similar to the training data. It is like giving students the exam questions during practice.
* **Frozen test split:** A set of test data that stays unchanged.
* **Data augmentation:** Making realistic variations of training images so the model sees more conditions.
* **Stale frame:** An old video frame that is no longer worth processing.
* **Compute-bound:** Work whose speed is limited mainly by the processor's calculations.

> ❓ **Ask the class:** Why would a score be misleading if the test images were taken seconds after the training images?

---

## 6. Visual System Diagrams

The ER diagram is in [Section 3](#3-system-entity-relationship-er-diagram). This section shows how live video and tiling operate.

### 6.1 Multi-Threaded Real-Time Video Execution Sequence

The live pipeline eliminates camera lag by decoupling video ingestion from CPU inference using dedicated threads and single-slot queues.

> 🗣️ **Say it simply:** Different workers handle different jobs. If the model is busy, an old waiting picture is replaced with the newest one.

```mermaid
sequenceDiagram
    autonumber
    actor User as Video Feed / Camera
    participant CT as Capture Thread
    participant Q1 as Raw Frame Queue (Slot=1)
    participant IT as Inference Thread (YOLO / TFLite)
    participant Q2 as Detections Queue (Slot=1)
    participant RT as Render Thread
    actor UI as Web Dashboard Streamer

    User->>CT: Hardware Camera Frame Arrives
    alt Queue is Full (Older frame unconsumed)
        CT->>Q1: Drop Old Frame & Overwrite with Newest Frame
    else Queue has Space
        CT->>Q1: Put New Frame
    end

    Q1->>IT: Fetch Latest Frame
    IT->>IT: Preprocess (Resize / Normalize)
    IT->>IT: Run Neural Forward Pass (CPU AVX-512)
    IT->>IT: NMS & Centroid Tracking
    IT->>Q2: Put Detected Bounding Boxes & Telemetry

    Q2->>RT: Fetch Bounding Boxes
    RT->>RT: Draw Sky Blue Reticles (#65A7D3)
    RT->>RT: Draw Active Bottle IDs & Transect Counter
    RT->>UI: Emit JPEG Multipart Stream Frame
```

| Worker | Job |
|---|---|
| **Capture Thread** | Receives camera frames |
| **Inference Thread** | Runs the model, NMS and tracking |
| **Render Thread** | Draws results and sends frames to the dashboard |

> 🧑‍🏫 **Instructor note:** Picture a tray that holds only one paper. When newer work arrives before the old paper is picked up, the old one is replaced.

---

### 6.2 Tiling and Coordinate Projection Flow

> 🗣️ **Say it simply:** Search the smaller sections, then work out where each found bottle sits in the original picture.

```mermaid
flowchart LR
    A["Original High-Res Frame<br/>(e.g., 3840 x 2160)"] --> B["Compute 3x3 Grid with<br/>20% Overlap Strides"]
    B --> C1["Tile [0,0] (640x640)"]
    B --> C2["Tile [0,1] (640x640)"]
    B --> C3["Tile [...] (640x640)"]
    
    C1 --> D["Batch Forward Pass<br/>(YOLOv8 Nano)"]
    C2 --> D
    C3 --> D
    
    D --> E["Local Predictions:<br/>(x_local, y_local, w, h)"]
    E --> F["Global Projection:<br/>x_global = x_local + x_offset<br/>y_global = y_local + y_offset"]
    F --> G["Class-Aware Soft-NMS<br/>& Fragment Stitching"]
    G --> H["Unified Detections on Full Image"]
```

* **Local coordinates** give a position inside one tile.
* **Global coordinates** give a position in the full image.
* **Offset** is how far the tile begins from the full image's top-left corner.

---

## 7. Deep Learning Models & Computer Vision Techniques

### 7.1 Object Detection Foundations

Unlike **Image Classification** (which outputs a single categorical tag for an entire photo) or **Semantic Segmentation** (which classifies every single pixel), **Object Detection** locates specific items within a scene by regressing bounding box coordinates and calculating class probabilities:

| Task | Question it answers |
|---|---|
| Image Classification | "What is in this photo?" (one tag) |
| Semantic Segmentation | "What class is each pixel?" |
| Object Detection | "What items are here, and where are they?" |

$$\text{Detection Output} = \Big[ x_{\text{center}},\, y_{\text{center}},\, \text{width},\, \text{height},\, \text{confidence},\, \text{class\_id} \Big]$$

* **Confidence Score ($c \in [0.0, 1.0]$):** The probability that the bounding box contains a target object combined with how accurately the box fits the object.
* **Intersection over Union (IoU):** The ratio of the area of overlap between predicted box $A$ and ground truth box $B$ divided by the area of their union:

$$\text{IoU}(A, B) = \frac{\text{Area}(A \cap B)}{\text{Area}(A \cup B)} = \frac{\text{Area}(A \cap B)}{\text{Area}(A) + \text{Area}(B) - \text{Area}(A \cap B)}$$

> 🗣️ **Say it simply:** IoU measures how well two boxes overlap. A value of 0 means no overlap, and 1 means a perfect match.

> 🧑‍🏫 **Board example:** Two boxes each have an area of 100 and share an area of 50. IoU = 50 / (100 + 100 − 50) = 50 / 150 ≈ 0.33.

---

### 7.2 YOLOv8 Nano Architecture

PurifEye utilizes **YOLOv8 Nano (`yolov8n.pt`)**, an anchor-free single-stage detector engineered for real-time edge speed.

> 🗣️ **Say it simply:** Think of three parts. The **backbone** extracts visual features, the **neck** combines them, and the **head** makes predictions.

```mermaid
flowchart TD
    subgraph Backbone["Backbone: CSPDarknet"]
        I["Input Image (640x640x3)"] --> C1["Conv P1 (320x320)"]
        C1 --> C2["Conv P2 (160x160)"]
        C2 --> C2F1["C2f Module"]
        C2F1 --> C3["Conv P3 (80x80)"]
        C3 --> C2F2["C2f Module"]
        C2F2 --> C4["Conv P4 (40x40)"]
        C4 --> C2F3["C2f Module"]
        C4 --> C5["Conv P5 (20x20)"]
        C5 --> SPPF["SPPF (Spatial Pyramid Pooling Fast)"]
    end

    subgraph Neck["Neck: Path Aggregation Network (PAN-FPN)"]
        SPPF --> N1["Top-Down Upsampling"]
        C2F3 --> N2["Lateral Concat"]
        N1 --> N2
        N2 --> N3["Bottom-Up Path Aggregation"]
    end

    subgraph Head["Decoupled Anchor-Free Detection Head"]
        N3 --> H1["Regression Branch (Bounding Box Coordinates)"]
        N3 --> H2["Classification Branch (Plastic Bottle Score)"]
    end
```

#### Key Architecture Components

1. **CSPDarknet Backbone with C2f Modules:** The Cross Stage Partial structure splits feature maps into two pathways, processing one through bottleneck residual blocks while skipping the other. This maximizes gradient flow, prevents vanishing gradients, and slashes redundant parameter counts.
   * *In simple words:* One path does extra processing, the other takes a shortcut. This helps the network learn efficiently.
2. **SPPF (Spatial Pyramid Pooling Fast):** Pools multi-scale receptive fields ($5\times5$, $9\times9$, $13\times13$) serially with minimal computational overhead, aggregating spatial context for large river foam patches.
   * *In simple words:* It looks at both smaller and wider surroundings.
3. **Decoupled Head:** Rather than forcing one convolution layer to predict class and box coordinates simultaneously, YOLOv8 decouples classification and bounding box regression into separate paths, accelerating convergence.
   * *In simple words:* One branch asks "What is it?" and the other asks "Where is it?"
4. **Anchor-Free Detection:** Earlier models (YOLOv3/v4/v7) required manually tuned "anchor box" dimensions. YOLOv8 predicts distances directly from cell centers, eliminating anchor tuning and improving small-object generalization.
   * *In simple words:* It does not depend on preset box shapes.

#### Loss Functions

> 🗣️ **Say it simply:** A loss is a measure of the model's mistakes. Training tries to make it smaller.

YOLOv8 optimizes three loss functions simultaneously:

* **Complete IoU Loss ($\mathcal{L}_{\text{CIoU}}$):** Penalizes overlap, distance between bounding box centers, and aspect ratio discrepancies:

$$\mathcal{L}_{\text{CIoU}} = 1 - \text{IoU} + \frac{\rho^2(b, b^{gt})}{c^2} + \alpha v$$

| Part of the formula | Meaning |
|---|---|
| $1 - \text{IoU}$ | Penalty for imperfect overlap |
| $\rho^2(b, b^{gt})$ | Squared distance between the predicted and true box centers |
| $c^2$ | Squared diagonal of the smallest box enclosing both boxes |
| $\alpha v$ | Weighted penalty for a difference in aspect ratio (shape) |

* **Distribution Focal Loss ($\mathcal{L}_{\text{DFL}}$):** Formulates box edge regression as a continuous probability distribution around ground-truth coordinates. *(Helps place box edges precisely.)*
* **Binary Cross-Entropy ($\mathcal{L}_{\text{BCE}}$):** Penalizes classification errors. *(Penalizes wrong class predictions.)*

---

### 7.3 Google AutoML MobileNet-SSD (Baseline)

The baseline model is an ultra-lightweight **MobileNet-SSD** compiled to TensorFlow Lite format (`.tflite`, ~2.8 MB).

> 🗣️ **Say it simply:** A baseline is the reference model that we compare against.

* **Depthwise Separable Convolutions:** Decomposes standard 2D convolution into:
  1. *Depthwise Convolution:* A single spatial filter applied per input channel.
  2. *Pointwise Convolution:* A $1 \times 1$ convolution combining channel outputs.

  This achieves a **$8\times$ to $9\times$ reduction in computational operations (FLOPs)** with minimal accuracy loss.
* **TFLite CPU Delegate Architecture:** On Windows, default XNNPACK delegates can trigger memory allocation conflicts. PurifEye integrates `OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES` to guarantee safe, deterministic 4-thread CPU execution.

> 🧑‍🏫 **Instructor note:** Explain it as two smaller jobs: first filter each channel separately, then mix the channels.

---

### 7.4 Overlapped Tiling Mathematics & Fragment Stitching

When high-resolution images are processed:

1. An image of dimensions $(W, H)$ is subdivided into overlapping tiles of size $(T_w, T_h)$ with overlap ratio $\sigma = 0.20$ (20% overlap).
2. The stride step between adjacent tiles is:

$$S_x = T_w \times (1 - \sigma), \quad S_y = T_h \times (1 - \sigma)$$

3. Any box detected on tile $(i, j)$ with local coordinates $(x_{\text{local}}, y_{\text{local}})$ is reprojected into global coordinates via:

$$x_{\text{global}} = x_{\text{local}} + i \cdot S_x, \quad y_{\text{global}} = y_{\text{local}} + j \cdot S_y$$

4. **Fragment Merging:** When a bottle lies across the boundary between two adjacent tiles, both tiles will detect a partial fragment. Standard NMS might drop one fragment or leave two overlapping small boxes. PurifEye's custom `class_aware_nms` tests candidate boxes across tile boundaries and merges overlapping fragments if their combined envelope matches an expected plastic bottle aspect ratio.

> 🧑‍🏫 **Board example:** With $T_w = 640$ and $\sigma = 0.20$, the stride is $640 \times 0.80 = 512$ px, so neighboring tiles share 128 px. A point at $x_{\text{local}} = 100$ in tile $i = 1$ has $x_{\text{global}} = 100 + 512 = 612$. Tile numbering starts at 0.

* **NMS (Non-Maximum Suppression):** A cleanup step that handles overlapping boxes for the same object.
* **Envelope:** One outer box that covers the fragments.

---

### 7.5 Persistent Transect Object Tracking

Counting every detection in every frame causes massive overcounting: a bottle floating across a 30 FPS stream for 5 seconds would be counted $30 \times 5 = 150$ times!

PurifEye implements a **Centroid & IoU Transect Tracker**. A **centroid** is the center point of a box.

```mermaid
flowchart TD
    F1["Frame N Detections"] --> D["Calculate Centroid Matrix & IoU with Existing Tracks"]
    D --> E{"Distance < Max Threshold & IoU > 0.3?"}
    E -->|Yes| F["Update Existing Track ID & Path History"]
    E -->|No| G["Initialize New Track ID (e.g., Bottle #42)"]
    F --> H{"Has Centroid Crossed Transect Virtual Counting Line?"}
    G --> H
    H -->|Yes & Not Counted| I["Increment Unique River Counter & Mark Track Counted"]
    H -->|No| J["Continue Tracking"]
```

* **State Tracking:** Each object is stored with its track identifier, current centroid $(c_x, c_y)$, bounding box, consecutive disappeared frames counter, and a boolean `transect_counted` flag.
* **Transect Line Crossing:** A virtual detection transect line is drawn perpendicular to river flow. Only when a tracked bottle's trajectory vector crosses this line does the persistent accumulator increment.

> ❓ **Ask the class:** What is the job of the `transect_counted` flag?
> *(Answer: It records that a track has been counted, so it is not counted again.)*

---

### 7.6 Evaluation Metrics Formulations

| Term | Meaning |
|---|---|
| **True Positive (TP)** | A correct detection of a bottle |
| **False Positive (FP)** | A detection that does not correctly match a bottle |
| **False Negative (FN)** | A real bottle that the model missed |

$$\text{Precision} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Positives (FP)}}$$

$$\text{Recall} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Negatives (FN)}}$$

$$\text{F1 Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

* **Precision:** "Of everything the model called a bottle, how much was right?"
* **Recall:** "Of all the real bottles, how many did the model find?"
* **F1 Score:** One number that balances precision and recall.

> 🧑‍🏫 **Board example (made-up numbers, not project results):** TP = 8, FP = 2, FN = 4. Precision = 8/10 = 0.80. Recall = 8/12 ≈ 0.67. F1 ≈ 0.73.

* **Average Precision (AP):** The area under the Precision-Recall curve:

$$\text{AP} = \int_{0}^{1} p(r) \, dr$$

* **mAP@50:** The Mean Average Precision evaluated at an IoU threshold of 0.50.
* **mAP@50-95:** The primary COCO metric—the average of 10 individual mAP evaluations computed from $\text{IoU} = 0.50$ to $\text{IoU} = 0.95$ in increments of 0.05.

---

## 8. Self-Assessment & Conceptual Review

Test your understanding of the technical principles behind PurifEye.

> 🧑‍🏫 **Instructor note:** Let students answer in their own words before opening each answer.

### Questions

1. **Why does splitting images randomly into train and test sets invalidate model evaluation on river datasets?**
   <details>
   <summary>Click to view answer</summary>
   River cameras often capture bursts of photographs seconds apart. Random splitting places virtually identical photographs of the exact same river patch, water ripple, and lighting into both train and test splits. The model merely memorizes the scene rather than learning generalizable plastic bottle features. Session-stratified splitting ensures test scenes are completely novel.
   </details>

2. **Why does a naive downscaling of river survey images to 512x512 cause poor recall?**
   <details>
   <summary>Click to view answer</summary>
   Over 96.9% of bottles in the dataset are small objects (&lt;32x32 pixels in original resolution). Downscaling a 4K frame to 512x512 reduces these small bottles to sub-pixel blur. Overlapped 640px tiling preserves full pixel resolution so the neural network can identify small bottle necks and caps.
   </details>

3. **Why must live webcam systems use single-slot queues that drop stale frames instead of standard FIFO queues?**
   <details>
   <summary>Click to view answer</summary>
   If the neural network inference takes 35 ms but the camera captures at 30 FPS (33.3 ms per frame), a standard FIFO queue will slowly accumulate unprocessed frames. Over several minutes, the video display will lag tens of seconds behind real life. A single-slot dropping queue guarantees the inference engine always processes the freshest frame available.
   </details>

4. **Why are vertical flips (`flipud`) forbidden during river data augmentation?**
   <details>
   <summary>Click to view answer</summary>
   In the real physical world, water flows beneath gravity; bottles float on the upper meniscus of water with sky or bank reflections above them. A vertical flip inverts water and sky, creating physically impossible training examples that confuse the feature extractor.
   </details>

---

## 🎯 Instructor Wrap-Up

Ask students to explain the project back in six words: **Capture → Tile → Detect → Merge → Track → Count.**

Remind them that tiling is for high-resolution processing, and tracking and counting are for video.
