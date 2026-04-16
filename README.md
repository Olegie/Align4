# Align4s

**Align4s** is a lightweight desktop tool and embeddable Python package for fast 4-point perspective alignment.

It is built for one job: open an image, adjust visible corner handles, get a clean aligned result, save it immediately.

## Why Align4s

- Fast single-window workflow
- Visible draggable corner handles from the start
- Live preview while adjusting points
- AI-assisted auto-detection for rectangular content
- Clean PyQt5 desktop UI with minimal friction
- Reusable local Python API for integration into other projects

## Default Workflow

`Open Image -> adjust visible 4 handles -> save`

Use draggable corner handles instead of click-to-create points.

## Highlights

| Capability | Description |
|---|---|
| Live alignment preview | The result panel updates while the user drags corner handles. |
| AI-assisted detection | On image open, Align4s tries to place the initial points automatically using computer vision. |
| Safe fallback | If detection is uncertain, the app falls back to clean manual starting points instead of forcing a bad crop. |
| Reusable engine | The perspective transform logic is separated from the GUI and exposed as Python API. |
| Minimal dependencies | Only Python, PyQt5, OpenCV, and the standard library. |

## UI Widgets

The desktop interface is intentionally compact and practical.

| Widget | Purpose |
|---|---|
| `Open Image` | Load a source image into the workspace. |
| `Reset` | Return the corner handles to the detected or default starting positions. |
| `Refresh Preview` | Re-run the transform manually if needed. |
| `Save Result` | Export the aligned output as PNG or JPG. |
| `Source panel` | Shows the original image with the draggable 4-point overlay. |
| `Result panel` | Shows the transformed output preview. |
| `Status bar text` | Communicates detection state, preview state, and save status. |

## AI and Computer Vision

Align4s includes an **AI-assisted auto-detection layer** for rectangular regions such as:

- framed paintings
- documents
- screens
- covers
- plates
- boards

The detection module is designed to be practical rather than intrusive:

- it tries to place a useful starting quadrilateral automatically
- it avoids forcing obviously bad full-image selections
- it falls back to manual-friendly default points when confidence is low
- it keeps the user in control at all times

This makes the app suitable for quick correction workflows where computer vision helps, but manual precision still matters.

## Architecture

The project is split into reusable layers:

```text
Align4s/
|-- main.py
|-- requirements.txt
|-- README.md
`-- align4s/
    |-- __init__.py
    |-- api.py
    |-- core.py
    |-- geometry.py
    |-- io.py
    |-- image_view.py
    |-- vision/
    |   |-- __init__.py
    |   `-- frame_detection.py
    `-- window.py
```

| Module | Responsibility |
|---|---|
| `main.py` | GUI entry point |
| `align4s/window.py` | Main application window and interaction flow |
| `align4s/image_view.py` | Source image widget with draggable corner overlay |
| `align4s/core.py` | Perspective transform engine |
| `align4s/geometry.py` | Point ordering, validation, clamping, defaults |
| `align4s/io.py` | Image loading and saving |
| `align4s/api.py` | Public embeddable Python API |
| `align4s/vision/frame_detection.py` | AI-assisted computer vision detection for initial frame placement |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Desktop App

```bash
python main.py
```

## Python API

### Simple transform

```python
from align4s.api import align_image

result = align_image(
    "input.jpg",
    [(10, 10), (300, 20), (290, 400), (20, 390)],
)
```

### Reusable engine

```python
from align4s.api import Align4Engine

engine = Align4Engine()
engine.load_image("input.jpg")
points = engine.detect_points()
result = engine.transform(points)
engine.save_result("output.png")
```

### Detection only

```python
from align4s.api import detect_frame_points

points = detect_frame_points("input.jpg")
```

## Use Cases

Align4s is a good fit for:

- photo correction of paintings in frames
- document straightening
- tabletop capture cleanup
- manual crop correction with perspective fix
- preprocessing for archives, listings, catalogues, or datasets

## Design Goals

- professional and clean
- minimal visual noise
- fast to understand
- fast to operate
- easy to embed in other Python projects
- manual control first, automation second

## Notes

- The GUI does not own the transform logic.
- Point order is normalized automatically before perspective warp.
- The result preview and the Python API use the same core engine.
- Auto-detection is a helper, not a lock-in step.

## License

Open-source friendly project structure, ready to extend and adapt.
