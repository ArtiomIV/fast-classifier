"""fast-classifier: a frozen SigLIP 2 eye on ONNX Runtime + a judge you train on your examples.

from fast_classifier import Task
task = Task.open("my-task")
probs = task.classify(images, id="item-1")   # {"class": probability, ...}
task.confirm("item-1", "class")
if task.ready():
    task.improve()
"""

from .errors import (
    DatasetError,
    EyeError,
    FastClassifierError,
    ImageError,
    NotTrainedError,
    TaskError,
)
from .eye import (
    OFFICIAL_EYE,
    Eye,
    default_eye_dir,
    download,
    download_official,
    ensure_eye,
    install_from,
)
from .task import Example, Task

__version__ = "0.1.0"

__all__ = [
    "OFFICIAL_EYE",
    "DatasetError",
    "Example",
    "Eye",
    "EyeError",
    "FastClassifierError",
    "ImageError",
    "NotTrainedError",
    "Task",
    "TaskError",
    "__version__",
    "default_eye_dir",
    "download",
    "download_official",
    "ensure_eye",
    "install_from",
]
