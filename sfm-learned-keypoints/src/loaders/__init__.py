"""
Dataset loaders as one importable package (local use, e.g. from the SfM pipeline):

    sys.path.insert(0, ".../sfm-learned-keypoints/src")
    import loaders
    loaders.configure("local")          # "local" or "colab"; detected automatically if not called
    scene = loaders.load_scene("eth3d", "courtyard")

The loader files import each other by plain module name (prepared_data, loader_common, ...)
so that the Colab notebooks can write them into one folder. This package puts that folder
on sys.path and makes loaders.<module> the same module object as the plain import, so
settings changed through either name apply everywhere.
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepared_data                       # noqa: E402
import loader_common                       # noqa: E402
import loader_eth3d                        # noqa: E402
import loader_phototourism                 # noqa: E402
import loader_aachen                       # noqa: E402
import loader_squid                        # noqa: E402
import loader_c3vd                         # noqa: E402
import loader_mermaid                      # noqa: E402
import loader_scenes                       # noqa: E402

for _name in ("prepared_data", "loader_common", "loader_eth3d", "loader_phototourism",
              "loader_aachen", "loader_squid", "loader_c3vd", "loader_mermaid", "loader_scenes"):
    sys.modules[f"{__name__}.{_name}"] = sys.modules[_name]

from loader_common import set_data_root, set_raw_dir, data_root, status   # noqa: E402
from prepared_data import configure, settings, list_datasets, list_scenes, list_conditions, validate  # noqa: E402
from loader_scenes import LOADERS, SceneData, get_loader, load_scene             # noqa: E402

__all__ = ["configure", "settings", "set_data_root", "set_raw_dir", "data_root", "status",
           "list_datasets", "list_scenes", "list_conditions", "validate",
           "LOADERS", "SceneData", "get_loader", "load_scene"]
