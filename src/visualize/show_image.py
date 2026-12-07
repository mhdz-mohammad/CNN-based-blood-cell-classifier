from PIL import Image
import data.dataset as dataset
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from typing import (
List, Sequence, Tuple, Optional, Any
)

def show_random_image(split_dir: str|Path,
                      class_name: Sequence[str] = dataset.DEFAULT_CLASS_NAMES,
                      sample_per_class: int = 2,
                      seed: int = 42,
                      save_path: Optional[str|Path] = None,
                      save_name: str | Path = 'random_image'
                      ):
    """
     This method will choose random images from each class specified in
     class_name and shows them.

    :param split_dir: for example TRAIN or TEST
    :param class_name: actual class name
    :param sample_per_class: number of images per class
    :param seed: seed for random generator, helps reproducibility
    :return: None
    """

    rng = np.random.default_rng(seed)
    root_dir = Path(split_dir)

    if not root_dir.exists() or (not root_dir.is_dir()):
        raise FileNotFoundError()

    n_rows = len(class_name)
    n_cols = sample_per_class

    fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(n_cols * 3, n_rows * 3))

    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, class_name in enumerate(class_name):
        class_dir = root_dir / class_name
        image_files = dataset.list_image_files(class_dir)

        if len(image_files) == 0:
            for col_idx in range(n_cols):
                axes[row_idx, col_idx].axis('off')
            continue

        chosen_image = rng.choice(image_files, sample_per_class, replace=False)

        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx]

            if len(chosen_image) <= col_idx:
                ax.axis('off')
                continue

            image_path = chosen_image[col_idx]

            with Image.open(image_path) as img:
                ax.imshow(img)

            ax.set_title(f'{class_name}:\n{img.size}')
            ax.axis('off')

    plt.suptitle(f'random images from {split_dir}')
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_name = Path(save_name)
        save_path.mkdir(parents=True, exist_ok=True)

        plt.savefig(str(save_path / save_name))

    plt.show()


