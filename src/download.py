from datasets import load_dataset, load_from_disk
import logging
from pathlib import Path

def download_dataset(
    dataset_name: str,
    *args,
    split: str | None = None,
    save_path: str = "data/source"
):
    save_dir = Path(save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    folder_name = dataset_name.split("/")[-1]

    if args:
        folder_name += "_" + "_".join(map(str, args))

    dataset_path = save_dir / folder_name

    logging.info(f"Checking dataset path: {dataset_path}")

    if dataset_path.exists():
        logging.info(f"Dataset cache hit: {dataset_path}")
        dataset = load_from_disk(str(dataset_path))
        return dataset

    try:
        logging.info(f"Downloading dataset: {dataset_name}")
        dataset = load_dataset(
            dataset_name,
            *args,
            split=split,
            )

        logging.info(f"Saving dataset to: {dataset_path}")
        dataset.save_to_disk(str(dataset_path))

        dataset = dataset
        logging.info("Dataset downloaded successfully")

        return dataset
    
    except Exception as e:
            logging.error(f"Dataset download failed: {e}")
            raise