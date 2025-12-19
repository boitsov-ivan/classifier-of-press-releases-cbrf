import os

import hydra
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from classifier_of_press_releases_cbrf.modules.parser import edit, parse_data


@hydra.main(version_base=None, config_path="../../config", config_name="config")
def main(config: DictConfig) -> None:
    output_dir = config["data_load"]["data_path"]
    os.makedirs(output_dir, exist_ok=True)

    print("Parsing data from cbr.ru...")
    data = parse_data()

    print("Cleaning data from cbr.ru...")
    prepared_data = edit(data, "text")

    print("Saving data from cbr.ru...")
    train_df, test_df = train_test_split(
        prepared_data, test_size=0.2, random_state=42, stratify=prepared_data["target"]
    )

    train_path = os.path.join(output_dir, "classifier_of_press_releases_cbrf_train.csv")
    test_path = os.path.join(output_dir, "classifier_of_press_releases_cbrf_test.csv")

    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    print(f"Training and testing data saved to: {output_dir}")


if __name__ == "__main__":
    main()
