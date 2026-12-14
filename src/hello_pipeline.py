from pathlib import Path
import yaml


def load_config(config_path: str = "configs/pipeline.yaml") -> dict:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    cfg = load_config()
    print("Perception data curation repo initialized.")
    print(f"Loaded config: {cfg}")


if __name__ == "__main__":
    main()