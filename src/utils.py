# # banking_nlp/src/utils.py
# import yaml
# from pathlib import Path
# import logging

# CONFIG_PATH = Path(__file__).parent.parent / "configs/config.yaml"

# def load_config():
#     with open(CONFIG_PATH) as f:
#         return yaml.safe_load(f)

# def setup_logging():
#     logging.basicConfig(
#         level=logging.INFO,
#         format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
#     )
#     return logging.getLogger(__name__)

# logger = setup_logging()
# config = load_config()



# src/utils.py
import logging
import yaml
from pathlib import Path

# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)

# Load config
config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
try:
    with open(config_path) as f:
        config = yaml.safe_load(f)
except Exception as e:
    logger.error(f"Failed to load config: {e}")
    config = {
        "api": {"host": "0.0.0.0", "port": 8000},
        "pipeline": {"max_workers": 2}
    }