import importlib
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root
load_dotenv()

# Project-wide constants
DATASET = os.getenv("DATASET").upper()
SPLIT = os.getenv("SPLIT").upper()
# Paths from .env
OUTPUT_PATH = os.getenv("OUTPUT_PATH", "./outputs")

# ============================================================
# Experiment registry
# ============================================================

EXPERIMENTS = {
    "naiverag": {
        "label": "Naive RAG",
        "rag_type": "naive_rag",
        "dataset": "SPIDER",
        "collections": {
            "SPIDER": {
                "DEV": "schema_collection3",
                "TEST": "schema_test_spider",
            }
        },
        "topk": 5,
        "uses_rag_fusion": False,
    },

    "docrag": {
        "label": "DocRAG",
        "rag_type": "doc_rag",
        "dataset": "SPIDER",
        "collections": {
            "SPIDER": {
                "DEV": "docrag_base_dev",
                "TEST": "docrag_base_test",
            }
        },
        "topk": 3,
        "uses_rag_fusion": False,
    },

    "docaug_desc": {
        "label": "DocAugmentation Description Only",
        "rag_type": "doc_augmentation",
        "dataset": "SPIDER",
        "collections": {
            "SPIDER": {
                "DEV": "docaug_desc_dev",
                "TEST": "docaug_desc_test",
            }
        },
        "topk": 18,
        "uses_rag_fusion": False,
    },

    "docaug_entity": {
        "label": "DocAugmentation Entities Only",
        "rag_type": "doc_augmentation",
        "dataset": "SPIDER",
        "collections": {
            "SPIDER": {
                "DEV": "docaug_entity_dev",
                "TEST": "docaug_entity_test",
            }
        },
        "topk": 18,
        "uses_rag_fusion": False,
    },

    "docaug_context_entity": {
        "label": "DocAugmentation Context + Entity",
        "rag_type": "doc_augmentation",
        "dataset": "SPIDER",
        "collections": {
            "SPIDER": {
                "DEV": "docaug_context_entity_dev",
                "TEST": "docaug_context_entity_test",
            }
        },
        "topk": 18,
        "uses_rag_fusion": False,
    },

    "ragfusion_entity": {
        "label": "Entity-Level RAG Fusion",
        "rag_type": "rag_fusion",
        "dataset": "SPIDER",
        "collections": {
            "SPIDER": {
                "DEV": "docaug_context_entity_dev",
                "TEST": "docaug_context_entity_test",
            }
        },
        "topk": 18,
        "uses_rag_fusion": True,
    },
}

# ============================================================
# Augmentation experiment registry
# ============================================================

AUGMENTATION_PIPELINES = {
    "docaug_desc": {
        "source_experiment": "docrag",
        "target_experiment": "docaug_desc",
        "augmentation_pipeline": "context",
    },

    "docaug_entity": {
        "source_experiment": "docrag",
        "target_experiment": "docaug_entity",
        "augmentation_pipeline": "entity",
    },

    "docaug_context_entity": {
        "source_experiment": "docrag",
        "target_experiment": "docaug_context_entity",
        "augmentation_pipeline": "context_entity",
    },
}

RAG_TYPE_MAP = {
    "DocRAG": "doc_rag",
    "DocAugmentation Description Only": "doc_augmentation",
    "DocAugmentation Entities Only": "doc_augmentation",
    "DocAugmentation Context + Entity": "doc_augmentation",
    "Entity-Level RAG Fusion": "rag_fusion",
}



#RAG_TYPE = RAG_TYPE_MAP.get(EXPERIMENT_LABEL, "unknown")

# Collections from .env
# Added automatic detection below
# COLLECTION_NAME = os.getenv("COLLECTION_NAME")
DOCUMENTATION_COLLECTION = os.getenv("DOCUMENTATION_NAME")

# Naive RAG collections
NAIVE_RAG_COLLECTIONS = {
    ("SPIDER", "DEV"): "schema_collection3",
    ("SPIDER", "TEST"): "schema_test_spider",
}

#Legend of collections exist below!
""" 
collection_names_dev = [
    "docrag_base_dev",                     # docs4
    "docaug_desc_dev",                     # aug_docs3
    "docaug_entity_dev",                   # aug_docs4
    "docaug_context_entity_dev",           # aug_docs5
    "docaug_entity_dev"                    # RAG Fusion (handpicked!)
]

collection_names_test = [
    "docrag_base_test",                    # test_doc1
    "docaug_desc_test",                    # aug_testdocs1
    "docaug_entity_test",                  # aug_testdocs2
    "docaug_context_entity_test",          # aug_testdocs3
    "docaug_desc_test"                     # RAG Fusion (handpicked!)
]
"""

DOCUMENTATION_RAG_COLLECTIONS = {
    # DEV
    "docrag_base_dev",
    "docaug_desc_dev",
    "docaug_entity_dev",
    "docaug_context_entity_dev",

    # TEST
    "docrag_base_test",
    "docaug_desc_test",
    "docaug_entity_test",
    "docaug_context_entity_test",
}

# Explicit mapping
RAG_FUSION_COLLECTION_DEV = "docaug_entity_dev"
RAG_FUSION_COLLECTION_TEST = "docaug_desc_test"



EXPECTED_NAIVE_COLLECTION = NAIVE_RAG_COLLECTIONS.get((DATASET, SPLIT))
print(EXPECTED_NAIVE_COLLECTION)
COLLECTION_NAME = EXPECTED_NAIVE_COLLECTION

IS_NAIVE_RAG = (
    EXPECTED_NAIVE_COLLECTION is not None
    and COLLECTION_NAME == EXPECTED_NAIVE_COLLECTION
)

IS_DOCUMENTATION_RAG = (
    DOCUMENTATION_COLLECTION in DOCUMENTATION_RAG_COLLECTIONS
)

if IS_NAIVE_RAG:
    RAG_TYPE = "naive_rag"
elif IS_DOCUMENTATION_RAG:
    RAG_TYPE = "documentation_rag"
else:
    RAG_TYPE = "unknown"

if RAG_TYPE == "unknown":
    print(
        f"Warning: Could not determine RAG type. "
        f"COLLECTION_NAME={COLLECTION_NAME}, "
        f"DOCUMENTATION_NAME={DOCUMENTATION_COLLECTION}"
    )

if "fusion" in COLLECTION_NAME:
    RAG_TYPE = "rag_fusion"
elif "docaug" in COLLECTION_NAME:
    RAG_TYPE = "doc_augmentation"
elif "docrag" in COLLECTION_NAME:
    RAG_TYPE = "doc_rag"
else:
    RAG_TYPE = "unknown"

if SPLIT == "DEV" and DATASET == "SPIDER":
    ERROR_TAXONOMY_PATH = os.getenv("ERROR_TAXONOMY_PATH")
    ERROR_TAXONOMY_OUTPUT_PATH = os.getenv("ERROR_TAXONOMY_OUTPUT_PATH")
elif SPLIT == "TEST" and DATASET == "SPIDER":
    ERROR_TAXONOMY_PATH = os.getenv("ERROR_TAXONOMY_PATH_TEST")
    ERROR_TAXONOMY_OUTPUT_PATH = os.getenv("ERROR_TAXONOMY_OUTPUT_PATH_TEST")
elif SPLIT == "DEV" and DATASET == "BIRD":
    ERROR_TAXONOMY_PATH = os.getenv("ERROR_TAXONOMY_PATH_BIRD")
    ERROR_TAXONOMY_OUTPUT_PATH = os.getenv("ERROR_TAXONOMY_OUTPUT_DEV_BIRD")
elif SPLIT == "TEST" and DATASET == "BIRD":
    ERROR_TAXONOMY_PATH = os.getenv("ERROR_TAXONOMY_PATH_BIRD")
    ERROR_TAXONOMY_OUTPUT_PATH = os.getenv("ERROR_TAXONOMY_OUTPUT_PATH_TEST_BIRD")
else:
    raise Exception("Error taxonomy paths were not found in the .env file. Make sure to set an ERROR_TAXONOMY_PATH and ERROR_TAXONOMY_OUTPUT_PATH for both DEV and TEST.")

# This exists for analysis purposes
ERROR_TAXONOMY_PATH_TEST = os.getenv("ERROR_TAXONOMY_PATH_TEST")

GOOGLE_API = os.getenv("GEMINI_API")
DOCUMENTATION_STORAGE = os.getenv("DOCUMENTATION_STORAGE")

# Dataset-specific root paths
DEV_SPIDER_DB_ROOT_PATH = os.getenv("DEV_SPIDER_DB_ROOT_PATH")
TEST_SPIDER_DB_ROOT_PATH = os.getenv("TEST_SPIDER_DB_ROOT_PATH")
SPIDER_DEV_REPO = os.getenv("SPIDER_DEV_REPO")
SPIDER_TEST_REPO = os.getenv("SPIDER_TEST_REPO")

DEV_BIRD_DB_ROOT_PATH = os.getenv("DEV_BIRD_DB_ROOT_PATH")
TEST_BIRD_DB_ROOT_PATH = os.getenv("TEST_BIRD_DB_ROOT_PATH")
BIRD_DEV_REPO = os.getenv("BIRD_DEV_REPO")
BIRD_TEST_REPO = os.getenv("BIRD_TEST_REPO")

SPIDER_DEV_TABLES = os.getenv("SPIDER_DEV_TABLES")
SPIDER_TEST_TABLES = os.getenv("SPIDER_TEST_TABLES")

# Logic flags
IS_DEV_SPLIT = SPLIT == "DEV"
IS_TEST_SPLIT = SPLIT == "TEST"
IS_SPIDER_DATASET = DATASET == "SPIDER"

# DB root path based on SPLIT
if DATASET == "SPIDER":
    DB_ROOT_PATH = DEV_SPIDER_DB_ROOT_PATH if IS_DEV_SPLIT else TEST_SPIDER_DB_ROOT_PATH
    DB_TABLES = SPIDER_DEV_REPO if IS_DEV_SPLIT else SPIDER_TEST_REPO
    SPIDER_TABLES = SPIDER_DEV_TABLES if IS_DEV_SPLIT else SPIDER_TEST_TABLES
else:
    DB_ROOT_PATH = DEV_BIRD_DB_ROOT_PATH if IS_DEV_SPLIT else TEST_BIRD_DB_ROOT_PATH
    DB_TABLES = BIRD_DEV_REPO if IS_DEV_SPLIT else BIRD_TEST_REPO


def get_experiments_to_run():
    experiment_keys = os.getenv("EXPERIMENT_KEYS", "").strip()

    if experiment_keys:
        return [key.strip() for key in experiment_keys.split(",")]

    return list(EXPERIMENTS.keys())

def get_splits_to_run():
    splits = os.getenv("SPLITS", "").strip()

    if splits:
        return [split.strip().upper() for split in splits.split(",")]

    return [SPLIT]

def get_augmentation_experiments_to_run():
    experiment_keys = os.getenv("AUGMENTATION_EXPERIMENT_KEYS", "").strip()

    if experiment_keys:
        return [key.strip() for key in experiment_keys.split(",")]

    return list(AUGMENTATION_PIPELINES.keys())

def get_project_root() -> Path:
    """Recursively walks up from this file until it finds a project marker."""
    # Start looking from the directory of this current file
    current_path = Path(__file__).resolve()

    # Check parent directories until we find a marker (e.g., .git or pyproject.toml)
    for parent in [current_path, *current_path.parents]:
        if (parent / ".gitignore").exists() or (parent / "config.py").exists() or (parent / ".env").exists():
            return parent

    # Fallback to the directory of this file if no root marker is found
    return current_path.parent


def toggle_env_split(env_path=None):
    """
    Safely toggles SPLIT between DEV and TEST inside the .env file.
    Only modifies the SPLIT line and preserves all other content.
    """

    if env_path is None:
        env_path = get_project_root() / ".env"

    env_file = Path(env_path)

    if not env_file.exists():
        raise FileNotFoundError(f".env file not found at {env_path}")

    lines = env_file.read_text().splitlines()
    new_lines = []

    found = False
    new_split = None

    for line in lines:
        stripped = line.strip()

        # Skip comments or malformed lines
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue

        key, value = stripped.split("=", 1)

        if key == "SPLIT":
            current = value.strip().upper()

            if current == "DEV":
                new_split = "TEST"
            elif current == "TEST":
                new_split = "DEV"
            else:
                raise ValueError(f"Invalid SPLIT value: {current}")

            new_lines.append(f"SPLIT={new_split}")
            found = True
        else:
            new_lines.append(line)

    if not found:
        raise KeyError("SPLIT not found in .env file")

    # Write back safely
    env_file.write_text("\n".join(new_lines) + "\n")

    print(f"SPLIT changed from {current}: {new_split}")


def switch_split_and_reload():
    toggle_env_split()
    load_dotenv(override=True)
    # Reload config module
    if "config" in sys.modules:
        importlib.reload(sys.modules["config"])
    else:
        import config  # first-time import if needed

    return os.getenv("SPLIT").upper()