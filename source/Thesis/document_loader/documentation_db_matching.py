import config
from document_loader.group_documents import group_documents_by_db
from document_loader.schema_loader import load_schema_from_sqlite
from typing import Any, Dict, List, Tuple
from dataclasses import dataclass, field


# Define a simple Document class to hold text and metadata.
@dataclass
class Document:
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# Preload database schemas once at the start
def preload_db_schemas():
    """
    Loads the schema from SQLite databases and groups them by database name.
    This should be run ONCE at the start of the pipeline.
    """
    print("preload db schemas db root path:",config.DB_ROOT_PATH)
    documents = load_schema_from_sqlite(config.DB_ROOT_PATH)
    db_documents = group_documents_by_db(documents)
    # Dictionary of {db_name: concatenated schema}
    return db_documents


# Match documentation to databases using cosine similarity
def documentation_db_matching(documentation_results: List[Tuple[str, float]], db_documents: Dict[str, str]) -> List[
    str]:
    """
    Matches documentation retrieval results to their corresponding databases.

    Args:
        documentation_results: A list of tuples [(db_name, cosine_similarity), ...]
        db_documents: A dictionary of {db_name: schema_description}

    Returns:
        A list of the top 3 database names with the highest cosine similarity.
    """

    ranked_results = sorted(documentation_results, key=lambda x: x[1], reverse=True)  # Sort by cosine similarity
    top_3_databases = [db_name for db_name, _ in ranked_results[:3] if
                       db_name in db_documents]  # Ensure existence in db_documents

    return top_3_databases  # Return only the top 3 database names


def build_global_schema_collection_texts(db_documents: dict):
    """
    Build a background schema text collection from db_documents.

    This is intentionally flexible because db_documents structures can vary.
    It tries to extract db/table/column names into schema-like text strings.
    """
    texts = []

    for db_name, db_obj in db_documents.items():
        # Case 1: db_obj is dict-like and contains tables
        if isinstance(db_obj, dict):
            for key, value in db_obj.items():
                # If value is a list of columns
                if isinstance(value, list):
                    if all(isinstance(x, str) for x in value):
                        for col in value:
                            texts.append(f"{db_name} {key} {col}")
                    else:
                        texts.append(f"{db_name} {key}")

                # If nested dict, try extracting one level deeper
                elif isinstance(value, dict):
                    for subkey, subval in value.items():
                        if isinstance(subval, list) and all(isinstance(x, str) for x in subval):
                            for col in subval:
                                texts.append(f"{db_name} {key} {subkey} {col}")
                        else:
                            texts.append(f"{db_name} {key} {subkey}")

                else:
                    texts.append(f"{db_name} {key}")

        else:
            texts.append(str(db_name))

    # deduplicate while preserving order
    seen = set()
    deduped = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            deduped.append(t)

    return deduped