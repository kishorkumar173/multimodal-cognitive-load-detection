import os
import pandas as pd


# ============================================================
# PATH
# ============================================================

OUTPUT_DIR = "data/labels"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "task_labels.csv"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LABEL TEMPLATE
# ============================================================

columns = [
    "participant_id",
    "session_id",
    "task_id",
    "task_type",

    "experimental_load",

    "mental_demand",
    "physical_demand",
    "temporal_demand",
    "performance",
    "effort",
    "frustration",

    "nasa_tlx_overall",

    "notes"
]


# ============================================================
# CREATE EMPTY DATASET
# ============================================================

df = pd.DataFrame(
    columns=columns
)


df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("=" * 60)
print("LABEL TEMPLATE CREATED")
print("=" * 60)

print(
    f"File: {OUTPUT_FILE}"
)

print()
print("Columns:")
print()

for column in columns:

    print(
        f"- {column}"
    )

print("=" * 60)