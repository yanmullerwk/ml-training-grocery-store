import json

dataset_path = "dataset.ndjson"

with open(dataset_path, "r", encoding="utf-8") as file:
    for index, line in enumerate(file):
        data = json.loads(line)

        print(f"\n--- Registro {index + 1} ---")
        print("Chaves:", list(data.keys()))

        for key, value in data.items():
            if isinstance(value, (dict, list)):
                print(f"{key}: {type(value).__name__} ({len(value)} itens)")
            else:
                print(f"{key}: {str(value)[:200]}")

        if index == 1:
            break