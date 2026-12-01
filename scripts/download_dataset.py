
import json
import re
import requests
from pathlib import Path


def normalize_url(url):
    """Remove escapes e extrai URLs de links Markdown."""
    match = re.search(r"\]\((https?://[^)]+)\)", url)

    if match:
        url = match.group(1)

    return url.replace("\\:", ":").replace("\\&", "&")


def main():
    dataset_file = Path("dataset.ndjson")
    output_dir = Path("dataset")

    # Cria as pastas
    for split in ["train", "val", "test"]:
        (output_dir / "images" / split).mkdir(
            parents=True, exist_ok=True
        )
        (output_dir / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

    records = []

    # Lê diretamente o arquivo NDJSON
    with open(dataset_file, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("type") == "image":
                records.append(record)

    print(f"Imagens encontradas: {len(records)}")

    session = requests.Session()
    downloaded = 0

    for index, record in enumerate(records, start=1):
        filename = Path(record["file"]).name
        split = record.get("split", "train").lower()

        if split in ["valid", "validation"]:
            split = "val"

        if split not in ["train", "val", "test"]:
            split = "train"

        image_path = output_dir / "images" / split / filename
        label_path = output_dir / "labels" / split / (
            Path(filename).stem + ".txt"
        )

        try:
            # Baixa a imagem
            url = normalize_url(record["url"])
            response = session.get(url, timeout=30)
            response.raise_for_status()

            image_path.write_bytes(response.content)

            # Converte as bounding boxes para YOLO
            boxes = record.get("annotations", {}).get("boxes", [])

            with open(label_path, "w", encoding="utf-8") as label_file:
                for box in boxes:
                    class_id, cx, cy, width, height = box

                    label_file.write(
                        f"{int(class_id)} {cx} {cy} {width} {height}\n"
                    )

            downloaded += 1
            print(f"[{index}/{len(records)}] {filename}")

        except Exception as error:
            print(f"Erro ao baixar {filename}: {error}")

    print("\nDownload finalizado!")
    print(f"Imagens baixadas: {downloaded}/{len(records)}")
    print(f"Dataset salvo em: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
