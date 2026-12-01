from ultralytics import YOLO


def main():
    # 1. Carrega um modelo pré-treinado
    model = YOLO("yolo11n.pt")

    # 2. Configura e inicia o treinamento
    model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        name="bone-detection",
        device="mps"
    )


if __name__ == "__main__":
    main()