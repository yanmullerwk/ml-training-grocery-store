from ultralytics import YOLO
import cv2
import torch


def main():
    # 1. Carrega o modelo treinado
    model = YOLO("yolo26n-seg.pt")

    # 2. Verifica se existe GPU Apple (MPS)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Utilizando dispositivo: {device}")

    # 3. Inicializa a webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Não foi possível acessar a webcam.")
        return

    print("Webcam iniciada! Pressione Q para sair.")

    try:
        while True:
            # 4. Captura um frame da câmera
            success, frame = camera.read()

            if not success:
                print("Erro ao capturar imagem.")
                break

            # 5. Executa a detecção com YOLO
            results = model.predict(
                source=frame,
                conf=0.5,
                imgsz=640,
                device=device,
                verbose=False
            )

            # 6. Desenha as bounding boxes
            annotated_frame = results[0].plot()

            # 7. Exibe o resultado na tela
            cv2.imshow("YOLO - Deteccao em Tempo Real", annotated_frame)

            # 8. Verifica se o usuário pressionou Q
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        # Libera a câmera e fecha as janelas
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()