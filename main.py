import csv
import numpy as np
from pathlib import Path
from skimage.color import rgb2gray
from skimage.io import imsave
from utils.image import resize_image, open_image
from utils.benchmark import benchmark
from modulos.sequencial import sequencial
from modulos.gpu import gpu_torch
from modulos.paralelismo_implicito import omp_static, omp_dynamic, omp_collapse
from modulos.thread_explicito import thread_explicito

img_path = "imagens/aika.png"
base_output_dir = Path("resultados")

resolutions = [(512, 512), (1024, 1024), (4096, 4096)]
kernel = (1/9) * np.ones((3, 3), dtype=np.float32)

METHODS = {
    "Sequencial": sequencial,
    "GPU PyTorch": gpu_torch,
    "OMP Static": omp_static,
    "OMP Dynamic": omp_dynamic,
    "OMP Collapse": omp_collapse,
    "Thread Explicito": thread_explicito
}

def salvar_imagem(img_array, output_path):
    img_norm = (img_array - img_array.min()) / (img_array.max() - img_array.min())
    img_uint8 = (img_norm * 255).astype(np.uint8)
    imsave(str(output_path), img_uint8)


def salvar_tempo_global(method_name, res, metrics):
    global_file = base_output_dir / "tabelao.csv"
    write_header = not global_file.exists()

    with open(global_file, "a", newline="") as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow([
                "Metodo", "Resolucao","Tempo Total", "Media (s)",
                "Desvio Padrao (s)", "Execucoes"
            ])

        writer.writerow([
            method_name,
            f"{res[0]}x{res[1]}",
            metrics["tempo_total"],
            metrics["media"],
            metrics["desvio_padrao"],
            metrics["execucoes"]
        ])


def main():
    print("Iniciando processamento da imagem " + img_path)

    img = open_image(img_path).astype(np.float32)

    if img.ndim == 3:
        img = rgb2gray(img)
        salvar_imagem(img, base_output_dir / "imagem_gray.png")

    base_output_dir.mkdir(exist_ok=True)

    for method_name, method_func in METHODS.items():
        for res in resolutions:
            img_resized = resize_image(img, res)

            print(f"Executando {method_name} em {res[0]}x{res[1]} ...")

            metrics = benchmark(method_func, img_resized, kernel, repeat=10)

            salvar_tempo_global(method_name, res, metrics)

    print("\n===== Processamento concluído! =====")
    print(f"Resultados na pasta: {base_output_dir}")


if __name__ == "__main__":
    main()
