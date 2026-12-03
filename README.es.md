# <img src="logo.png" width="24" alt=""> MangaJaNai GUI — Linux AMD / ZLUDA

**[English](README.md) | Español**

Este es un fork experimental de [MangaJaNai GUI](https://github.com/the-database/MangaJaNaiGUI) que incorpora un backend de inferencia para GPU AMD en Linux mediante [ZLUDA](https://github.com/vosen/ZLUDA), ROCm y ONNX Runtime. MangaJaNai GUI permite reescalar manga, ilustraciones y archivos comprimidos de imágenes con modelos ONNX, flujos de trabajo y cadenas de modelos en una interfaz gráfica Avalonia/.NET.

> **Estado del desarrollo:** funciona en una AMD Radeon RX 5700 XT (RDNA 1, gfx1010) con CachyOS x86-64. La instalación desde código fuente es la vía experimental disponible. La instalación con runtime aislado ha superado pruebas de inferencia nativa ESRGAN, procesamiento de imágenes reales e inicio desde el escritorio después de reiniciar en ese equipo. La descarga automática de modelos y la instalación precompilada local superaron pruebas en el mismo equipo; la primera compilación en CI (Ubuntu 24.04) y la verificación del paquete fueron correctas; el primer binario de CI no pudo cargarse en CachyOS por una incompatibilidad de Protobuf. La nueva compilación con Protobuf estático superó la comprobación de carga y la instalación en CachyOS con RX 5700 XT; otras distribuciones siguen sin validar. Todavía no existe una release pública de ZLUDA.

El desarrollo se realiza en **[experimental/linux-zluda](https://github.com/devAGMi/MangaJaNaiGUI/tree/experimental/linux-zluda)**. La rama main, basada en el proyecto original, y las releases originales no incluyen este backend experimental.

## AMD en Linux: compatibilidad

| Función | Estado |
| --- | --- |
| Linux x86-64, RX 5700 XT (gfx1010) | Probado |
| Otras GPU RDNA 1 | Pendiente de pruebas |
| RDNA 2 / 3 / 4 y otras arquitecturas AMD | El instalador todavía no las admite |
| MangaJaNai V1 ESRGAN FP16 | Pruebas nativas multitile y uso desde GUI |
| IllustrationJaNai V3 FDAT M / XL FP16 | Modelos originales 4x detail superan pruebas de repetibilidad y cancelación |
| IllustrationJaNai V3 DAT2 / HAT FP32 | Inferencia sintética probada; regresión final pendiente |
| Otros ONNX, IllustrationJaNai 2x | Compatibilidad no garantizada; pendiente de validación |
| BF16 | No compatible con este backend |
| Estimación automática de tile e inferencia concurrente | Sin validar; utilizar tiles fijos y un único stream |
| Acceso directo e instalación local aislada | Probado |
| Actualización automática AMD y distribución precompilada | Pendiente |

Se trata de una capa de compatibilidad, no de un reemplazo de todas las funciones CUDA/TensorRT. El backend transforma determinados operadores ONNX en memoria sin modificar los modelos originales. No es necesaria una GPU NVIDIA ni sus controladores para esta modalidad AMD. No existe un backend de inferencia exclusivamente por CPU.

## Compilar e instalar desde el código fuente (AMD Linux)

El instalador compila la GUI, MangaJaNaiCLI parcheado, el backend nativo ZLUDA y los parches de compatibilidad. Descarga las versiones fijadas de ROCm, ZLUDA, ONNX Runtime y las dependencias de ejecución CUDA, así como los modelos originales FP16/FP32. Instala todo en un directorio nuevo del usuario, configura un lanzador y ejecuta una prueba de inferencia en la GPU. La modalidad predeterminada no requiere instalar ROCm o CUDA globalmente.

### 1. Requisitos previos

- Linux x86-64 con controlador AMDGPU del kernel operativo y acceso a la GPU. El instalador actual requiere una GPU gfx1010, permisos de lectura/escritura en /dev/kfd y acceso a los dispositivos de renderizado.
- Git, Bash, curl, GNU coreutils, tar, gzip, unzip y 7-Zip (7zz o 7z para descargar los modelos).
- Python 3 con soporte de venv y pip.
- Toolchain reciente de Rust (Cargo y rustc; el CLI utiliza la edición 2024).
- Herramientas de compilación C/C++ (cc, g++, C++17 o posterior), pkg-config, protoc y la biblioteca de desarrollo C++ de Protobuf correspondiente. Algunas dependencias upstream pueden necesitar make; CMake y NASM son obligatorios para los codecs.
- [SDK de .NET 10](https://dotnet.microsoft.com/download/dotnet/10.0), no solamente el runtime.
- Dependencias de escritorio habituales de Avalonia/.NET, conexión a Internet y espacio libre suficiente para ROCm, modelos, árboles de compilación y cachés. Reserva varias decenas de GB; la descarga completa es considerable.

Instala los requisitos mediante el gestor de paquetes de tu distribución y sigue las instrucciones oficiales de [.NET](https://learn.microsoft.com/es-es/dotnet/core/install/linux) y [Rust](https://www.rust-lang.org/es/tools/install). Los nombres de paquetes y las versiones ABI cambian según la distribución. CachyOS es la distribución probada; las demás todavía no están certificadas.

Antes de comenzar, comprueba:

~~~bash
dotnet --list-sdks
cargo --version
rustc --version
python3 --version
protoc --version
pkg-config --modversion protobuf
test -r /dev/kfd && test -w /dev/kfd && echo "KFD access OK"
~~~

Si no tienes acceso a la GPU, consulta las instrucciones de permisos de tu distribución (habitualmente los grupos render/video y volver a iniciar sesión). No ejecutes la GUI ni el instalador como root ni cambies globalmente los permisos del dispositivo.

### 2. Descargar el repositorio e instalar

~~~bash
git clone --branch experimental/linux-zluda --single-branch https://github.com/devAGMi/MangaJaNaiGUI.git
cd MangaJaNaiGUI

bash tools/zluda/bootstrap_dev.sh \
    --prefix "$HOME/.local/share/mangajanai-zluda" \
    --register-desktop
~~~

El directorio de instalación no debe existir previamente. Sin argumentos opcionales, el script descarga ROCm 7.13.0 para gfx101X-dgpu, ONNX Runtime GPU 1.19.2 y los tres paquetes originales de modelos (MangaJaNai V1 FP16, IllustrationJaNai V3 FP16 y FP32). La descarga de ROCm se verifica con el SHA-256 del archivo conocido y probado, no con una firma del fabricante. Las demás versiones y su procedencia se documentan en [tools/zluda/README.md](tools/zluda/README.md).

No utilices el install.sh del paquete original para NVIDIA en esta instalación AMD. No exportes LD_PRELOAD ni LD_LIBRARY_PATH globalmente.

Al finalizar correctamente aparecerá:

~~~text
status=aji_zluda_smoke_passed_check_profile
status=bootstrap_dev_passed
~~~

Si una etapa falla, el directorio incompleto queda disponible para investigar el problema; utiliza otro directorio nuevo para reintentar. Las descargas con verificación de integridad se guardan en la caché XDG (normalmente ~/.cache/mangajanai-zluda/downloads). La instalación completa no se reanuda automáticamente. No elimines ni sobrescribas tu instalación funcional para reintentar.

### 3. Reutilizar descargas existentes (opcional)

El siguiente ejemplo utiliza un SDK de ROCm compatible y modelos ONNX originales ya descargados en un directorio (sin búsqueda recursiva). Si se especifica, copia un SDK GPU de ORT previamente extraído.

~~~bash
bash tools/zluda/bootstrap_dev.sh \
    --prefix "$HOME/.local/share/mangajanai-zluda-dev" \
    --rocm /ruta/a/rocm-7.13.0 \
    --models-dir /ruta/a/modelos-onnx \
    --ort-sdk /ruta/a/ort-sdk-extraido \
    --register-desktop
~~~

En lugar de --rocm, puedes utilizar --rocm-archive /ruta/a/therock-dist-linux-gfx101X-dgpu-7.13.0.tar.gz para reutilizar el archivo comprimido con verificación SHA-256. Omite --models-dir para descargar los modelos y --ort-sdk para descargar y verificar el paquete oficial de NuGet.

Con --models-dir, el instalador crea enlaces simbólicos: conserva los modelos en su ubicación original. La prueba inicial requiere el archivo 2x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16.onnx en ese directorio.

### 4. Iniciar y utilizar el programa

Abre **MangaJaNai GUI (ZLUDA experimental)** desde el menú de aplicaciones o ejecuta:

~~~bash
"$HOME/.local/share/mangajanai-zluda/launch.sh"
~~~

El lanzador funciona después de cerrar sesión o reiniciar, sin definir variables de entorno manualmente. Configura el directorio de inferencia y el runtime aislado para el proceso hijo. No muevas la instalación después de compilar: el lanzador generado utiliza rutas absolutas.

En App Settings > Upscale Settings, selecciona ZLUDA (experimental) y tu GPU AMD. Selecciona un archivo o carpeta de entrada, un modelo ONNX en un flujo de trabajo, un tile fijo e inicia Upscale.

Tiles iniciales sugeridos para la RX 5700 XT de 8 GB probada (no son límites universales de VRAM):

| Modelo | Tile |
| --- | ---: |
| MangaJaNai ESRGAN | 256 |
| FDAT M / FDAT XL FP16 | 256 |
| DAT2 FP32 | 256 |
| HAT FP32 | 128 |

Reduce el tile si falla la reserva de memoria. JPEG XL se compila con su encoder integrado (con y sin pérdidas). AVIF ofrece un modo sin pérdidas independiente mediante libavif/AOM, con rango completo, matriz identidad, muestreo 4:4:4 y alfa sin pérdidas; calidad 100 en el modo AVIF con pérdidas no equivale a este modo. La nueva compilación y las pruebas de codecs quedan pendientes de CI. PNG sirve como referencia para las primeras pruebas. Utiliza un único stream de inferencia.

La casilla **Show ZLUDA debug messages** controla los mensajes informativos de los parches de arquitectura y callbacks. Los errores, resúmenes de transformación de modelos y progreso permanecen visibles. MIOpen puede advertir que faltan bibliotecas CK o bases FindDb de gfx1010; estas advertencias no impidieron las pruebas realizadas, pero no ocultes errores nuevos ni presupongas que cualquier modelo funcionará.

### 5. Modelos, registros, actualizaciones y desinstalación

El directorio aislado contiene app/, inference/, runtime/, state/, src/ y logs/. Los modelos del usuario están en state/models; la configuración gráfica en state/appstate2.json y los registros de procesamiento en state/logs. Los resultados de la prueba inicial y la enumeración de GPU quedan en logs/.

Añade modelos ONNX personalizados desde App Settings > Models > Open Models Folder. Convierte primero los checkpoints de PyTorch; consulta [tools/onnx-export](tools/onnx-export). Utiliza modelos FP16 o FP32. No todos los grafos ONNX son compatibles con ZLUDA.

El actualizador automático original no está integrado con esta instalación experimental AMD. Para actualizar desde el código fuente, descarga los cambios de la rama experimental y compila en un directorio nuevo, valida la instalación y después migra únicamente los modelos y flujos de trabajo que quieras conservar. Mantén la instalación funcional anterior hasta verificar su sustituta.

Para eliminar su acceso directo (mientras el directorio de instalación siga existiendo):

~~~bash
python3 tools/zluda/register_desktop.py "$HOME/.local/share/mangajanai-zluda" --remove
~~~

Después, elimina el directorio de instalación elegido tras respaldar su configuración, modelos y salidas que quieras conservar. La caché compartida de descargas y los modelos externos no se eliminan automáticamente. Conserva el controlador del kernel y los paquetes del sistema que no pertenezcan a esta instalación.

## Desarrolladores y futura distribución precompilada

Consulta [tools/zluda/README.md](tools/zluda/README.md) para conocer los parches, la arquitectura, el historial de pruebas, la resolución de problemas y las versiones fijadas. Ejecuta bash tools/zluda/bootstrap_dev.sh --help para ver las opciones disponibles.

El [workflow de compilación experimental ZLUDA](.github/workflows/zluda-build.yml) utiliza --build-only en Ubuntu 24.04, omite modelos y pruebas de GPU, verifica el empaquetado y la extracción y prepara un paquete para pruebas en hardware. Los informes se suben siempre; la subida de binarios es opcional tras la [revisión de distribución](tools/zluda/DISTRIBUTION.md). La herramienta local binary_bundle.py y la instalación mediante --bundle superaron una prueba en el mismo equipo; la primera compilación en CI fue correcta; el paquete con Protobuf estático funciona en el equipo CachyOS probado; queda pendiente validar otras distribuciones. No publiques como releases los archivos generados en equipos de desarrollo: pueden contener rutas de compilación o depender de bibliotecas locales. La distribución pública requiere una base ABI limpia y documentada, verificación de dependencias, revisión de licencias y código fuente, y pruebas con hardware real. El workflow original de despliegue no es la futura pipeline de publicación de ZLUDA.

Al informar de problemas, incluye el nombre y arquitectura gfx de tu GPU, distribución, kernel, versiones relevantes y etapa fallida o fragmento de log depurado. Elimina credenciales, rutas personales y datos ajenos al problema. No adjuntes archivos completos de modelos.

## Proyecto original (Windows y Linux NVIDIA)

Estas instrucciones corresponden a la distribución upstream, no a una release ZLUDA de este fork.

MangaJaNai GUI (antes MangaJaNaiConverterGui) utiliza [animejanai-inference](https://github.com/the-database/animejanai-inference) para ejecutar TensorRT, TensorRT-RTX o DirectML. Incluye modelos optimizados para texto japonés e inglés y reducción de escala en luz lineal para minimizar artefactos de semitonos.

![Interfaz original](https://github.com/the-database/MangaJaNaiConverterGui/assets/25811902/89095677-5b1f-46c9-9a1d-3d9df80cefe8)

- **Windows:** descarga MangaJaNaiGUI-Setup-<version>.exe de las [releases originales](https://github.com/the-database/MangaJaNaiGUI/releases/latest). La instalación es por usuario y descarga las dependencias y modelos. La versión portátil conserva sus componentes en su carpeta; en la instalación normal se comparten con las otras aplicaciones JaNai. Auto Update permite actualizar al cerrar el programa.
- **Linux NVIDIA:** descarga el AppImage o el tarball linux-x64 de las releases originales. El tarball se extrae y se ejecuta ./install.sh desde su carpeta; el AppImage se marca como ejecutable y admite --install para registrar el acceso directo. Requiere GPU y controlador NVIDIA para TensorRT. La configuración se guarda en ~/.config/MangaJaNaiConverterGui.
- **Backends originales:** TensorRT y TensorRT-RTX requieren GPU NVIDIA compatible; DirectML admite GPU DirectX 12 (NVIDIA, AMD e Intel) en Windows. Auto selecciona TensorRT-RTX si está instalado, después TensorRT cuando puede ejecutarse y, en Windows, DirectML como alternativa. TensorRT compila motores por modelo y tile en el primer uso. TensorRT-RTX reduce ese tiempo y puede volver a TensorRT si falla. No hay backend CPU.
- **Modelos personalizados:** añade ONNX desde App Settings > Models. Convierte .pth o .safetensors siguiendo [tools/onnx-export](tools/onnx-export).
- **Actualización desde 1.x:** la versión original 2.0 usa otro instalador y no se actualiza automáticamente desde 1.x. Instala 2.0 sobre 1.x para preservar los flujos y modelos personalizados; no desinstales 1.x antes, ya que su desinstalador elimina la carpeta de modelos.
- **CLI original:** inference/mangajanai_upscale (o .exe en Windows) admite --help. Véase [MangaJaNaiCLI](https://github.com/the-database/MangaJaNaiCLI).

## Recursos y proyectos relacionados

- [OpenModelDB](https://openmodeldb.info/): modelos de reescalado.
- [MangaJaNai](https://github.com/the-database/MangaJaNai): modelos para manga e ilustraciones.
- [MangaJaNaiCLI](https://github.com/the-database/MangaJaNaiCLI): procesamiento mediante línea de comandos.
- [mpv-AnimeJaNai](https://github.com/the-database/mpv-AnimeJaNai): reescalado de anime en tiempo real en mpv.
- [VideoJaNai](https://github.com/the-database/VideoJaNai): reescalado de vídeo.
- [yosh](https://github.com/the-database/yosh): lector de manga, cómic e imágenes.
- [traiNNer-redux](https://github.com/the-database/traiNNer-redux): entrenamiento de modelos.
- [chaiNNer](https://github.com/chaiNNer-org/chaiNNer): herramienta de reescalado mediante IA; el proyecto original 1.x utilizó una variante de su backend.

Consulta [RELEASE.md](tools/zluda/RELEASE.md) para la preparación de la primera publicación. CI recopila metadatos de dependencias, avisos y una receta del código fuente; todavía debe revisarse el código fuente correspondiente completo.

## Licencia y agradecimientos

El proyecto conserva la [licencia GNU GPL v3](LICENSE) y los créditos del autor original. Las dependencias y los modelos externos tienen sus propias licencias y condiciones de distribución. La [revisión de redistribución](tools/zluda/DISTRIBUTION.md) de paquetes binarios para ZLUDA sigue pendiente: necesitamos aclarar los permisos de dos dependencias compiladas. Gracias a los proyectos upstream, ZLUDA, ROCm y ONNX Runtime.
