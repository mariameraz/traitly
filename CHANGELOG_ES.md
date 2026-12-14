# Registro de Cambios

*Todos los cambios significativos de Traitly están documentados aquí.*

## [v0.4.0] - En desarrollo

### Correcciones

- En la app, los colores de fondo predefinidos y los umbrales de color manuales ahora son **mutuamente excluyentes**. Anteriormente, los umbrales manuales se ignoraban tanto en el análisis External como Internal porque siempre se aplicaba el color de fondo predefinido por defecto (azul) para segmentar el fruto.
- Los centroides del fruto y de los lóculos (`cx`, `cy` y el centro de cada lóculo) se truncaban a enteros con `int()`, lo que introducía un sesgo de hasta 1 px (en promedio -0.5 px por eje). Ahora se conservan como `float`, como indicaba la documentación.
- Se corrigió el análisis de una sola imagen desde la CLI: llamaba a `process_single_file`, que solo existía como método privado (`_process_single_file`), y lanzaba `AttributeError`. Ahora el método es público y la lógica de ejecución se comparte entre `FruitInternalAnalyzer` y `FruitExternalAnalyzer`.
  - **Corrección parcial**: el análisis de una sola imagen desde la CLI aún guarda solo la imagen procesada, pero no los CSV. El análisis por lote funciona correctamente.

### Cambios

- Ahora `find_label` siempre detecta la **ROI** de la etiqueta en `FruitInternalAnalyzer` y `FruitExternalAnalyzer` sin importar `detect_text` (usa primero el modelo de YOLO, y `detect_label_box` como fallback).
- La detección del **texto** de la etiqueta aún es opcional: si `detect_text=False`, no se ejecuta ni la detección QR ni OCR. Con `detect_text=True`, primero se busca el QR, y despues OCR (método más lento) solo si previamente se detectó el ROI de la etiqueta y no se encontró un QR en la imagen.
- Se aceleró la anotación de imágenes. Antes, `_annotate_fruit` copiaba y combinaba la imagen completa por cada fruto solo para dibujar el fondo semitransparente de la etiqueta. Ahora solo se combina la región de la etiqueta. En una imagen con 25 frutos, `analyze_morphology` pasó de 0.204 s a 0.066 s.
- La detección de QR ahora usa [zxing-cpp] en lugar del detector de WeChat y `cv2.QRCodeDetector`. Es más rápido y ya no depende de los módulos `wechat_qrcode` de OpenCV. También ahorra problemas de compatiblidad con OpenCV >= 5.0 y versiones anteriores.
- Se reorganizó la lógica compartida de los analizadores en `traitly.fruit_phenotyping._analyzer`, para simplificar `FruitInternalAnalyzer` y facilitar su lectura y depuración. Los cambios permiten reutilizar el código en `FruitExternalAnalyzer`.
- `load_image` ahora lanza `ValueError` si `input_path` está vacío.
- `setup_measurements()` se divide en dos métodos independientes en `FruitInternalAnalyzer`:
  - `find_label()`: detecta la ROI de la etiqueta y, si `detect_text=True`, también su texto (QR primero, OCR después). Recibe `language_label`, `skip_qr`, `gpu` y `verbose`.
  - `calibration()`: calcula el factor px/cm, ya sea a partir de `width_cm` y `length_cm`, de un `px_per_cm` conocido, o detectando la referencia de tamaño con YOLO. Recibe `diameter_cm`, `skip_yolo`, `confidence`, `font_size`, `plot`, `plot_size` y `verbose`.
- En el análisis por lote (`analyze_folder`), `find_label` y `calibration` ahora son pasos opcionales: solo se ejecutan si sus parámetros están en la configuración o en el JSON. Antes, la etiqueta se detectaba siempre.

  
#### *Cambios que rompen compatibilidad:*

- Se eliminó el argumento `skip_label_roi` de `_setup_label()`, ya que ahora la ROI de la etiqueta siempre es detectada.
- Se renombraron los siguientes traits para hacerlos más claros e intuitivos (cambio realizado con ayuda de [@Hector-LM]):

| Nombre anterior | Nombre nuevo |
|---|---|
| `total_internal_pericarp_area` | `internal_flesh_area` |
| `total_internal_fruit_area` | `internal_cavity_area` |
| `total_outer_pericarp_area` | `outer_pericarp_area` |
| `total_locules_area` | `locules_total_area` |
| `locules_to_total_internal_ratio` | `locules_to_cavity_ratio` |
| `internal_pericarp_to_fruit_ratio` | `internal_flesh_to_fruit_ratio` |

  - **Importante**: los nombres anteriores de las columnas de salida ya no
  existen. Los scripts que dependan de ellos deben actualizarse.

- Se eliminó la columna duplicada `locules_total_area` de los resultados de `FruitInternalAnalyzer`: medía lo mismo que `total_locules_area`. Esta última se conserva y se renombra a `locules_total_area` (ver tabla de renombrados), así que el nombre final no cambia para quien usaba el duplicado (reportado por [@Hector-LM]).
  
- `angular_symmetry()` vuelve a devolver el error angular medio en **radianes**, en lugar de una fracción del espaciado ideal (`2π/n`) introducida en 0.3.0:
  - Al analizar conjuntos con mayor variación en el número de lóculos, se observó que los valores normalizados dependían de `n`: el espaciado ideal se reduce al aumentar `n`, así que un error angular que no escala con él quedaba inflado. Los valores calculados con 0.3.0 no son directamente comparables con esta versión pero se pueden convertir con `valor_nuevo * (2π / n_locules)`.
- El centro de masa del fruto (`cx`, `cy`) ahora se calcula con los píxeles de la máscara que caen dentro de cada contorno, en lugar de los momentos del contorno. Ahora, los huecos de la máscara no cuentan como parte del fruto. Al comparar con PlantCV en un conjunto de imágenes de arándano (cranberry), la distancia promedio entre centros de masa bajó de ~1.1 px a ~0.01 px, y el máximo de ~5.8 px a ~0.4 px.
  - Cambian `cx` y `cy` (hasta ~5 px en frutos con huecos descentrados) y, ligeramente, las métricas que usan el centroide como origen: `fruit_lobedness`, `outer_pericarp_*_thickness`, `locules_angular_symmetry` y `locules_radial_symmetry`.
  - Las demás métricas (área, perímetro, solidez, ejes, caja rotada, color) no cambian.

### Nuevo

- En la app, se añadió `gray` a los colores predeterminados en las pestañas de Internal/External y Background Helper.
- Se agregó `zxing-cpp` como dependencia (detección de QR).
- Se agregó `ruff` a las dependencias de desarrollo (linting).
- Se añadieron `find_label()` y `calibration()` a `FruitInternalAnalyzer`, que dividen la lógica de `setup_measurements()`:
  - `find_label()`: detecta la ROI de la etiqueta y, si `detect_text=True`, también su texto (QR primero, OCR después).
  - `calibration()`: calcula el factor px/cm a partir de `width_cm` y `length_cm`, de un `px_per_cm` conocido, o detectando la referencia de tamaño con YOLO.
- `calibration()` acepta `px_per_cm` para aplicar una escala conocida sin detectar la referencia. Es útil para analizar un lote con el mismo px/cm.


### Obsoleto

- `setup_measurements()` está obsoleto y se eliminará en una versión futura. Emite un `DeprecationWarning`; mientras tanto sigue funcionando y llama a la lógica nueva. Remplazarlo por `find_label()` y `calibration()`.

## [v0.3.0] - 2026-10-25

Documentación: [https://traitly.readthedocs.io/en/v0.3.0/es/](https://traitly.readthedocs.io/en/v0.3.0/es/)

### Cambios

- `detect_qr()` ahora ejecuta internamente el detector de QR de WeChat sin los modelos Caffe. Solo se usa su detector tradicional (sin detector CNN), con redimensionado bicúbico en lugar del modelo de super resolución. Esto evita problemas de compatibilidad de los formatos de los modelos entre OpenCV 5.x (ONNX) y versiones anteriores (Caffe) (más detalles: [opencv#29712](https://github.com/opencv/opencv/issues/29712#issuecomment-6406219990)). Para la mayoría de las imágenes de frutos en ambientes controlados, el detector tradicional es suficiente. El fallback a `cv2.QRCodeDetector` y luego a `detectAndDecodeCurved` no cambia.

- Se eliminaron los umbrales `min_aspect_ratio` y `max_aspect_ratio` de `find_fruits()`, y el filtro de relación de aspecto que `detect_fruits()` aplicaba internamente, para evitar que se descarten contornos muy ovalados.

- Se optimizó `angular_symmetry()`, reemplazando el método húngaro (Hungarian algorithm) y las 500 rotaciones muestreadas por cada fruto por una búsqueda exacta que obtiene las rotaciones candidatas a partir de las `n` desviaciones de los lóculos. El nuevo método es más rápido y devuelve el mínimo exacto. Expresados en la misma escala, los resultados son muy similares a los del método anterior, con diferencias menores a 0.001.

#### *Cambios que rompen compatibilidad:*

- `angular_symmetry()` ahora devuelve el error angular promedio como fracción del paso ideal (`2π/n` adimensional), en lugar de radianes. Esto hace comparables los valores entre frutos con distinto número de lóculos. Todos los valores cambian respecto a versiones anteriores, por lo que no deben compararse **directamente** con resultados de versiones pasadas. Los valores obtenidos con el método antiguo (version < 0.3.0) pueden convertirse a la nueva escala con `valor_antiguo / (2π / n_locules)`.

- Se eliminó el argumento `angle_shifts` de `angular_symmetry()`, ya que el nuevo método no necesita un número fijo de rotaciones.

### Correcciones

- En `FruitInternalAnalyzer`, `detect_color_checker` ahora dibuja sobre `_img_copy` en lugar de remplazarla por una nueva copia. De esta manera, si se ejecuta despues de `setup_measurements()`, las anotaciones sobre la referencia de tamaño son incluidas en la imagen final guardada por `analyze_morphology` y `analyze_color`.

- `get_easyocr_reader()` ahora pasa el argumento gpu a `EasyOCR`. Antes, `gpu=False` se ignoraba y `EasyOCR` elegía según el dispositivo propio, por lo que podía usar una GPU sin avisar. Ahora `gpu=False` fuerza el uso de CPU por defecto. Con `gpu=True` se usa la GPU, y si no hay disponible, recurre a la CPU y se registra una advertencia en el log.

### Nuevo

- Se anadió `background_color="gray"` a los colores de fondo predefinidos en `generate_fruit_mask()`, tanto para `FruitInternalAnalyzer` como para `FruitExternalAnalyzer`

- Ahora se pueden configurar scalers durante la correción de color, pasando: `'minmax'`, `'robust'`, `'maxabs'` ó '`standard'`



## [v0.2.2] - 2026-10-06

Documentación: sin cambios respecto a [v0.2.0](https://traitly.readthedocs.io/en/v0.2.0/es/)


Parche rápido

### Correcciones

- Se incluyen los pesos de los modelos YOLO (`size_reference.pt`, `label.pt`) en el wheel y el sdist. Estaban excluidos en el `.gitignore`, por lo que las instalaciones desde PyPI no podían cargarlos y las mediciones volvían silenciosamente a píxeles.
    - Versiones afectadas: `0.2.0` y `0.2.1`. Recomendamos actualizar a `0.2.2`. 


## [v0.2.1] - 2026-10-06

Documentación: sin cambios respecto a [v0.2.0](https://traitly.readthedocs.io/en/v0.2.0/es/)

### Correcciones
- `apply_color_correction` regresa error porque `PolynomialFeatures` no estaba siendo importado, y es necesario para la parte de la regresión polinomial.


## [v0.2.0] – 2026-10-05

Documentación: [https://traitly.readthedocs.io/en/v0.2.0/es/](https://traitly.readthedocs.io/en/v0.2.0/es/)

### Correcciones

- En `setup_label` de `FruitInternalAnalyzer` y `FruitExternalAnalyzer`:
    - Si el código QR era detectado, la detección de la región de interés (ROI) de la etiqueta era saltada, y `label_roi = None`
    - Ahora, la detección del ROI de la etiqueta se ejecuta de forma independiente a la detección del código QR
- Se corrigió `outer_pericarp_mean_thickness`: el límite entre el pericarpio interno y externo se establecía previamente en el primer píxel con valor 255 sobre el rayo, el cual, dado que el pericarpio interno también es 255, siempre coincidía con el centroide, midiendo así el radio del fruto en lugar del pericarpio. Ahora el límite utiliza el último píxel con valor 255, marcando correctamente la transición de pericarpio interno a externo.
- Se corrigió una fuga de memoria durante el análisis por lote: las imágenes de entrada se almacenaban previamente en una caché LRU, manteniendo en RAM cada imagen procesada. Esto provocaba que el uso de memoria creciera sin control al analizar lotes grandes. Se eliminó la caché por completo, de modo que cada imagen ahora se carga, procesa y libera de forma independiente por cada proceso trabajador.
- Se corrigieron incompatibilidades de los módulos `mcc` y `wechat_qrcode` con OpenCV >= 5.0:
    - `cv2.mcc.CCheckerDetector.process()` movió el argumento de tipo de tabla de color (color chart) al nuevo método `setColorChartType()`; se añadió detección de versión para invocar la API correcta según la disponibilidad
    - `cv2.mcc.CCheckerDraw` fue eliminado; el método de dibujo se movió al propio `CCheckerDetector`; se añadió una alternativa acorde a esto
    - El constructor heredado de `cv2.wechat_qrcode_WeChatQRCode` ya no acepta rutas personalizadas de modelos Caffe; se añadió una alternativa al nuevo detector WeChat integrado y, en su defecto, a `cv2.QRCodeDetector`
- Se eliminó la binarización de Otsu previa a la alternativa clásica `cv2.QRCodeDetector`, la cual causaba que los códigos QR en las etiquetas no fueran detectados

### Cambios

- Se encapsularon atributos que solo son relevantes para procesos internos en `FruitExternalAnalyzer` y `FruitInternalAnalyzer` para mantener más limpia la interfaz del usuario.

#### *Cambios que rompen compatibilidad:*

- Se eliminó el soporte para Python 3.9; ahora se requiere Python 3.10 o superior.
- La selección de modo en la CLI cambió de banderas mutuamente excluyentes a subcomandos:
  - Antes: `traitly --fruit_internal -i PATH` / `traitly --fruit_external -i PATH`
  - Ahora: `traitly fruit_internal -i PATH` / `traitly fruit_external -i PATH`
- Se incluyó un método dedicado (`detect_color_checker()`) en `FruitInternalAnalyzer` y `FruitExternalAnalyzer` para detectar tarjetas de color en una imagen. Por lo tanto, `setup_measurements()` ya no acepta los argumentos `detect_color_checker` y `scale_factor`.

### Nuevo

- Se añadió el nuevo comando de CLI `traitly info` para imprimir metadatos del paquete, el sistema y las dependencias
- Se añadió el nuevo módulo `traitly.utils.metadata` con `get_package_versions()` para obtener las versiones instaladas de todas las dependencias del paquete y la versión de Python
- Se añadió el nuevo módulo `traitly.color_correction` con la clase `ColorCorrection` para corregir el color de imágenes o carpetas completas utilizando una tarjeta Macbeth Color Checker (24 parches)


## [v0.1.2] – 2026-05-18

Documentación: [https://traitly.readthedocs.io/en/v0.1.2/es/](https://traitly.readthedocs.io/en/v0.1.2/es/)

### Correcciones
- Se corrigió la salida de `edit_mask` en la terminal (antes solo funcionaba en Jupyter) (reportado por [@AlvaroGuerrero])
- Se añadió la dependencia `IPython` para poder abrir ventanas interactivas con `edit_mask` en CLI (reportado por [@AlvaroGuerrero])
- Se corrigió un crash en `annotate_all_fruits` cuando los frutos no tienen lóculos detectados
- Se corrigió un crash en `detect_color_checker` cuando `cv2.mcc.CCheckerDetector` no está disponible
- Se corrigió un error de certificado SSL cuando easyocr intenta descargar modelos por primera vez
- Se corrigió versión hardcodeada en cli.py
- Se parchó `_load_img_cached`, el cual lanza `FileNotFoundError` en lugar de `None` en Windows (Ref. upstream error: [ultralytics#24405](https://github.com/ultralytics/ultralytics/issues/24405))
- Se corrigió el problema al renombrar imágenes con nombres duplicados cuando mas de una imagen tiene el mismo QR en el PDF cuando se utiliza `pdf_to_img`. 
  - Solo la primer imagen se renombraba con el QR.
  - Las imagenes ahora se renombran como `<texto_qr>.jpg`, `<texto_qr>_1.jpg`, `<texto_qr>_2.jpg`, etcétera.


### Nuevo
- Se mejoró la detección de QR con dos nuevas funciones:
  - Se añadió `cv2.wechat_qrcode_WeChatQRCode` como método principal para una detección mas robusta de códigos QR pequeños o inclinados
  - Se añadió `detectAndDecodeCurved` como alternativa cuando la función estandar `detectAndDecode` falla


## [v0.1.1] – 2026-05-04

Documentación: [https://traitly.readthedocs.io/en/v0.1.1/es/](https://traitly.readthedocs.io/en/v0.1.1/es/)

### Correcciones
- Se renombró `fast_calibration` a `skip_yolo` en los archivos de ejemplo JSON para que coincida con los parámetros del código (reportado por [@Hector-LM])
- Shiny App:
	- Se corrigió la ruta de imágenes de ejemplo en la documentación de la página principal
	- Se corrigió el reinicio de los pasos del pipeline en la barra lateral al regresar desde otra pestaña

### Cambios
- Se estandarizó el valor predeterminado de `min_fruit_area` a 1000 $px^2$ en todas las clases (reportado por [@Hector-LM])
- El tiempo total de sesión ahora se muestra en segundos o minutos según la duración en los reportes de análisis por lote
- Se movió `convert_pdf` de `utils` a un nuevo módulo `pdf`:
  - Importación anterior: `from traitly.utils.convert_pdf import pdf_to_img`
  - Importación actual: `from traitly.pdf import pdf_to_img`
- Se renombró la dependencia opcional `traitly[all]` a `traitly[app]`
- Shiny App:
	- Se optimizaron las exportaciones de morfología y color eliminando escrituras temporales en disco
	- Se mejoró el uso de memoria en exportaciones por lote escribiendo archivos ZIP en disco en lugar de mantenerlos en RAM
	- Se adoptaron directorios temporales para manejar el procesamiento por lote y PDF con limpieza automática

### Nuevo
- Se agregó el parámetro `erosion_px` en `analyze_folder()` para las clases `FruitInternalAnalyzer` y `FruitExternalAnalyzer`

### Documentación
- Se fijaron las versiones de las dependencias


## [v0.1.0] – 2026-04-07
Lanzamiento inicial.

Documentación: [https://traitly.readthedocs.io/en/v0.1.0/es/](https://traitly.readthedocs.io/en/v0.1.0/es/)

### Funcionalidades
- Análisis interno de frutos, lóculos y estampas con `FruitInternalAnalyzer`
- Análisis de morfología y color de frutos enteros con `FruitExternalAnalyzer`
- Procesamiento por lote con multiprocesamiento opcional (`analyze_folder`)
- Conversión de píxeles a centímetros usando referencias de tamaño
- Detección de códigos QR, etiquetas de texto y tarjeta de color
- Interfaz de línea de comandos (`traitly`)
- Aplicación web interactiva (`traitly-app`)

### Mediciones
- Rasgos morfológicos: área, perímetro, ejes, índices de forma, grosor del pericarpio, simetría
- Rasgos de color: RGB, HSV, Lab y Escala de grises por región de tejido

### Salidas
- Imágenes anotadas, resultados en CSV, reportes de sesión y errores, y archivos de parámetros


[@Hector-LM]: https://github.com/Hector-LM
[@AlvaroGuerrero]: https://github.com/AlvaroGuerrero

[zxing-cpp]: https://github.com/zxing-cpp/zxing-cpp

[v0.4.0]: https://github.com/mariameraz/traitly/compare/v0.3.0...HEAD
[v0.3.0]: https://github.com/mariameraz/traitly/compare/v0.2.2...v0.3.0
[v0.2.2]: https://github.com/mariameraz/traitly/compare/v0.2.1...v0.2.2
[v0.2.1]: https://github.com/mariameraz/traitly/compare/v0.2.0...v0.2.1
[v0.2.0]: https://github.com/mariameraz/traitly/compare/v0.1.2...v0.2.0
[v0.1.2]: https://github.com/mariameraz/traitly/compare/v0.1.1...v0.1.2
[v0.1.1]: https://github.com/mariameraz/traitly/compare/v0.1.0...v0.1.1
[v0.1.0]: https://github.com/mariameraz/traitly/releases/tag/v0.1.0
