PASO 1 — La imagen de prueba
Cada prueba parte de una fotografía del conjunto ORL (AT&T): un rostro en 
escala de grises perteneciente a uno de los 40 sujetos. Para la demo se 
usa la imagen de Testing de cada sujeto, que el modelo no vio durante el 
entrenamiento. Esa imagen puede estar en su versión original, degradada 
(escala x2 o x4) o mejorada con una técnica de super-resolución.

PASO 3 — Preprocesamiento
Antes de entrar a la red, la imagen se convierte a escala de grises, se 
redimensiona al tamaño de entrada de cada modelo (112 × 92 píxeles para 
MobileFaceNet y 112 × 112 para ShuffleFaceNet y GhostFaceNetV2) y se 
normaliza para que sus valores queden en un rango estable. [VERIFICAR: 
tu código normaliza con media 0,5 y desviación 0,5; confirma si quieres 
mencionarlo.]

PASO 4 — La red extrae un vector del rostro
La red neuronal convolucional analiza la imagen y la resume en un vector 
de números, llamado embedding, que representa los rasgos del rostro. 
Dos imágenes de la misma persona deberían producir vectores parecidos. 
[VERIFICAR: la dimensión del vector (128) según tu implementación; tu 
texto de MobileFaceNet de la tesis menciona 512.]

PASO 5 — La cabeza de clasificación puntúa a las 40 personas
Sobre ese vector, una capa final calcula una puntuación para cada una de 
las 40 personas del conjunto. Según el experimento, esta capa se entrena 
con Cross-Entropy, que clasifica directamente, o con ArcFace, que 
compara el vector con un centro por persona y favorece que las clases 
queden bien separadas. [VERIFICAR: la descripción de ArcFace, con tus 
propias palabras de la tesis.]

PASO 6 — El resultado
Las puntuaciones se convierten en probabilidades. El Top-1 es la persona 
con mayor probabilidad y el Top-5 son las cinco más probables. La 
confianza es la probabilidad asignada al Top-1; si es menor de 50 %, la 
predicción se marca como poco fiable. La precisión reportada es la que 
se obtuvo en la tesis para ese modelo y condición, y no se recalcula 
aquí. Cuando el conjunto de prueba no coincide con aquel con el que se 
entrenó el modelo, se trata de una prueba de generalización.
