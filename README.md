💡 Raspberry Pi Live Stream (Guía de Réplica)
Este documento permite configurar rápidamente cualquier Raspberry Pi para enviar video en tiempo real hacia un PC para monitoreo o procesamiento con Python.

🛠 1. Preparación del Sistema
En cada Raspberry Pi nueva, instala FFmpeg para gestionar el túnel de video:

Bash

sudo apt update && sudo apt install ffmpeg -y
🚀 2. Ejecución del Servidor (Raspberry Pi)
Utiliza el siguiente comando para iniciar la captura de video y habilitar el servidor de escucha en la red:

Bash

rpicam-vid -t 0 --inline --codec h264 -o - | ffmpeg -f h264 -i - -vcodec copy -f mpegts -listen 1 http://0.0.0.0:5000
Notas del comando:
rpicam-vid -t 0: Captura de video continua (sin límite de tiempo).

--inline: Obliga a la cámara a enviar los encabezados de formato en cada frame.

-vcodec copy: No procesa el video en la Raspberry, lo que mantiene el uso de CPU muy bajo.

-listen 1: El servidor espera a que el cliente (PC) se conecte por primera vez.

💻 3. Acceso desde el PC
Paso A: Verificar la Conexión
Asegúrate de que la Raspberry Pi y el PC estén en la misma red y obtén la IP de la Raspberry con:

Bash

hostname -I
Paso B: Visualización en VLC
Abre VLC Media Player.

Presiona Ctrl + N.

Introduce la URL: http://[IP_DE_LA_RPI]:5000

Optimización de Latencia: En "Mostrar más opciones", cambia el Almacenamiento en caché a 100 ms.

Paso C: Captura con Python (OpenCV)