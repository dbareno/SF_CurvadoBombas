"""
API para Aplicación Móvil:
Servidor Flask ligero y optimizado para interactuar con la interfaz del celular (mobile.html).
Actúa como el "cerebro" remoto del celular.

Lógica de Flujo:
1. Recibe una foto en Base64 desde el celular (/analyze).
2. Decodifica la imagen y selecciona el analizador correcto (Tizas o Resistencias).
3. Ejecuta el análisis y tambien la lógica de decisión "ChalkMappingSystem".
4. Devuelve un JSON con:
   - La imagen procesada (pintada) en Base64.
   - Instrucciones claras (qué resistencias apagar).
   - Datos de estado para actualizar la interfaz del usuario.
"""
import base64
import cv2
import datetime
import json
import numpy as np
import os
from flask import Flask, render_template, request, jsonify
from src.functions.analyzer import ContourAnalyzer, RTDETRAnalyzer, RoboflowAnalyzer
from chalk_mapping import ChalkMappingSystem
from src.functions.sql_utilities import SqlUtilities

app = Flask(__name__)

@app.route('/api/thermal_cycle')
def thermal_cycle():
    try:
        t_ini_ph = request.args.get('t_inicio_preheat', "").replace('T', ' ')
        t_fin_ph = request.args.get('t_fin_preheat', "").replace('T', ' ')
        t_ini_bd = request.args.get('t_inicio_bending', "").replace('T', ' ')
        t_fin_bd = request.args.get('t_fin_bending', "").replace('T', ' ')

        # Append :00 if missing (datetime-local usually omits seconds)
        def fix_ts(ts):
            if ts and len(ts) == 16: return ts + ":00"
            return ts

        t_ini_ph = fix_ts(t_ini_ph)
        t_fin_ph = fix_ts(t_fin_ph)
        t_ini_bd = fix_ts(t_ini_bd)
        t_fin_bd = fix_ts(t_fin_bd)

        if not all([t_ini_ph, t_fin_ph, t_ini_bd, t_fin_bd]):
            # Real-looking dummy labels and values
            lbs = [f"00:{str(x).padStart(2,'0')}:00" for x in range(0, 60, 5)]
            return jsonify({
                'success': True,
                'is_dummy': True,
                'preheat': {
                    'labels': lbs, 
                    'control':  [25, 80, 150, 280, 400, 520, 580, 600, 605, 600, 600, 600],
                    'setpoint': [25, 90, 160, 290, 410, 530, 590, 600, 600, 600, 600, 600]
                },
                'bending': {
                    'labels': lbs, 
                    'control':  [600, 605, 610, 608, 605, 600, 595, 590, 580, 570, 550, 520],
                    'setpoint': [600, 610, 610, 610, 610, 610, 600, 590, 580, 570, 550, 530]
                }
            })

        # Helper to get numeric values, prioritizing columns like 'DATO' or 'VALOR'
        def get_vals(df):
            if df.empty: return []
            
            target_col = None
            # 1. Look for explicit matches (priority list)
            data_candidates = ['DATO', 'VALOR', 'VALUE', 'TEMP', 'TEMPERATURA', 'DATA']
            for c in df.columns:
                if c.upper() in data_candidates:
                    target_col = c
                    break
            
            # 2. If not found, pick first column that doesn't look like time
            if not target_col:
                time_keywords = ['TIEMPO', 'FECHA', 'TIMESTAMP', 'TIME', 'DATE', 'HORA']
                cols = [c for c in df.columns if not any(tk in c.upper() for tk in time_keywords)]
                if cols: target_col = cols[0]
            
            # 3. Last fallback
            if not target_col and len(df.columns) > 0:
                target_col = df.columns[0]
            
            if not target_col: return []

            print(f"[DEBUG] Extracting values from column: {target_col}")
            
            # Convert to float list, replacing non-numeric with 0
            res = []
            for val in df[target_col].tolist():
                try:
                    if val is None:
                        res.append(0.0)
                        continue
                    if isinstance(val, str):
                        val = val.replace(',', '.')
                    res.append(float(val))
                except (ValueError, TypeError):
                    res.append(0.0)
            return res

        def get_labels(df):
            if df.empty: return []
            
            target_col = None
            # 1. Look for explicit matches
            time_candidates = ['TIEMPO', 'FECHA', 'TIMESTAMP', 'TIME', 'DATE', 'HORA']
            for c in df.columns:
                if c.upper() in time_candidates:
                    target_col = c
                    break
            
            # 2. Fallback: Search for any column containing time-related words
            if not target_col:
                for c in df.columns:
                    if any(tk in c.upper() for tk in time_candidates):
                        target_col = c
                        break
            
            # 3. Last fallback: pick first col
            if not target_col and len(df.columns) > 0:
                target_col = df.columns[0]
                
            if not target_col: return []

            print(f"[DEBUG] Extracting labels from column: {target_col}")
            # Return HH:MM:SS for brevity
            return [x.strftime('%H:%M:%S') if hasattr(x, 'strftime') else str(x) for x in df[target_col].tolist()]

        # Bending (Curvado)
        q_bd_ctrl = f"SELECT * FROM Hornos_2_Curvado_TemperaturaControl WHERE TIEMPO BETWEEN '{t_ini_bd}' AND '{t_fin_bd}' ORDER BY TIEMPO"
        q_bd_sp   = f"SELECT * FROM Hornos_2_Curvado_TemperaturaSetpoint WHERE TIEMPO BETWEEN '{t_ini_bd}' AND '{t_fin_bd}' ORDER BY TIEMPO"
        print(f"\n[DEBUG] Bending Control Query: {q_bd_ctrl}")
        print(f"[DEBUG] Bending Setpoint Query: {q_bd_sp}")
        
        df_bd_ctrl = SqlUtilities.get_database_mtto(q_bd_ctrl)
        df_bd_sp   = SqlUtilities.get_database_mtto(q_bd_sp)
        print(f"[DEBUG] Bending Results -> Control: {len(df_bd_ctrl)} rows, Setpoint: {len(df_bd_sp)} rows")

        # Preheat (PC3)
        q_ph_ctrl = f"SELECT * FROM Hornos_2_PC3_TemperaturaControl WHERE TIEMPO BETWEEN '{t_ini_ph}' AND '{t_fin_ph}' ORDER BY TIEMPO"
        q_ph_sp   = f"SELECT * FROM Hornos_2_PC3_TemperaturaSetpoint WHERE TIEMPO BETWEEN '{t_ini_ph}' AND '{t_fin_ph}' ORDER BY TIEMPO"
        print(f"\n[DEBUG] Preheat Control Query: {q_ph_ctrl}")
        print(f"[DEBUG] Preheat Setpoint Query: {q_ph_sp}")
        
        df_ph_ctrl = SqlUtilities.get_database_mtto(q_ph_ctrl)
        df_ph_sp   = SqlUtilities.get_database_mtto(q_ph_sp)
        print(f"[DEBUG] Preheat Results -> Control: {len(df_ph_ctrl)} rows, Setpoint: {len(df_ph_sp)} rows\n")

        return jsonify({
            'success': True,
            'is_dummy': False,
            'preheat': {
                'labels':   get_labels(df_ph_ctrl),
                'control':  get_vals(df_ph_ctrl),
                'setpoint': get_vals(df_ph_sp)
            },
            'bending': {
                'labels':   get_labels(df_bd_ctrl),
                'control':  get_vals(df_bd_ctrl),
                'setpoint': get_vals(df_bd_sp)
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

#---CONFIG---
ROBOFLOW_API_KEY = "DTjjEXbFlgaVAQiTA8Ys" #Clave de API proporcionada
MODEL_ID_TIZAS = "horno2/8"          #ID del modelo para tizas
MODEL_ID_RESISTENCIAS = "muletillas-horno-2/1"        #ID del modelo para resistencias
#------------

#Inicializar Analizadores
analyzers = {}
init_errors = {}

print(f"Initializing Roboflow Analyzers with API Key: {ROBOFLOW_API_KEY}...")

#---1. Inicializar Sistema de Mapeo (Tizas)---
#ChalkMappingSystem lee oven_config.json y carga el modelo adecuado de una vez.
chalk_mapper = ChalkMappingSystem(method='roboflow', api_key=ROBOFLOW_API_KEY)
analyzers['tizas'] = chalk_mapper.analyzer

#---2. Resistencias (Modelo Diferente)---
try:
    print(f"Loading Resistencias Model: {MODEL_ID_RESISTENCIAS}...")
    analyzers['resistencias'] = RoboflowAnalyzer(api_key=ROBOFLOW_API_KEY, model_id=MODEL_ID_RESISTENCIAS)
    #Nota: El modelo de resistencias no suele necesitar MiDaS para profundidad
except Exception as e:
    print(f"Error initializing Resistencias model: {e}")
    analyzers['resistencias'] = None
    init_errors['resistencias'] = str(e)


@app.route('/')
def index():
    return render_template('mobile.html')

@app.route('/simulator')
def simulator():
    return render_template('simulator.html')

@app.route('/get_config')
def get_config():
    return jsonify(chalk_mapper.config)

@app.route('/save_config', methods=['POST'])
def save_config():
    try:
        data = request.json
        if not data or 'control_params' not in data:
            return jsonify({'success': False, 'error': 'No control_params provided'})
            
        old_model = chalk_mapper.config['control_params'].get('depth_model_type')
        chalk_mapper.config['control_params'].update(data['control_params'])
        new_model = chalk_mapper.config['control_params'].get('depth_model_type')
        
        # Reinicializar motor si cambió el modelo
        if old_model != new_model and analyzers.get('tizas'):
            analyzers['tizas'].initialize_depth_engine(model_type=new_model)
            
        with open('oven_config.json', 'w', encoding='utf-8') as f:
            json.dump(chalk_mapper.config, f, indent=4)
            
        return jsonify({'success': True, 'message': 'Calibración guardada permanentemente.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/analyze', methods=['POST'])
def analyze():
    #Recargar configuración del horno automáticamente
    chalk_mapper.reload_config()
    
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({'success': False, 'error': 'No image data received'})

        image_data = data['image']
        
        if image_data == "data:,":
            return jsonify({'success': False, 'error': 'Empty image data (Camera not ready?)'})

        #Selección de analizador según el modo
        mode = data.get('mode', 'tizas') #Por defecto tizas
        analyzer = analyzers.get(mode)
        
        if not analyzer:
             error_detail = init_errors.get(mode, "Unknown error")
             return jsonify({
                 'success': False, 
                 'error': f"El modelo '{mode}' asignado no se encuentra inicializado. Error: {error_detail}"
             })

        #Decodificación de Base64
        if "," in image_data:
            header, encoded = image_data.split(",", 1)
        else:
            encoded = image_data

        decoded = base64.b64decode(encoded)
        nparr = np.frombuffer(decoded, np.uint8)

        if nparr.size == 0:
            return jsonify({'success': False, 'error': 'Empty image buffer'})

        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'success': False, 'error': 'Failed to decode image'})

        #--- PRE-PROCESAMIENTO: Rotación para Resistencias ---
        # Si el usuario rota el celular 90° a la derecha (Landscape), 
        # rotamos la imagen 90° horario para que el modelo la vea en Vertical (Portrait).
        if mode == 'resistencias':
             frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        #--- LOGGING PARAMS ---
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        lote_num = data.get('lote_number', '01')
        camera_id = data.get('camera_id', 'CAM_PILOTO')

        #LOGGING: Guardar captura para dataset o depuración
        try:
            # Nombre de archivo solicitado: fecha_hora_numero_camara
            # Ejemplo: 20240304_110500_01_CAM_IZQ.jpg
            filename = f"{timestamp}_{lote_num}_{camera_id}.jpg"

            # Selección de carpeta destino según el modo
            subfolder = "captures_muletillas" if mode == 'resistencias' else "captures"
            log_path = os.path.join(os.getcwd(), "logs", subfolder)
            os.makedirs(log_path, exist_ok=True)
            cv2.imwrite(os.path.join(log_path, filename), frame)
        except Exception as log_e:
            print(f"Error logging image: {log_e}")

        #---ACTUALIZAR PARÁMETROS DE CÁMARA---
        dist_mm_val = data.get('distance_mm', '1000') 
        focal_len_val = data.get('focal_len', '4.3')
        sensor_h_val = data.get('sensor_h', '4.0')
        depth_factor_val = data.get('depth_calibration_factor', '1.0')
        depth_bias_val = data.get('depth_bias_mm', '0.0')
        
        view_depth = data.get('view_depth', False)
        camera_id = data.get('camera_id', 'CAM_PILOTO')
        task_type = data.get('task_type', 'resistencias' if mode == 'resistencias' else 'general')
        
        try:
            dist_mm = float(dist_mm_val)
            f_len = float(focal_len_val)
            s_h = float(sensor_h_val)
            d_factor = float(depth_factor_val)
            d_bias = float(depth_bias_val)
            m_offset = float(data.get('metrology_offset_px', 0.0))
            
            #1. Actualizar analizador (Hardware y Distancia)
            max_z = chalk_mapper.config['control_params'].get('max_depth_limit_mm', 2337.0)
            analyzer.set_camera_params(distance_mm=dist_mm, focal_length_mm=f_len, sensor_height_mm=s_h, max_depth_limit_mm=max_z)
            analyzer.depth_bias_mm = d_bias
            analyzer.depth_factor = d_factor
            analyzer.metrology_offset_px = m_offset
            analyzer.use_fixed_depth = data.get('use_fixed_depth', False)
            analyzer.use_background_anchoring = data.get('use_bg_anchor', False)
            
            # Modo de Posicionamiento Estático (Reglas de Cliente)
            pos_mode = data.get('pos_mode', 'IA') # IA, HORIZONTAL, VERTICAL
            analyzer.pos_mode = pos_mode
            analyzer.camera_id = camera_id
            analyzer.use_pos_rules = data.get('use_pos_rules', False)
            
            # Cargar reglas y umbral de confianza (Prioridad: Request > Config > Default)
            control_config = chalk_mapper.config.get('control_params', {})
            analyzer.position_rules = control_config.get('position_rules', {})
            
            conf_thresh = data.get('ai_confidence_threshold', control_config.get('ai_confidence_threshold', 0.7))
            analyzer.update_control_params(ai_confidence_threshold=conf_thresh)
            
            mode_str = "FIXED" if analyzer.use_fixed_depth else ("AUTO-FONDO" if analyzer.use_background_anchoring else "IA AUTÓNOMA")
            print(f"Calibration Mode: {mode_str} | Distance: {dist_mm}mm")
            
            #2. Actualizar calibración del mapeador global (Para esta ejecución)
            chalk_mapper.config['control_params']['depth_calibration_factor'] = d_factor
            chalk_mapper.config['control_params']['depth_bias_mm'] = d_bias
            chalk_mapper.config['control_params']['shutdown_untracked_zones'] = data.get('shutdown_untracked', False)
            
            # Modo de Posicionamiento Estático (Reglas de Cliente)
            pos_mode = data.get('pos_mode', 'IA') # IA, HORIZONTAL, VERTICAL
            
        except Exception as e:
            print(f"Error parseando parametros: {e}")

        validation_dt = None
        try:
             val = data.get('validation_dt')
             if val is not None:
                 validation_dt = float(val)
                 print(f"Modo Validación Manual: dt={validation_dt}s")
        except ValueError:
            pass

        #--- EJECUTAR ANÁLISIS COMÚN (Detección de Objetos en el Frame) ---
        res_img = analyzer.analyze(frame, task_type=task_type, view_depth=view_depth, validation_dt=validation_dt)

        #Lógica de Mapeo (Si se está en modo tizas y no solo viendo profundidad)
        msg = ""
        off_switches = []
        if mode == 'tizas' and not view_depth:
            #Procesamiento de la escena para obtener coordenadas y decisiones
            h, w = frame.shape[:2]
            
            if view_depth:
                # Si estamos viendo profundidad, no ejecutamos lógica de switches para evitar errores de desempaquetado
                off_switches = []
                target_setpoint = 600
                cooling_mode = False
                global_chalks = []
                reflections_data = []
            else:
                #Construcción de datos de tizas para el mapeo
                chalks_data = []
                if hasattr(analyzer, 'detections') and analyzer.detections:
                    for i, det in enumerate(analyzer.detections):
                        cnt = det.get('contour')
                        if cnt is None: continue
                        M = cv2.moments(cnt)
                        cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                        cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                        z_depth = float(det.get('z_depth', 0.0))
                        chalks_data.append({
                            'id': i+1, 
                            'x_map': float(cx/w), 
                            'z_mm': z_depth, #Requerido por la lógica de balanceo
                            'y_map': float(min(z_depth/2000.0, 1.0))
                        })
                
                #Construcción de datos de reflejos (distancias entre tizas)
                reflections_data = []
                if hasattr(analyzer, 'distances'):
                    for idx1, idx2, dist_px, p1, p2 in analyzer.distances:
                        dist_mm = float(analyzer.get_mm_distance_for_pair(dist_px, idx1, idx2, frame.shape))
                        reflections_data.append({
                            'pair': (int(idx1), int(idx2)),
                            'dist_mm': dist_mm
                        })
    
                #Determinación de resistencias a apagar usando lógica de balanceo y arribo
                off_switches, status_msg, global_chalks, extra_data = chalk_mapper.determine_switches_to_off(
                    chalks_data, reflections_data, camera_id=camera_id, pos_mode=pos_mode, validation_dt=validation_dt
                )
                msg = status_msg
                target_setpoint = extra_data.get('target_setpoint', 600)
                # El setpoint ya viene determinado por la lógica de chalk_mapper.determine_switches_to_off 
                # incluyendo la nueva lógica de IMPULSO/FRENADO.
                pass

                cooling_mode = extra_data.get('cooling_mode', False)
                target_setpoint = extra_data.get('target_setpoint', 600)
        
        # --- NUEVA LÓGICA INDEPENDIENTE PARA RESISTENCIAS ---
        resistencia_msg = ""
        resistencia_detections = []
        if mode == 'resistencias':
             # Ejecutar el análisis específico (sin tocar el mapeador de tizas)
             # res_img ya fue generado arriba
             resistencia_detections = [det.get('class', 'Unknown') for det in getattr(analyzer, 'detections', [])]
             on_count = sum(1 for s in resistencia_detections if "ON" in s.upper())
             off_count = sum(1 for s in resistencia_detections if "OFF" in s.upper())
             resistencia_msg = f"Detectado: {len(resistencia_detections)} Muletillas. (ON: {on_count}, OFF: {off_count})"
             
             # IMPORTANTE: No tocamos off_switches ni target_setpoint, devolvemos los últimos conocidos 
             # de la lógica de tizas para que el usuario siga viendo su mapa.
             if 'status_msg' not in locals(): # Si no venimos de procesar tizas en este frame
                 off_switches, status_msg, global_chalks, extra_data = chalk_mapper.get_last_state()
                 target_setpoint = extra_data.get('target_setpoint', 600)
                 cooling_mode = extra_data.get('cooling_mode', False)
        elif mode != 'tizas':
            # Caso para cualquier otro modo que no sea tizas ni resistencias
            off_switches = []
            target_setpoint = 600
            cooling_mode = False
            global_chalks = []


        #Obtención de mensaje de resultado consolidado
        final_display_msg = resistencia_msg if mode == 'resistencias' else (status_msg if 'status_msg' in locals() else "No se detectaron tizas.")
        
        if not final_display_msg and getattr(analyzer, 'distances', None):
             dist_px = analyzer.distances[0][2]
             dist_mm_res = analyzer.pixels_to_mm(dist_px, frame.shape)
             final_display_msg = f"Tiza detectada a {dist_mm_res:.1f} mm."

        #Decodificación de resultado a Base64
        _, buffer = cv2.imencode('.jpg', res_img)
        result_b64 = base64.b64encode(buffer).decode('utf-8')
        
        #LOGGING: Guardar imagen PROCESADA (con dibujos de detecciones y distancias)
        try:
            # Selección de carpeta destino según el modo
            subfolder_proc = "captures_muletillas_processed" if mode == 'resistencias' else "captures_processed"
            processed_log_path = os.path.join(os.getcwd(), "logs", subfolder_proc)
            os.makedirs(processed_log_path, exist_ok=True)
            
            # Prefijo dinámico para identificar rápido muletillas
            proc_prefix = "muletilla_" if mode == 'resistencias' else "proc_"
            proc_filename = f"{proc_prefix}{timestamp}_{lote_num}_{camera_id}.jpg"
            cv2.imwrite(os.path.join(processed_log_path, proc_filename), res_img)
        except Exception as log_proc_e:
            print(f"Error logging processed image: {log_proc_e}")
        
        #Obtención de mapa de profundidad si está disponible
        depth_b64 = None
        if analyzer.depth_engine is not None:
             depth_img = analyzer.get_depth_map_image(target_shape=frame.shape, original_image=frame)
             if depth_img is not None:
                  _, d_buffer = cv2.imencode('.jpg', depth_img)
                  depth_b64 = base64.b64encode(d_buffer).decode('utf-8')
                  
                  #LOGGING: Guardar MAPA DE PROFUNDIDAD
                  try:
                      depth_log_path = os.path.join(os.getcwd(), "logs", "depth_maps")
                      os.makedirs(depth_log_path, exist_ok=True)
                      depth_filename = f"depth_{timestamp}_{lote_num}_{camera_id}.jpg"
                      cv2.imwrite(os.path.join(depth_log_path, depth_filename), depth_img)
                  except Exception as log_depth_e:
                      print(f"Error logging depth map: {log_depth_e}")
        
        return jsonify({
            'success': True,
            'image': f"data:image/jpeg;base64,{result_b64}",
            'depth_image': f"data:image/jpeg;base64,{depth_b64}" if depth_b64 else None,
            'message': final_display_msg,
            'status_msg': status_msg, # Para el grid de resistencias (siempre presente)
            'off_switches': off_switches,
            'target_setpoint': target_setpoint,
            'cooling_mode': cooling_mode,
            'detections': resistencia_detections if mode == 'resistencias' else [d['class'] for d in getattr(analyzer, 'detections', [])],
            'is_resistance_mode': (mode == 'resistencias'),
            'reflections': reflections_data if 'reflections_data' in locals() else [],
            'global_chalks': global_chalks if 'global_chalks' in locals() else [],
            'oven_config': chalk_mapper.config['resistors'],
            'camera_config': chalk_mapper.config['cameras'],
            'full_config': chalk_mapper.config,
            'active_camera': camera_id
        })

    except Exception as e:
        print(f"Error processing: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/reset_mapping', methods=['POST'])
def reset_mapping():
    try:
        chalk_mapper.reset_memory()
        return jsonify({'success': True, 'message': 'Memoria del mapa reiniciada correctamente.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/sim_folders', methods=['GET'])
def sim_folders():
    sim_data_path = os.path.join(os.getcwd(), 'logs', 'sim_data')
    os.makedirs(sim_data_path, exist_ok=True)
    
    folders = []
    try:
        for f in os.listdir(sim_data_path):
            f_path = os.path.join(sim_data_path, f)
            if os.path.isdir(f_path):
                images = [img for img in os.listdir(f_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                prefixes = set()
                for img in images:
                    name_without_ext = img.rsplit('.', 1)[0]
                    # Attempt to extract prefix: 'seq01_CAM_IZQ' -> 'seq01'
                    parts = name_without_ext.split('_CAM_')
                    if len(parts) > 1:
                        prefixes.add(parts[0])
                    else:
                        # Fallback simply to the name
                        prefixes.add(name_without_ext)
                if prefixes:
                    folders.append({
                        'name': f,
                        'count': len(prefixes),
                        'prefixes': sorted(list(prefixes))
                    })
        return jsonify({'success': True, 'folders': folders})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/analyze_sim_frame', methods=['POST'])
def analyze_sim_frame():
    try:
        data = request.json
        folder = data.get('folder')
        prefix = data.get('prefix')
        delta_t = data.get('delta_t', 120)
        pos_mode = data.get('pos_mode', 'IA')
        reset = data.get('reset', False)
        
        if reset:
            chalk_mapper.reset_memory()
            
        sim_data_path = os.path.join(os.getcwd(), 'logs', 'sim_data', folder)
        cams = ['CAM_IZQ', 'CAM_CEN', 'CAM_DER']
        results = {}
        
        global_status_msg = "ESPERANDO TIZAS..."
        global_off_switches = []
        global_target_setpoint = 600
        global_chalk_data = []
        
        chalk_mapper.reload_config()
        analyzer = analyzers.get('tizas')
        
        if not analyzer:
             return jsonify({'success': False, 'error': 'Analyzer Tizas not initialized'})
             
        for cam in cams:
            img_path = None
            for ext in ['.jpg', '.jpeg', '.png']:
                p = os.path.join(sim_data_path, f"{prefix}_CAM_{cam.split('_')[1]}{ext}")
                if os.path.exists(p):
                    img_path = p
                    break
                # fallback for just prefix_cam
                p2 = os.path.join(sim_data_path, f"{prefix}_{cam}{ext}")
                if os.path.exists(p2):
                    img_path = p2
                    break
                    
            if img_path:
                frame = cv2.imread(img_path)
                if frame is not None:
                    # Update camera params briefly (using existing setup)
                    analyzer.camera_id = cam
                    analyzer.pos_mode = pos_mode
                    control_config = chalk_mapper.config.get('control_params', {})
                    analyzer.position_rules = control_config.get('position_rules', {})
                    analyzer.use_pos_rules = (pos_mode != 'IA')
                    
                    res_img = analyzer.analyze(frame, task_type='general', view_depth=False, validation_dt=delta_t)
                    
                    chalks_data = []
                    h, w = frame.shape[:2]
                    if hasattr(analyzer, 'detections') and analyzer.detections:
                        for i, det in enumerate(analyzer.detections):
                            cnt = det.get('contour')
                            if cnt is None: continue
                            M = cv2.moments(cnt)
                            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                            z_depth = float(det.get('z_depth', 0.0))
                            chalks_data.append({
                                'id': i+1, 
                                'x_map': float(cx/w), 
                                'z_mm': z_depth, 
                                'y_map': float(min(z_depth/2000.0, 1.0))
                            })
                    
                    reflections_data = []
                    if hasattr(analyzer, 'distances'):
                        for idx1, idx2, dist_px, p1, p2 in analyzer.distances:
                            dist_mm_val = float(analyzer.get_mm_distance_for_pair(dist_px, idx1, idx2, frame.shape))
                            reflections_data.append({
                                'pair': (int(idx1), int(idx2)),
                                'dist_mm': dist_mm_val
                            })
                    
                    off_switches, status_msg, global_chalks, extra_data = chalk_mapper.determine_switches_to_off(
                        chalks_data, reflections_data, camera_id=cam, pos_mode=pos_mode, validation_dt=delta_t
                    )
                    
                    _, buffer = cv2.imencode('.jpg', res_img)
                    results[cam] = base64.b64encode(buffer).decode('utf-8')
                    
                    global_status_msg = status_msg
                    global_off_switches = off_switches
                    global_target_setpoint = extra_data.get('target_setpoint', 600)
                    global_chalk_data = global_chalks

        return jsonify({
            'success': True,
            'images': results,
            'status_msg': global_status_msg,
            'off_switches': global_off_switches,
            'target_setpoint': global_target_setpoint,
            'global_chalks': global_chalk_data,
            'oven_config': chalk_mapper.config['resistors'],
            'camera_config': chalk_mapper.config['cameras'],
            'full_config': chalk_mapper.config
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    #Ejecución en 192.168.2.112:3301 con HTTPS para acceso LAN móvil
    print("Starting Mobile API at https://192.168.2.112:3301")
    print("IMPORTANTE: Aceptar la advertencia de seguridad en el navegador de tu celular (Certificado Autofirmado) para poder usar la cámara.")
    app.run(host='192.168.2.112', port=3301, debug=True, ssl_context='adhoc')
