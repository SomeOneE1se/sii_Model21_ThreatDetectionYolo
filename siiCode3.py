import  streamlit as st
from    PIL import Image
import  torch
from    ultralytics import YOLO
from    huggingface_hub import hf_hub_download
import  numpy as np
import  cv2
import  tempfile
import  os
import  pandas as pd
from    datetime import datetime
import  time
from    io import BytesIO
import  base64
from    collections import defaultdict

# Настройка страницы Streamlit
st.set_page_config(
    layout="wide",
    page_title="Поиск оружия в толпе",
    page_icon="🔫"
)

# Инициализация session state для хранения данных
if 'detection_history' not in st.session_state:
    st.session_state.detection_history = []
if 'frame_count' not in st.session_state:
    st.session_state.frame_count = 0
if 'session_start_time' not in st.session_state:
    st.session_state.session_start_time = datetime.now()

# Заголовок приложения
st.title("Детектор оружия ")
st.markdown("Загрузите изображение, видео или включите веб-камеру для поиска оружия.")

# --- Загрузка модели ---
@st.cache_resource
def load_model():
    """Загружает модель YOLO из Hugging Face и кэширует ее."""
    with st.spinner("Загружаем модель YOLOv8... Пожалуйста, подождите."):
        try:
            model_path = hf_hub_download(
                repo_id="Subh775/Threat-Detection-YOLOv8n",
                filename="weights/best.pt"
            )
            model = YOLO(model_path)
            
            if torch.cuda.is_available():
                device = 0
                device_name = "CUDA (NVIDIA GPU)"
            elif torch.backends.mps.is_available():
                device = 'mps'
                device_name = "MPS (Apple Silicon)"
            else:
                device = 'cpu'
                device_name = "CPU"
            
            model.to(device)
            class_names = model.names
            st.success(f"Модель загружена (устройство: {device_name})")
            return model, class_names
        except Exception as e:
            st.error(f"Ошибка загрузки модели: {str(e)}")
            st.stop()

model, class_names = load_model()

# --- Функции для работы с данными ---
def create_excel_report(data):
    """Создает Excel файл с отчетом о детекциях."""
    if not data:
        return None
    
    df = pd.DataFrame(data)
    
    # Создаем сводную таблицу
    summary = df.groupby(['source_type', 'class_name']).agg({
        'confidence': ['count', 'mean', 'max'],
        'timestamp': 'min'
    }).round(4)
    
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Все детекции', index=False)
        
        # Добавляем сводку
        summary_df = df.groupby(['source_type', 'class_name']).size().reset_index(name='count')
        pivot_df = summary_df.pivot(index='class_name', columns='source_type', values='count').fillna(0)
        pivot_df.to_excel(writer, sheet_name='Сводка по классам')
        
        # Статистика по времени
        time_stats = df.groupby(df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')).size().reset_index(name='detections')
        time_stats.columns = ['Время', 'Количество детекций']
        time_stats.to_excel(writer, sheet_name='Временная статистика', index=False)
    
    return output.getvalue()

def add_detection_to_history(source_type, source_name, frame_number, class_name, confidence, bbox=None):
    """Добавляет запись о детекции в историю."""
    detection_record = {
        'timestamp': datetime.now(),
        'source_type': source_type,
        'source_name': source_name,
        'frame_number': frame_number,
        'class_name': class_name,
        'confidence': float(confidence),
        'bbox': str(bbox) if bbox else None
    }
    st.session_state.detection_history.append(detection_record)

def process_frame_for_detections(results, source_type, source_name, frame_number):
    """Обрабатывает результаты детекции для одного кадра."""
    if results[0].boxes is not None:
        boxes = results[0].boxes
        classes = boxes.cls.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        bboxes = boxes.xyxy.cpu().numpy()
        
        for cls_id, conf, bbox in zip(classes, confidences, bboxes):
            cls_id_int = int(cls_id)
            class_name = class_names.get(cls_id_int, f"Unknown_{cls_id_int}")
            
            # Проверяем, является ли это оружием
            class_lower = class_name.lower()
            is_weapon = any(keyword in class_lower for keyword in ['gun', 'pistol', 'knife', 'пистолет', 'нож'])
            
            if is_weapon or conf > 0.5:  # Сохраняем все уверенные детекции
                add_detection_to_history(
                    source_type, source_name, frame_number,
                    class_name, conf, bbox.tolist()
                )

def count_detections_in_frame(results, class_names_dict):
    """Подсчитывает детекции в текущем кадре."""
    counts = defaultdict(lambda: {"count": 0, "max_conf": 0.0})
    
    if results[0].boxes is not None:
        detected_classes = results[0].boxes.cls.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        for cls_id, conf in zip(detected_classes, confidences):
            cls_id_int = int(cls_id)
            class_name = class_names_dict.get(cls_id_int, f"Unknown_{cls_id_int}")
            
            counts[class_name]["count"] += 1
            counts[class_name]["max_conf"] = max(counts[class_name]["max_conf"], conf)
    
    return dict(counts)

# --- Боковая панель с настройками ---
with st.sidebar:
    st.header("Настройки")
    
    # Выбор режима работы
    mode = st.radio(
        "Режим работы:",
        ["Изображение", "Видеофайл", "Веб-камера"],
        help="Выберите источник данных для анализа"
    )
    
    st.divider()
    
    # Настройки детекции
    conf_threshold = st.slider(
        "Порог уверенности",
        min_value=0.1, max_value=1.0, value=0.25, step=0.05
    )
    
    iou_threshold = 0.45
    
    # Настройки для видео и веб-камеры
    if mode in ["Видеофайл", "Веб-камера"]:
        process_every_n_frames = st.slider(
            "Обрабатывать каждый N-й кадр",
            min_value=1, max_value=10, value=2,
            help="Пропуск кадров для ускорения обработки"
        )
        
        if mode == "Веб-камера":
            max_frames = st.number_input(
                "Макс. количество кадров (0 = без ограничений)",
                min_value=0, value=100, step=50
            )
    
    st.divider()
    
    # Экспорт данных
    st.header("Экспорт данных")
    
    if st.button("Скачать отчет в Excel", use_container_width=True):
        if st.session_state.detection_history:
            excel_data = create_excel_report(st.session_state.detection_history)
            if excel_data:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                st.download_button(
                    label="Сохранить Excel файл",
                    data=excel_data,
                    file_name=f"weapon_detection_report_{timestamp}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
        else:
            st.warning("Нет данных для экспорта")
    
    if st.button("Очистить историю", use_container_width=True):
        st.session_state.detection_history = []
        st.session_state.frame_count = 0
        st.session_state.session_start_time = datetime.now()
        st.success("История очищена")

# --- Основная область ---
tab1, tab2 = st.tabs(["Анализ", "Статистика"])

with tab1:
    if mode == "Изображение":
        uploaded_file = st.file_uploader(
            "Выберите изображение...",
            type=["jpg", "jpeg", "png", "webp", "bmp"]
        )
        
        if uploaded_file is not None:
            col1, col2 = st.columns(2)
            original_image = Image.open(uploaded_file)
            
            with col1:
                st.subheader("Исходное изображение")
                st.image(original_image, use_container_width=True)
            
            with col2:
                st.subheader("Результат анализа")
                
                with st.spinner("Анализ..."):
                    results = model.predict(
                        original_image,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        verbose=False
                    )
                    
                    # Обработка результатов
                    process_frame_for_detections(results, "image", uploaded_file.name, 1)
                    
                    annotated_image = results[0].plot()
                    annotated_image_rgb = annotated_image[..., ::-1]
                    st.image(annotated_image_rgb, use_container_width=True)
                    
                    # Подсчет в текущем кадре
                    detection_counts = count_detections_in_frame(results, class_names)
                    
                    st.divider()
                    
                    if detection_counts:
                        threat_found = False
                        for class_name, data in detection_counts.items():
                            class_lower = class_name.lower()
                            if any(kw in class_lower for kw in ['gun', 'pistol', 'knife', 'пистолет', 'нож']):
                                threat_found = True
                                break
                        
                        if threat_found:
                            st.error("**ОБНАРУЖЕНА УГРОЗА!**")
                        else:
                            st.success("Опасные предметы не обнаружены")
                        
                        # Показываем все детекции
                        for class_name, data in detection_counts.items():
                            emoji = "" if 'gun' in class_name.lower() else "" if 'knife' in class_name.lower() else ""
                            st.metric(
                                f"{emoji} {class_name}",
                                f"{data['count']} шт.",
                                f"Уверенность: {data['max_conf']:.2%}"
                            )

    elif mode == "Видеофайл":
        uploaded_video = st.file_uploader(
            "Выберите видеофайл...",
            type=["mp4", "avi", "mov", "mkv"]
        )
        
        if uploaded_video is not None:
            # Сохраняем видео во временный файл
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_video.read())
            
            # Создаем контейнеры для отображения
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("Обработка видео")
                video_placeholder = st.empty()
            
            with col2:
                st.subheader("Текущие детекции")
                metrics_placeholder = st.empty()
                progress_bar = st.progress(0)
                status_text = st.empty()
            
            if st.button("▶️ Начать обработку видео", use_container_width=True):
                cap = cv2.VideoCapture(tfile.name)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                
                frame_count = 0
                processed_frames = 0
                
                st.info(f"Всего кадров: {total_frames}, FPS: {fps}")
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_count += 1
                    
                    # Обрабатываем каждый N-й кадр
                    if frame_count % process_every_n_frames == 0:
                        processed_frames += 1
                        
                        # Конвертируем BGR в RGB
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        
                        # Детекция
                        results = model.predict(
                            frame_rgb,
                            conf=conf_threshold,
                            iou=iou_threshold,
                            verbose=False
                        )
                        
                        # Сохраняем в историю
                        process_frame_for_detections(
                            results, "video", uploaded_video.name, frame_count
                        )
                        
                        # Рисуем на кадре
                        annotated_frame = results[0].plot()
                        annotated_frame_rgb = annotated_frame[..., ::-1]
                        
                        # Отображаем
                        video_placeholder.image(annotated_frame_rgb, use_container_width=True)
                        
                        # Обновляем метрики
                        detection_counts = count_detections_in_frame(results, class_names)
                        with metrics_placeholder.container():
                            if detection_counts:
                                for class_name, data in detection_counts.items():
                                    st.metric(
                                        class_name,
                                        f"{data['count']} шт.",
                                        f"{data['max_conf']:.2%}"
                                    )
                            else:
                                st.info("Нет детекций")
                    
                    # Прогресс
                    progress = frame_count / total_frames
                    progress_bar.progress(progress)
                    status_text.text(f"Обработано кадров: {frame_count}/{total_frames} (анализ каждого {process_every_n_frames}-го)")
                
                cap.release()
                os.unlink(tfile.name)
                
                st.success(f"Обработка завершена! Проанализировано {processed_frames} кадров.")
                
                # Показываем итоговую статистику
                st.subheader("Итоговая статистика по видео")
                video_detections = [d for d in st.session_state.detection_history if d['source_name'] == uploaded_video.name]
                if video_detections:
                    df_video = pd.DataFrame(video_detections)
                    st.dataframe(df_video[['timestamp', 'frame_number', 'class_name', 'confidence']])

    else:  # Веб-камера
        st.subheader("Веб-камера")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            camera_placeholder = st.empty()
        
        with col2:
            metrics_placeholder = st.empty()
            stats_placeholder = st.empty()
        
        run_camera = st.checkbox("Включить веб-камеру")
        
        if run_camera:
            cap = cv2.VideoCapture(0)  # 0 - первая камера
            
            frame_count = 0
            fps_display = st.empty()
            last_time = time.time()
            
            while run_camera:
                ret, frame = cap.read()
                if not ret:
                    st.error("Не удалось получить кадр с камеры")
                    break
                
                frame_count += 1
                
                # Обрабатываем каждый N-й кадр
                if frame_count % process_every_n_frames == 0:
                    # Конвертируем BGR в RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Детекция
                    results = model.predict(
                        frame_rgb,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        verbose=False
                    )
                    
                    # Сохраняем в историю
                    process_frame_for_detections(
                        results, "webcam", "Camera", frame_count
                    )
                    
                    # Рисуем на кадре
                    annotated_frame = results[0].plot()
                    annotated_frame_rgb = annotated_frame[..., ::-1]
                    
                    # Добавляем информацию на кадр
                    cv2.putText(
                        annotated_frame_rgb,
                        f"Frame: {frame_count}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
                    
                    # Отображаем
                    camera_placeholder.image(annotated_frame_rgb, channels="RGB", use_container_width=True)
                    
                    # Обновляем метрики
                    detection_counts = count_detections_in_frame(results, class_names)
                    with metrics_placeholder.container():
                        st.subheader("Текущие детекции")
                        if detection_counts:
                            for class_name, data in detection_counts.items():
                                emoji = "⚠" if any(kw in class_name.lower() for kw in ['gun', 'knife']) else ""
                                st.metric(
                                    f"{emoji} {class_name}",
                                    f"{data['count']}",
                                    f"{data['max_conf']:.2%}"
                                )
                        else:
                            st.info("Нет детекций")
                
                # FPS счетчик
                current_time = time.time()
                fps = 1 / (current_time - last_time)
                last_time = current_time
                fps_display.text(f"FPS: {fps:.1f} | Кадр: {frame_count}")
                
                # Проверка лимита кадров
                if max_frames > 0 and frame_count >= max_frames:
                    break
            
            cap.release()
            st.success(f"Захват завершен. Обработано {frame_count} кадров.")

with tab2:
    st.header("Статистика сессии")
    
    if st.session_state.detection_history:
        df = pd.DataFrame(st.session_state.detection_history)
        
        # Основные метрики
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Всего детекций", len(df))
        with col2:
            st.metric("Уникальных классов", df['class_name'].nunique())
        with col3:
            st.metric("Длительность сессии", 
                     str(datetime.now() - st.session_state.session_start_time).split('.')[0])
        with col4:
            avg_conf = df['confidence'].mean() if not df.empty else 0
            st.metric("Средняя уверенность", f"{avg_conf:.2%}")
        
        st.divider()
        
        # Графики и таблицы
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Распределение по классам")
            class_counts = df['class_name'].value_counts()
            st.bar_chart(class_counts)
        
        with col2:
            st.subheader("Уверенность детекций")
            if not df.empty:
                st.scatter_chart(df[['timestamp', 'confidence']].set_index('timestamp'))
        
        # Детальная таблица
        st.subheader("История детекций")
        st.dataframe(
            df[['timestamp', 'source_type', 'class_name', 'confidence', 'frame_number']],
            use_container_width=True
        )
        
    else:
        st.info("Нет данных для отображения. Загрузите изображение или видео для начала анализа.")

# --- Футер ---
st.divider()
st.markdown("""
### Возможности приложения:
- **Изображения**:  Загрузка и анализ одиночных изображений
- **Видео**:        Обработка видеофайлов с настраиваемой частотой кадров
- **Веб-камера**:   Работа в реальном времени с веб-камеры
- **Excel отчет**:  Экспорт всех детекций с детальной статистикой
""")