import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import time
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFont
import numpy as np
import os
import glob
import math

from src.core.face_recognition import FaceRecognition
from src.core.voice_recognition import VoiceRecognition
from src.data.database import DatabaseManager

class RegisterTab:
    def __init__(self, parent):
        self.parent = parent
        self.frame = ttk.Frame(parent)
        
        self.face_recognition = FaceRecognition()
        self.voice_recognition = VoiceRecognition()
        self.database = DatabaseManager()
        
        self.camera_active = False
        self.cap = None
        self.current_frame = None
        self.face_frames = []
        self.target_sentence = ""
        self.recorded_sentence = ""
        self.recognized_text = ""
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Load font tiếng Việt
        try:
            font_paths = [
                "src/data/Arial.ttf",
                "Arial.ttf",
                "arial.ttf",
                "C:/Windows/Fonts/arial.ttf",
            ]
            
            self.font = None
            for font_path in font_paths:
                try:
                    if os.path.exists(font_path):
                        self.font = ImageFont.truetype(font_path, 20)
                        print(f"✅ Đã load font: {font_path}")
                        break
                except:
                    continue
            
            if self.font is None:
                print("⚠️ Sử dụng font mặc định")
                self.font = ImageFont.load_default()
                
        except Exception as e:
            print(f"⚠️ Lỗi khi load font: {e}")
            self.font = ImageFont.load_default()
        
        self.capture_zone = {
            'center_x': 320,
            'center_y': 240,
            'width': 280,
            'height': 360,
            'thickness': 4
        }
        
        self.guide_messages = {
            'too_left': "DI CHUYỂN SANG PHẢI",
            'too_right': "DI CHUYỂN SANG TRÁI", 
            'too_up': "DI CHUYỂN XUỐNG DƯỚI",
            'too_down': "DI CHUYỂN LÊN TRÊN",
            'too_close': "LÙI RA XA",
            'too_far': "TIẾN LẠI GẦN",
            'perfect': "VỪA KHUNG"
        }
        
        self.face_in_oval = False
        
        self.setup_ui()
        
    def setup_ui(self):
        # Tiêu đề chính
        title_label = ttk.Label(self.frame, text="ĐĂNG KÝ NGƯỜI DÙNG", 
                               font=("Arial", 16, "bold"))
        title_label.pack(pady=10)
        
        # Tạo frame chính chia làm 2 cột
        main_container = ttk.Frame(self.frame)
        main_container.pack(fill="both", expand=True, padx=10, pady=5)
        
        # === CỘT TRÁI: ĐỊNH VỊ KHUÔN MẶT VÀ TIẾN TRÌNH ===
        left_frame = ttk.Frame(main_container)
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))
        
        # Frame định vị khuôn mặt
        camera_frame = ttk.LabelFrame(left_frame, text="Định vị khuôn mặt")
        camera_frame.pack(fill="both", expand=True, pady=(0, 10))
        
        self.camera_label = ttk.Label(camera_frame, 
                                     text="Nhấn 'Tạo User ID' để bắt đầu\n\nĐưa khuôn mặt vào khung hình bầu dục", 
                                     background="black", foreground="white",
                                     anchor="center", font=("Arial", 12))
        self.camera_label.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Frame tiến trình chụp ảnh khuôn mặt
        face_progress_frame = ttk.LabelFrame(left_frame, text="Tiến trình chụp ảnh khuôn mặt")
        face_progress_frame.pack(fill="x", pady=(0, 10))
        
        self.face_progress = ttk.Progressbar(face_progress_frame, orient="horizontal", length=200, mode="determinate")
        self.face_progress.pack(fill="x", padx=5, pady=2)
        
        face_status_frame = ttk.Frame(face_progress_frame)
        face_status_frame.pack(fill="x", padx=5, pady=2)
        
        self.face_progress_label = ttk.Label(face_status_frame, text="0/3")
        self.face_progress_label.pack(side="left")
        
        self.face_status_label = ttk.Label(face_status_frame, text="Chưa bắt đầu", foreground="gray")
        self.face_status_label.pack(side="right")
        
        # Frame tiến trình ghi âm giọng nói
        voice_progress_frame = ttk.LabelFrame(left_frame, text="Tiến trình ghi âm giọng nói")
        voice_progress_frame.pack(fill="x")
        
        self.voice_progress = ttk.Progressbar(voice_progress_frame, orient="horizontal", length=200, mode="determinate")
        self.voice_progress.pack(fill="x", padx=5, pady=2)
        
        voice_status_frame = ttk.Frame(voice_progress_frame)
        voice_status_frame.pack(fill="x", padx=5, pady=2)
        
        self.voice_progress_label = ttk.Label(voice_status_frame, text="Chưa bắt đầu")
        self.voice_progress_label.pack(side="left")
        
        self.voice_status_label = ttk.Label(voice_status_frame, text="Chờ hoàn tất chụp ảnh", foreground="gray")
        self.voice_status_label.pack(side="right")
        
        # Thêm frame log cho phần đăng ký
        register_log_frame = ttk.LabelFrame(left_frame, text="Log đăng ký")
        register_log_frame.pack(fill="x", pady=(10, 0))
        
        self.register_log_text = scrolledtext.ScrolledText(register_log_frame, height=8, 
                                                         wrap="word", font=("Consolas", 9))
        self.register_log_text.pack(fill="both", expand=True, padx=5, pady=5)
        
        # === CỘT PHẢI: THÔNG TIN NGƯỜI DÙNG VÀ HƯỚNG DẪN ===
        right_frame = ttk.Frame(main_container)
        right_frame.pack(side="right", fill="both", expand=True, padx=(5, 0))
        
        # Frame thông tin người dùng
        user_frame = ttk.LabelFrame(right_frame, text="Thông tin người dùng")
        user_frame.pack(fill="x", pady=(0, 10))
        
        # User Name
        name_frame = ttk.Frame(user_frame)
        name_frame.pack(fill="x", padx=10, pady=(10, 5), anchor="w")
        
        ttk.Label(name_frame, text="User Name:", font=("Arial", 10), width=15, anchor="w").pack(side="left", padx=(0, 10))
        self.user_name_entry = ttk.Entry(name_frame, width=30, font=("Arial", 10))
        self.user_name_entry.pack(side="left", fill="x", expand=True)
        
        # User ID
        id_frame = ttk.Frame(user_frame)
        id_frame.pack(fill="x", padx=10, pady=5, anchor="w")
        
        ttk.Label(id_frame, text="User ID:", font=("Arial", 10), width=15, anchor="w").pack(side="left", padx=(0, 10))
        
        self.user_id_entry = ttk.Entry(id_frame, width=25, font=("Arial", 10), state="readonly")
        self.user_id_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        self.generate_id_btn = ttk.Button(id_frame, text="Tạo User ID", 
                                         command=self.generate_user_id,
                                         width=15)
        self.generate_id_btn.pack(side="left")
        
        # Nút Tạo User
        button_frame = ttk.Frame(user_frame)
        button_frame.pack(fill="x", padx=10, pady=(5, 10))
        
        self.create_user_btn = ttk.Button(button_frame, text="Tạo User", 
                                         state="disabled", command=self.create_user,
                                         width=20)
        self.create_user_btn.pack(pady=5)
        
        # Frame hướng dẫn
        guide_frame = ttk.LabelFrame(right_frame, text="Hướng dẫn")
        guide_frame.pack(fill="both", expand=True)
        
        guide_text = """
📋 HƯỚNG DẪN THU THẬP DỮ LIỆU

📷 CHỤP ẢNH KHUÔN MẶT:
1. Nhập User Name
2. Nhấn "Tạo User ID"
3. Đưa khuôn mặt vào khung BẦU DỤC
4. Giữ nguyên tư thế trong 3 giây
5. Hệ thống tự động chụp 3 ảnh
6. MÀU XANH Lá CÂY: Vừa khung
7. MÀU XANH NƯÓC BIỂN: Chưa vừa khung

🎤 GHI ÂM GIỌNG NÓI:
1. Đọc CHÍNH XÁC câu hiển thị trên camera
2. Phải nói đúng TỪNG TỪ
3. Nếu nói sai sẽ phải thử lại
4. Nói rõ ràng, đủ nghe

⏱️ THỜI GIAN ƯỚC TÍNH:
• Chụp ảnh: ~10 giây
• Ghi âm: ~5 giây (có thể lâu hơn nếu nói sai)
• Tổng cộng: ~15-30 giây

📝 LƯU Ý:
• Đảm bảo ánh sáng đầy đủ
• Giữ khuôn mặt thẳng, không nghiêng
• Không đeo kính râm, mặt nạ
• Môi trường yên tĩnh khi ghi âm
• Nói CHÍNH XÁC từng từ
        """
        guide_label = ttk.Label(guide_frame, text=guide_text, justify="left", 
                               font=("Arial", 9), background="white")
        guide_label.pack(fill="both", expand=True, padx=10, pady=10)
        
    def verify_sentence_exact(self, recorded_text, target_sentence):
        """Xác minh câu nói PHẢI ĐÚNG TỪNG TỪ"""
        if not recorded_text or not target_sentence:
            return False, 0.0
        
        recorded_words = recorded_text.lower().split()
        target_words = target_sentence.lower().split()
        
        # Kiểm tra số từ
        if len(recorded_words) != len(target_words):
            self.log_message(f"❌ Số từ không khớp: {len(recorded_words)} vs {len(target_words)}")
            return False, 0.0
        
        # Kiểm tra từng từ
        correct_words = 0
        wrong_words = []
        
        for i in range(len(target_words)):
            if i < len(recorded_words) and recorded_words[i] == target_words[i]:
                correct_words += 1
            else:
                if i < len(recorded_words):
                    wrong_words.append(f"'{recorded_words[i]}' (đúng: '{target_words[i]}')")
                else:
                    wrong_words.append(f"(thiếu từ: '{target_words[i]}')")
        
        accuracy = correct_words / len(target_words)
        
        if wrong_words:
            self.log_message(f"❌ Từ sai: {', '.join(wrong_words)}")
        
        self.log_message(f"📊 Độ chính xác từng từ: {accuracy:.2%}")
        return accuracy == 1.0, accuracy
    
    def log_message(self, message):
        """Thêm message vào log đăng ký"""
        timestamp = time.strftime("%H:%M:%S")
        
        # Xác định màu
        if "✅" in message:
            color = "green"
        elif "❌" in message:
            color = "red"
        elif "🎤" in message or "📊" in message:
            color = "blue"
        elif "⚠️" in message:
            color = "orange"
        else:
            color = "black"
        
        log_entry = f"[{timestamp}] {message}\n"
        
        if hasattr(self, 'register_log_text'):
            self.register_log_text.insert(tk.END, log_entry)
            
            if color != "black":
                self.register_log_text.tag_config(color, foreground=color)
                start_index = self.register_log_text.index(f"end - {len(log_entry)}c linestart")
                end_index = self.register_log_text.index("end - 1c")
                self.register_log_text.tag_add(color, start_index, end_index)
            
            self.register_log_text.see(tk.END)
        
        print(f"[{timestamp}] {message}")
    
    def cleanup_temp_files(self):
        try:
            temp_files = glob.glob("temp_audio*.wav") + glob.glob("temp_voice*.wav")
            for temp_file in temp_files:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
        except Exception as e:
            print(f"⚠️ Không thể xóa file tạm: {e}")

    def draw_oval_zone(self, frame, face_in_oval=False):
        """Vẽ khung hình bầu dục (oval) - MÀU ĐỎ KHI CHƯA VỪA KHUNG"""
        try:
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(frame_pil)
            
            cx = self.capture_zone['center_x']
            cy = self.capture_zone['center_y']
            w = self.capture_zone['width']
            h = self.capture_zone['height']
            thickness = self.capture_zone['thickness']
            
            left = cx - w//2
            top = cy - h//2
            right = cx + w//2
            bottom = cy + h//2
            
            oval_color = (0, 255, 0) if face_in_oval else (255, 0, 0)
            
            draw.ellipse([(left, top), (right, bottom)], 
                        outline=oval_color, 
                        width=thickness)
            
            draw.ellipse([(left+thickness, top+thickness), 
                         (right-thickness, bottom-thickness)], 
                        outline=(*oval_color, 128),
                        width=1)
            
            return cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
            
        except Exception as e:
            print(f"⚠️ Lỗi khi vẽ oval: {e}")
            return frame

    def check_face_in_oval(self, face_rect):
        """Kiểm tra khuôn mặt có vừa khung oval không"""
        fx, fy, fw, fh = face_rect
        
        face_center_x = fx + fw // 2
        face_center_y = fy + fh // 2
        
        cx = self.capture_zone['center_x']
        cy = self.capture_zone['center_y']
        oval_w = self.capture_zone['width']
        oval_h = self.capture_zone['height']
        
        a = oval_w // 2
        b = oval_h // 2
        
        dx = face_center_x - cx
        dy = face_center_y - cy
        
        in_ellipse = (dx*dx)/(a*a) + (dy*dy)/(b*b) <= 1
        
        face_size_ok = (0.4 * oval_w <= fw <= 0.8 * oval_w and 
                       0.4 * oval_h <= fh <= 0.8 * oval_h)
        
        return in_ellipse and face_size_ok

    def get_face_adjustment_guide(self, face_rect):
        """Xác định hướng dẫn điều chỉnh khuôn mặt"""
        fx, fy, fw, fh = face_rect
        face_center_x = fx + fw // 2
        face_center_y = fy + fh // 2
        
        cx = self.capture_zone['center_x']
        cy = self.capture_zone['center_y']
        oval_w = self.capture_zone['width']
        oval_h = self.capture_zone['height']
        
        if face_center_x < cx - oval_w * 0.3:
            return self.guide_messages['too_left']
        elif face_center_x > cx + oval_w * 0.3:
            return self.guide_messages['too_right']
        elif face_center_y < cy - oval_h * 0.3:
            return self.guide_messages['too_up']
        elif face_center_y > cy + oval_h * 0.3:
            return self.guide_messages['too_down']
        elif fw > oval_w * 0.7 or fh > oval_h * 0.7:
            return self.guide_messages['too_close']
        elif fw < oval_w * 0.4 or fh < oval_h * 0.4:
            return self.guide_messages['too_far']
        
        return self.guide_messages['perfect']

    def draw_sentence_on_camera(self, frame, sentence):
        """Vẽ câu nói tiếng Việt lên frame camera - CÓ VIỀN TRẮNG BAO QUANH"""
        try:
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(frame_pil)
            
            h, w = frame.shape[:2]
            
            text_height = 80
            text_area_top = h - text_height
            
            draw.rectangle([(0, text_area_top), (w, h)], fill=(0, 0, 0, 220))
            
            border_thickness = 2
            draw.rectangle([(0, text_area_top), (w, text_area_top + border_thickness)], 
                          fill=(255, 255, 255))
            draw.rectangle([(0, h - border_thickness), (w, h)], 
                          fill=(255, 255, 255))
            draw.rectangle([(0, text_area_top), (border_thickness, h)], 
                          fill=(255, 255, 255))
            draw.rectangle([(w - border_thickness, text_area_top), (w, h)], 
                          fill=(255, 255, 255))
            
            try:
                font_regular = ImageFont.truetype(self.font.path, 20) if hasattr(self.font, 'path') else ImageFont.truetype("arial.ttf", 20)
                font_small = ImageFont.truetype(self.font.path, 14) if hasattr(self.font, 'path') else ImageFont.truetype("arial.ttf", 14)
            except:
                font_regular = ImageFont.load_default()
                font_small = ImageFont.load_default()
            
            display_text = f"🎤 ĐỌC: {sentence}"
            
            max_length = 70
            if len(display_text) > max_length:
                words = sentence.split()
                trimmed_sentence = ""
                for word in words:
                    test_sentence = f"🎤 ĐỌC: {trimmed_sentence} {word}".strip()
                    if len(test_sentence) <= max_length:
                        trimmed_sentence = trimmed_sentence + " " + word if trimmed_sentence else word
                    else:
                        break
                display_text = f"🎤 ĐỌC: {trimmed_sentence}..."
            
            text_bbox = draw.textbbox((0, 0), display_text, font=font_regular)
            text_width = text_bbox[2] - text_bbox[0]
            text_x = (w - text_width) // 2
            text_y = text_area_top + 25
            
            draw.text((text_x, text_y), display_text, 
                     fill=(255, 255, 0),
                     font=font_regular)
            
            bottom_guide = "Nói CHÍNH XÁC từng từ - Nếu sai sẽ thử lại"
            bottom_bbox = draw.textbbox((0, 0), bottom_guide, font=font_small)
            bottom_width = bottom_bbox[2] - bottom_bbox[0]
            bottom_x = (w - bottom_width) // 2
            
            draw.text((bottom_x, h - 35), bottom_guide, 
                     fill=(200, 200, 200),
                     font=font_small)
            
            return cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
            
        except Exception as e:
            print(f"⚠️ Lỗi khi vẽ câu tiếng Việt: {e}")
            return frame

    def extract_face_region(self, frame, face_rect):
        """Cắt vùng khuôn mặt từ frame"""
        x, y, w, h = face_rect
        
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)
        
        face_region = frame[y1:y2, x1:x2]
        
        if face_region.size > 0:
            face_region = cv2.resize(face_region, (160, 160))
        
        return face_region
    
    def start_camera(self):
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("Không thể mở camera!")
                return False
            
            self.camera_active = True
            self.update_camera_frame()
            return True
            
        except Exception as e:
            print(f"Lỗi camera: {str(e)}")
            return False
    
    def stop_camera(self):
        self.camera_active = False
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.camera_label.config(
            text="Thu thập dữ liệu hoàn tất!\n\nCamera đã tắt",
            background="black",
            foreground="white",
            image=''
        )
    
    def update_camera_frame(self):
        if self.camera_active and self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.current_frame = frame_rgb.copy()
                
                self.face_in_oval = False
                if self.current_frame is not None:
                    gray = cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2GRAY)
                    faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
                    
                    for (x, y, w, h) in faces:
                        if self.check_face_in_oval((x, y, w, h)):
                            self.face_in_oval = True
                            break
                
                frame_with_oval = self.draw_oval_zone(frame_rgb, self.face_in_oval)
                
                if hasattr(self, 'show_sentence_on_camera') and self.show_sentence_on_camera:
                    frame_with_oval = self.draw_sentence_on_camera(frame_with_oval, self.target_sentence)
                
                frame_with_faces = self.detect_and_draw_faces_oval(frame_with_oval)
                
                frame_resized = cv2.resize(frame_with_faces, (640, 480))
                
                img = Image.fromarray(frame_resized)
                imgtk = ImageTk.PhotoImage(image=img)
                
                self.camera_label.configure(image=imgtk)
                self.camera_label.image = imgtk
            
            self.frame.after(10, self.update_camera_frame)
    
    def detect_and_draw_faces_oval(self, frame):
        """Detect và vẽ khuôn mặt với khung oval"""
        try:
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(frame_pil)
            
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            perfect_face = None
            guide_message = "ĐƯA KHUÔN MẶT VÀO KHUNG BẦU DỤC"
            guide_color = (255, 255, 255)
            
            for (x, y, w, h) in faces:
                in_oval = self.check_face_in_oval((x, y, w, h))
                
                face_color = (0, 255, 0) if in_oval else (255, 0, 0)
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), face_color, 2)
                
                if in_oval:
                    perfect_face = (x, y, w, h)
                    guide_message = self.guide_messages['perfect']
                elif perfect_face is None:
                    guide_message = self.get_face_adjustment_guide((x, y, w, h))
            
            try:
                font_guide = ImageFont.truetype(self.font.path, 18) if hasattr(self.font, 'path') else self.font
            except:
                font_guide = self.font
            
            guide_y = self.capture_zone['center_y'] - self.capture_zone['height']//2 - 40
            
            text_bbox = draw.textbbox((0, 0), guide_message, font=font_guide)
            text_width = text_bbox[2] - text_bbox[0]
            text_x = self.capture_zone['center_x'] - text_width//2
            
            bg_padding = 10
            draw.rectangle([(text_x - bg_padding, guide_y - bg_padding),
                           (text_x + text_width + bg_padding, guide_y + (text_bbox[3]-text_bbox[1]) + bg_padding)],
                          fill=(0, 0, 0, 180))
            
            draw.text((text_x, guide_y), guide_message, fill=guide_color, font=font_guide)
            
            status_text = "SẴN SÀNG" if perfect_face else "ĐIỀU CHỈNH"
            status_color = (0, 255, 0) if perfect_face else (255, 165, 0)
            
            status_bbox = draw.textbbox((0, 0), status_text, font=font_guide)
            status_bg_padding = 5
            draw.rectangle([(5, 5),
                           (5 + (status_bbox[2]-status_bbox[0]) + status_bg_padding*2, 
                            5 + (status_bbox[3]-status_bbox[1]) + status_bg_padding*2)],
                          fill=(0, 0, 0, 180))
            
            draw.text((5 + status_bg_padding, 5 + status_bg_padding), status_text, 
                     fill=status_color, font=font_guide)
            
            frame_with_text = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
            
            return frame_with_text
            
        except Exception as e:
            print(f"Lỗi detect khuôn mặt: {e}")
            return frame
    
    def generate_user_id(self):
        self.cleanup_temp_files()
        
        user_name = self.user_name_entry.get().strip()
        if not user_name:
            messagebox.showerror("Lỗi", "Vui lòng nhập User Name!")
            return
        
        user_id = f"USER_{user_name}_{int(time.time())}"
        
        self.user_id_entry.config(state="normal")
        self.user_id_entry.delete(0, tk.END)
        self.user_id_entry.insert(0, user_id)
        self.user_id_entry.config(state="readonly")
        
        self.generate_id_btn.config(state="disabled")
        
        self.camera_label.config(
            text=f"Đã tạo User ID: {user_id}\n\nCamera đang khởi động...",
            background="black",
            foreground="white"
        )
        
        camera_started = self.start_camera()
        if camera_started:
            self.frame.after(1000, self.prepare_data_collection)
        else:
            messagebox.showerror("Lỗi", "Không thể khởi động camera!")
            self.reset_ui()
    
    def prepare_data_collection(self):
        self.camera_label.config(
            text="Camera đã sẵn sàng!\n\nĐiều chỉnh khuôn mặt vào khung hình bầu dục\nMàu XANH khi vừa khung",
            background="black",
            foreground="white"
        )
        
        self.frame.after(2000, self.start_data_collection)
        
    def start_data_collection(self):
        try:
            self.face_status_label.config(text="Đang chụp...", foreground="orange")
            self.face_progress['value'] = 0
            
            collection_thread = threading.Thread(target=self.capture_faces_from_tab_camera)
            collection_thread.daemon = True
            collection_thread.start()
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Có lỗi xảy ra: {str(e)}")
            self.stop_camera()
            self.reset_ui()

    def capture_faces_from_tab_camera(self):
        """Chụp 3 ảnh khuôn mặt từ camera - ĐÃ SỬA ĐỂ XỬ LÝ NHIỀU NGƯỜI"""
        embeddings = []
        self.face_frames = []
        capture_count = 0
        
        self.log_message("📷 Bắt đầu chụp ảnh khuôn mặt...")
        
        for i in range(3):
            captured = False
            attempts = 0
            
            while not captured and attempts < 100:
                if self.current_frame is not None:
                    gray = cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2GRAY)
                    faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
                    
                    perfect_faces = [face for face in faces if self.check_face_in_oval(face)]
                    
                    if len(perfect_faces) > 0:
                        # SỬA: Chọn khuôn mặt gần trung tâm nhất nếu có nhiều người
                        if len(perfect_faces) > 1:
                            self.log_message("⚠️ Phát hiện nhiều khuôn mặt, chọn khuôn mặt gần trung tâm nhất")
                            
                            cx = self.capture_zone['center_x']
                            cy = self.capture_zone['center_y']
                            
                            closest_face = None
                            min_distance = float('inf')
                            
                            for face in perfect_faces:
                                fx, fy, fw, fh = face
                                face_center_x = fx + fw // 2
                                face_center_y = fy + fh // 2
                                distance = ((face_center_x - cx)**2 + (face_center_y - cy)**2)**0.5
                                
                                if distance < min_distance:
                                    min_distance = distance
                                    closest_face = face
                            
                            face_rect = closest_face
                        else:
                            face_rect = perfect_faces[0]
                        
                        # SỬA: Truyền thêm face_rect để trích xuất đúng khuôn mặt
                        embedding = self.face_recognition.extract_face_embedding(
                            self.current_frame, 
                            face_rect
                        )
                        
                        if embedding is not None:
                            embeddings.append(embedding)
                            face_region = self.extract_face_region(self.current_frame, face_rect)
                            
                            if face_region.size > 0:
                                self.face_frames.append(face_region)
                                captured = True
                                capture_count += 1
                                
                                self.frame.after(0, lambda c=capture_count: self.update_face_progress(c, 3, f"Đã chụp {c}/3"))
                                self.log_message(f"✅ Đã chụp ảnh khuôn mặt {capture_count}/3")
                                
                                self.frame.after(0, lambda c=capture_count: self.show_capture_message(f"Đã chụp ảnh {c}/3"))
                                time.sleep(1)
                                break
                    
                    attempts += 1
                    time.sleep(0.1)
                
                if not captured:
                    self.log_message(f"❌ Không thể chụp ảnh {i+1}")
                    break
        
        self.frame.after(0, lambda: self.on_face_capture_complete(embeddings))
    
    def on_face_capture_complete(self, embeddings):
        if not embeddings or len(embeddings) < 3:
            self.log_message("❌ Không thể chụp đủ 3 ảnh khuôn mặt!")
            messagebox.showerror("Lỗi", "Không thể chụp đủ 3 ảnh khuôn mặt!")
            self.stop_camera()
            self.reset_ui()
            return
        
        self.face_status_label.config(text="Hoàn tất", foreground="green")
        self.face_progress['value'] = 100
        self.start_voice_recording(embeddings)
    
    def start_voice_recording(self, face_embeddings):
        self.voice_status_label.config(text="Đang ghi âm...", foreground="orange")
        self.voice_progress['value'] = 0
        
        self.target_sentence = self.voice_recognition.get_random_sentence()
        self.show_sentence_on_camera = True
        
        self.camera_label.config(
            text="Đã chụp xong 3 ảnh khuôn mặt!\n\nChuẩn bị ghi âm...\nCâu nói sẽ hiển thị trên camera",
            background="black",
            foreground="white"
        )
        
        temp_voice_path = f"temp_voice_{int(time.time())}.wav"
        
        voice_thread = threading.Thread(target=self.record_voice_thread, args=(face_embeddings, temp_voice_path))
        voice_thread.daemon = True
        voice_thread.start()

    def record_voice_thread(self, face_embeddings, temp_voice_path):
        """Sửa lại để kiểm tra chính xác từng từ"""
        # Ghi âm
        audio_path = self.voice_recognition.record_audio(duration=5, output_path=temp_voice_path)
        
        # Nhận diện câu nói
        recorded_text = self.voice_recognition.recognize_speech(audio_path)
        self.recorded_sentence = recorded_text
        self.recognized_text = recorded_text
        
        # Kiểm tra CHÍNH XÁC từng từ
        is_exact_match, accuracy = self.verify_sentence_exact(recorded_text, self.target_sentence)
        
        # Log kết quả
        if recorded_text:
            self.log_message(f"🎤 Đã nói: '{recorded_text}' (chính xác: {accuracy:.0%})")
        
        # Trích xuất embedding nếu nói đúng
        voice_embedding = None
        if is_exact_match:
            voice_embedding = self.voice_recognition.extract_voice_embedding(audio_path)
        
        self.frame.after(0, lambda: self.on_voice_recording_complete(
            face_embeddings, voice_embedding, audio_path, is_exact_match, recorded_text
        ))
    
    def on_voice_recording_complete(self, face_embeddings, voice_embedding, voice_path, is_verified, recorded_text):
        """Sửa lại để yêu cầu nói chính xác"""
        self.show_sentence_on_camera = False
        
        if not is_verified:
            self.voice_status_label.config(text="Nói SAI - Thử lại", foreground="red")
            self.voice_progress['value'] = 0
            
            # Log thông báo nói sai
            self.log_message(f"❌ Nói SAI: '{recorded_text}' (cần: '{self.target_sentence}')")
            
            messagebox.showwarning("Nói sai", 
                f"Bạn đã nói SAI câu!\n\n"
                f"🔤 Câu cần nói: {self.target_sentence}\n"
                f"🗣️ Câu bạn nói: {recorded_text}\n\n"
                f"Vui lòng thử lại với câu mới!")
            
            # Lấy câu mới
            self.target_sentence = self.voice_recognition.get_random_sentence()
            
            # Thử lại sau 2 giây
            self.frame.after(2000, lambda: self.start_voice_recording(face_embeddings))
            return
        
        if voice_embedding is None:
            self.log_message("❌ Không thể trích xuất embedding giọng nói!")
            messagebox.showerror("Lỗi", "Không thể trích xuất embedding giọng nói!")
            self.cleanup_temp_files()
            self.stop_camera()
            self.reset_ui()
            return
        
        # Nói đúng, tiếp tục lưu
        self.save_voice_recognition_data(voice_path, face_embeddings, voice_embedding)
    
    def save_voice_recognition_data(self, voice_path, face_embeddings, voice_embedding):
        """Lưu dữ liệu với augmented embeddings"""
        try:
            user_id = self.user_id_entry.get()
            user_name = self.user_name_entry.get()
            
            # Sử dụng phương thức mới với augmented embeddings
            success = self.database.save_user_with_augmented_embeddings(
                user_id=user_id,
                user_name=user_name,
                face_embeddings=face_embeddings,
                voice_embedding=voice_embedding,
                face_frames=self.face_frames,
                voice_path=voice_path,
                augment_embeddings=True  # Bật augmentation
            )
            
            if success:
                user_details = self.database.get_user_details(user_id)
                if user_details:
                    voice_file = user_details.get("voice_file")
                    
                    if voice_file and os.path.exists(voice_file):
                        text_file_path = self.save_recognized_text(user_id, self.recognized_text, voice_file)
                        if text_file_path:
                            self.log_message(f"✅ Đã lưu văn bản nhận diện")
                    
                    self.cleanup_temp_files()
                    self.temp_face_embeddings = face_embeddings
                    self.temp_voice_embedding = voice_embedding
                    self.temp_voice_path = voice_path
                    
                    self.stop_camera()
                    self.create_user_btn.config(state="normal")
                    self.voice_status_label.config(text="Hoàn tất", foreground="green")
                    self.voice_progress['value'] = 100
                    
                    self.log_message("✅ Thu thập dữ liệu hoàn tất!")
                    messagebox.showinfo("Thành công", 
                        "Thu thập dữ liệu hoàn tất!\n\n"
                        "✅ Đã chụp 3 ảnh khuôn mặt\n"
                        "✅ Đã xác minh giọng nói thành công\n"
                        "✅ Đã lưu vào database\n"
                        "📝 Đã lưu văn bản nhận diện\n"
                        "📝 Nhấn 'Tạo User' để hoàn tất")
                else:
                    self.cleanup_temp_files()
                    self.log_message("❌ Lỗi khi kiểm tra kết quả lưu!")
                    messagebox.showerror("Lỗi", "Lỗi khi kiểm tra kết quả lưu!")
                    self.reset_ui()
            else:
                self.cleanup_temp_files()
                self.log_message("❌ Không thể lưu user vào database!")
                messagebox.showerror("Lỗi", "Không thể lưu user vào database!")
                self.reset_ui()
                
        except Exception as e:
            print(f"❌ Lỗi trong save_voice_recognition_data: {e}")
            self.cleanup_temp_files()
            self.log_message(f"❌ Lỗi khi lưu user: {str(e)}")
            messagebox.showerror("Lỗi", f"Có lỗi xảy ra khi lưu user: {str(e)}")
            self.reset_ui()

    def save_recognized_text(self, user_id, recognized_text, voice_file):
        """Lưu văn bản đã nhận diện vào file text cùng thư mục với file ghi âm"""
        try:
            if not voice_file or not os.path.exists(voice_file):
                self.log_message("⚠️ Không có file ghi âm để lưu văn bản nhận diện")
                return None
            
            voice_dir = os.path.dirname(voice_file)
            text_file_path = os.path.join(voice_dir, "recognized_text.txt")
            
            content = f"=== VĂN BẢN NHẬN DIỆN GIỌNG NÓI ===\n"
            content += f"User ID: {user_id}\n"
            content += f"Thời gian: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            content += f"Văn bản nhận diện: {recognized_text}\n"
            content += "=" * 40 + "\n"
            
            with open(text_file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            return text_file_path
            
        except Exception as e:
            self.log_message(f"❌ Lỗi khi lưu văn bản nhận diện: {e}")
            return None
    
    def show_capture_message(self, message):
        if self.current_frame is not None:
            try:
                frame_pil = Image.fromarray(self.current_frame)
                draw = ImageDraw.Draw(frame_pil)
                
                try:
                    font_medium = ImageFont.truetype(self.font.path, 18) if hasattr(self.font, 'path') else self.font
                except:
                    font_medium = self.font
                    
                draw.text((10, 10), message, fill=(255, 255, 255), font=font_medium)
                
                frame_with_text = np.array(frame_pil)
                frame_resized = cv2.resize(frame_with_text, (640, 480))
                img = Image.fromarray(frame_resized)
                imgtk = ImageTk.PhotoImage(image=img)
                
                self.camera_label.configure(image=imgtk)
                self.camera_label.image = imgtk
                self.frame.update()
                
            except Exception as e:
                print(f"⚠️ Lỗi khi hiển thị thông báo: {e}")
    
    def update_face_progress(self, current, total, status):
        self.face_progress_label.config(text=f"{current}/{total}")
        self.face_status_label.config(text=status, 
                                    foreground="orange" if "Đang" in status else "green")
        progress_value = (current / total) * 100
        self.face_progress['value'] = progress_value
    
    def update_voice_progress(self, status, duration, sentence=None, recorded_text=None, verify_status=None):
        if status == "start":
            self.voice_progress_label.config(text="Đang ghi âm...")
            self.voice_status_label.config(text="Đang ghi âm...", foreground="orange")
            self.voice_progress['value'] = 30
        elif status == "processing":
            self.voice_progress_label.config(text="Đang xác minh...")
            self.voice_status_label.config(text="Đang xác minh câu nói...", foreground="orange")
            self.voice_progress['value'] = 70
        elif status == "complete":
            if verify_status == "verified":
                self.voice_progress_label.config(text="Xác minh thành công")
                self.voice_status_label.config(text="Xác minh thành công", foreground="green")
                self.voice_progress['value'] = 100
            else:
                self.voice_progress_label.config(text="Xác minh thất bại")
                self.voice_status_label.config(text="Xác minh thất bại", foreground="red")
                self.voice_progress['value'] = 0

    def create_user(self):
        try:
            user_id = self.user_id_entry.get()
            user_name = self.user_name_entry.get()
            
            user_details = self.database.get_user_details(user_id)
            if user_details:
                voice_file = user_details.get("voice_file")
                face_images = user_details.get("face_images", [])
                
                message_text = (f"User {user_id} đã được tạo thành công!\n\n"
                            f"✅ Đã lưu {len(face_images)} ảnh khuôn mặt\n"
                            f"✅ Đã lưu embedding giọng nói\n")
                
                if voice_file and os.path.exists(voice_file):
                    file_size = os.path.getsize(voice_file)
                    message_text += f"✅ Đã lưu file ghi âm ({file_size} bytes)\n"
                    
                    voice_dir = os.path.dirname(voice_file)
                    text_file = os.path.join(voice_dir, "recognized_text.txt")
                    if os.path.exists(text_file):
                        text_size = os.path.getsize(text_file)
                        message_text += f"✅ Đã lưu văn bản nhận diện ({text_size} bytes)\n"
                
                message_text += f"📍 Thư mục: data/users_data/{user_id}/"
                
                self.log_message(f"✅ User '{user_name}' đã được tạo thành công!")
                messagebox.showinfo("Hoàn tất", message_text)
                self.reset_ui()
            else:
                self.log_message("❌ Không tìm thấy thông tin user trong database!")
                messagebox.showerror("Lỗi", "Không tìm thấy thông tin user trong database!")
                
        except Exception as e:
            self.log_message(f"❌ Lỗi khi tạo user: {str(e)}")
            messagebox.showerror("Lỗi", f"Có lỗi xảy ra: {str(e)}")
    
    def reset_ui(self):
        self.cleanup_temp_files()
        
        self.user_id_entry.config(state="normal")
        self.user_id_entry.delete(0, tk.END)
        self.user_id_entry.config(state="readonly")
        self.user_name_entry.delete(0, tk.END)
        self.generate_id_btn.config(state="normal")
        self.create_user_btn.config(state="disabled")
        
        self.face_progress_label.config(text="0/3")
        self.voice_progress_label.config(text="Chưa bắt đầu")
        self.face_status_label.config(text="Chưa bắt đầu", foreground="gray")
        self.voice_status_label.config(text="Chờ hoàn tất chụp ảnh", foreground="gray")
        
        self.face_progress['value'] = 0
        self.voice_progress['value'] = 0
        
        if hasattr(self, 'show_sentence_on_camera'):
            self.show_sentence_on_camera = False
        
        if hasattr(self, 'temp_face_embeddings'):
            del self.temp_face_embeddings
        if hasattr(self, 'temp_voice_embedding'):
            del self.temp_voice_embedding
        if hasattr(self, 'temp_voice_path'):
            del self.temp_voice_path
        
        self.face_frames = []
        self.stop_camera()
        
        # Xóa log
        if hasattr(self, 'register_log_text'):
            self.register_log_text.delete(1.0, tk.END)