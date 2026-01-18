import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont
import os
import random
import glob

from src.core.face_recognition import FaceRecognition
from src.core.voice_recognition import VoiceRecognition
from src.data.database import DatabaseManager

class AuthTab:
    def __init__(self, parent):
        self.parent = parent
        self.frame = ttk.Frame(parent)
        
        self.face_recognition = FaceRecognition()
        self.voice_recognition = VoiceRecognition()
        self.database = DatabaseManager()
        
        self.camera_active = False
        self.cap = None
        self.current_frame = None
        self.is_authenticating = False
        self.auto_auth_mode = False
        self.last_auth_time = 0
        self.auth_cooldown = 3  # 3 giây giữa các chu trình
        self.face_lost_time = 0
        self.face_lost_threshold = 2  # 2 giây mất mặt thì hủy
        
        
        # Trạng thái xác thực
        self.auth_state = "idle"
        self.face_detected_time = 0
        self.face_hold_threshold = 3
        self.current_user_data = None
        self.face_similarity_score = 0
        self.voice_similarity_score = 0
        self.target_sentence = ""
        self.auth_start_time = 0
        self.target_voice_embedding = None  
        self.recorded_text = ""
        self.current_face_in_oval = False
        self.current_perfect_face = None

        # Kết quả 
        self.auth_result_text = ""
        self.show_auth_result = False
        self.auth_result_success = False
        self.auth_result_time = 0
        self.result_display_duration = 3  # Hiển thị kết quả 3 giây
        
        # Face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Khung hình bầu dục
        self.capture_zone = {
            'center_x': 320,
            'center_y': 240,
            'width': 280,
            'height': 360,
            'thickness': 4
        }
        
        # Hướng dẫn điều chỉnh
        self.guide_messages = {
            'too_left': "DI CHUYỂN SANG PHẢI",
            'too_right': "DI CHUYỂN SANG TRÁI", 
            'too_up': "DI CHUYỂN XUỐNG DƯỚI",
            'too_down': "DI CHUYỂN LÊN TRÊN",
            'too_close': "LÙI RA XA",
            'too_far': "TIẾN LẠI GẦN",
            'perfect': "VỪA KHUNG - SẴN SÀNG"
        }
        
        # Font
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
                        break
                except:
                    continue
            
            if self.font is None:
                self.font = ImageFont.load_default()
                
        except Exception as e:
            print(f"⚠️ Lỗi khi load font: {e}")
            self.font = ImageFont.load_default()
        
        self.setup_ui()
        
    def setup_ui(self):
        # Tiêu đề
        title_label = ttk.Label(self.frame, text="XÁC THỰC SINH TRẮC HỌC", 
                               font=("Arial", 16, "bold"))
        title_label.pack(pady=10)
        
        # Container chính
        main_container = ttk.Frame(self.frame)
        main_container.pack(fill="both", expand=True, padx=10, pady=5)
        
        # === CỘT TRÁI: CAMERA VÀ ĐIỀU KHIỂN ===
        left_frame = ttk.Frame(main_container)
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))
        
        # Camera frame
        camera_frame = ttk.LabelFrame(left_frame, text="Camera xác thực")
        camera_frame.pack(fill="both", expand=True, pady=(0, 10))
        
        self.camera_label = ttk.Label(camera_frame, 
                                     text="Nhấn 'Bắt đầu Camera' để bắt đầu\n\nĐưa khuôn mặt vào khung hình bầu dục để xác thực", 
                                     background="black", foreground="white",
                                     anchor="center", font=("Arial", 12))
        self.camera_label.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Frame trạng thái xác thực (ĐƠN GIẢN)
        auth_status_frame = ttk.LabelFrame(left_frame, text="Trạng thái xác thực")
        auth_status_frame.pack(fill="x", pady=(0, 10))
        
        # Frame tiến trình đơn giản
        progress_frame = ttk.Frame(auth_status_frame)
        progress_frame.pack(fill="x", padx=10, pady=10)
        
        ttk.Label(progress_frame, text="Khuôn mặt:", font=("Arial", 10)).pack(side="left", padx=(0, 5))
        self.face_status_icon = ttk.Label(progress_frame, text="❌", font=("Arial", 12, "bold"))
        self.face_status_icon.pack(side="left", padx=(0, 20))
        
        ttk.Label(progress_frame, text="Giọng nói:", font=("Arial", 10)).pack(side="left", padx=(0, 5))
        self.voice_status_icon = ttk.Label(progress_frame, text="❌", font=("Arial", 12, "bold"))
        self.voice_status_icon.pack(side="left")
        
        # Frame điều khiển (SỬA LAYOUT)
        control_frame = ttk.LabelFrame(left_frame, text="Điều khiển")
        control_frame.pack(fill="x")
        
        # Nút điều khiển camera
        camera_btn_frame = ttk.Frame(control_frame)
        camera_btn_frame.pack(fill="x", padx=10, pady=(10, 5))
        
        self.start_camera_btn = ttk.Button(camera_btn_frame, text="Bắt đầu Camera", 
                                          command=self.start_camera, width=15)
        self.start_camera_btn.pack(side="left", padx=5)
        
        self.stop_camera_btn = ttk.Button(camera_btn_frame, text="Dừng Camera", 
                                         command=self.stop_camera, width=15, state="disabled")
        self.stop_camera_btn.pack(side="left", padx=5)
        
        # Nút xác thực và checkbox
        auth_control_frame = ttk.Frame(control_frame)
        auth_control_frame.pack(fill="x", padx=10, pady=(5, 10))
        
        self.auth_button_btn = ttk.Button(auth_control_frame, text="Xác thực bằng Nút", 
                                         command=self.manual_authentication, width=18, state="disabled")
        self.auth_button_btn.pack(side="left", padx=5)
        
        # Checkbox tự động xác thực
        self.auto_auth_var = tk.BooleanVar()
        auto_auth_check = ttk.Checkbutton(auth_control_frame, text="Tự động xác thực", 
                                         variable=self.auto_auth_var,
                                         command=self.toggle_auto_auth)
        auto_auth_check.pack(side="left", padx=20)
        
        # Thêm label hiển thị thời gian đếm ngược
        self.countdown_label = ttk.Label(auth_control_frame, text="", font=("Arial", 10))
        self.countdown_label.pack(side="left", padx=10)
        
        # === CỘT PHẢI: LOG KẾT QUẢ XÁC THỰC ===
        right_frame = ttk.Frame(main_container)
        right_frame.pack(side="right", fill="both", expand=True, padx=(5, 0))
        
        # Log frame - CHỈ HIỂN THỊ KẾT QUẢ CUỐI CÙNG
        log_frame = ttk.LabelFrame(right_frame, text="KẾT QUẢ XÁC THỰC")
        log_frame.pack(fill="both", expand=True)
        
        # ScrolledText cho log - CHỈ HIỂN THỊ KẾT QUẢ
        self.log_text = scrolledtext.ScrolledText(log_frame, height=20, 
                                                 wrap="word", font=("Consolas", 10))
        self.log_text.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Thanh công cụ log
        log_toolbar = ttk.Frame(log_frame)
        log_toolbar.pack(fill="x", padx=5, pady=(0, 5))
        
        clear_log_btn = ttk.Button(log_toolbar, text="Xóa Kết Quả", 
                                  command=self.clear_log, width=12)
        clear_log_btn.pack(side="left", padx=2)
        
        # Frame hướng dẫn
        guide_frame = ttk.LabelFrame(right_frame, text="Hướng dẫn")
        guide_frame.pack(fill="x", pady=(10, 0))
        
        guide_content = """
🎯 HƯỚNG DẪN XÁC THỰC:

📷 KHUÔN MẶT:
1. Đưa mặt vào khung bầu dục
2. Giữ ổn định 3 giây
3. Nếu lệch khung >2s: HỦY

🎤 GIỌNG NÓI:
1. Đọc CHÍNH XÁC câu hiển thị
2. Phải nói đúng TỪNG TỪ
3. Nếu sai: THẤT BẠI

⚙️ CHẾ ĐỘ TỰ ĐỘNG:
• Chờ user mới ướm mặt vào khung
• Mỗi chu trình cách nhau 3 giây
• Lệch khung = Thất bại


        """
        guide_label = ttk.Label(guide_frame, text=guide_content, justify="left",
                               font=("Arial", 9))
        guide_label.pack(padx=10, pady=10)
    
    # ==================== THÊM HÀM LOG_MESSAGE ====================
    
    def log_message(self, message):
        """Thêm message vào log"""
        timestamp = time.strftime("%H:%M:%S")
        
        # Xác định màu
        if "✅" in message:
            color = "green"
        elif "❌" in message:
            color = "red"
        elif "🎤" in message or "🔍" in message or "📊" in message:
            color = "orange"
        elif "📹" in message or "🤖" in message or "🔄" in message:
            color = "blue"
        else:
            color = "black"
        
        log_entry = f"[{timestamp}] {message}\n"
        
        self.log_text.insert(tk.END, log_entry)
        
        # Áp dụng màu
        if color != "black":
            self.log_text.tag_config(color, foreground=color)
            start_index = self.log_text.index(f"end - {len(log_entry)}c linestart")
            end_index = self.log_text.index("end - 1c")
            self.log_text.tag_add(color, start_index, end_index)
        
        self.log_text.see(tk.END)
    
    # ==================== CÁC PHƯƠNG THỨC VẼ VÀ XỬ LÝ HÌNH ẢNH ====================
    
    def draw_oval_zone(self, frame, face_in_oval=False):
        """Vẽ khung hình bầu dục"""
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
    
    def draw_sentence_on_camera(self, frame, sentence):
        """Vẽ câu nói cần đọc lên frame camera"""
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
            
            display_text = f"🎤 ĐỌC TO: {sentence}"
            
            max_length = 60
            if len(display_text) > max_length:
                display_text = display_text[:max_length] + "..."
            
            text_bbox = draw.textbbox((0, 0), display_text, font=font_regular)
            text_width = text_bbox[2] - text_bbox[0]
            text_x = (w - text_width) // 2
            text_y = text_area_top + 25
            
            draw.text((text_x, text_y), display_text, 
                     fill=(255, 255, 0),
                     font=font_regular)
            
            bottom_guide = "Nói CHÍNH XÁC từng từ - Nếu sai phải thử lại"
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
    
    def draw_auth_result_on_camera(self, frame, result_text, is_success=True):
        """Vẽ kết quả xác thực dưới khung oval"""
        try:
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(frame_pil)
            
            h, w = frame.shape[:2]
            
            # Vị trí dưới khung oval
            result_y = self.capture_zone['center_y'] + self.capture_zone['height']//2 + 20
            
            try:
                font_result = ImageFont.truetype(self.font.path, 24) if hasattr(self.font, 'path') else ImageFont.truetype("arial.ttf", 24)
            except:
                font_result = ImageFont.load_default()
            
            # Màu sắc tùy theo kết quả
            if is_success:
                text_color = (0, 255, 0)  # Xanh lá cây
                bg_color = (0, 30, 0, 200)  # Nền xanh đậm
            else:
                text_color = (0, 0, 255)  # Đỏ
                bg_color = (0, 0, 30, 200)  # Nền đỏ đậm
            
            # Tính kích thước text
            text_bbox = draw.textbbox((0, 0), result_text, font=font_result)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            text_x = (w - text_width) // 2
            
            # Vẽ background
            padding = 15
            draw.rectangle([(text_x - padding, result_y - padding),
                        (text_x + text_width + padding, result_y + text_height + padding)],
                        fill=bg_color)
            
            # Vẽ border
            border_thickness = 3
            draw.rectangle([(text_x - padding, result_y - padding),
                        (text_x + text_width + padding, result_y - padding + border_thickness)],
                        fill=text_color)
            draw.rectangle([(text_x - padding, result_y + text_height + padding - border_thickness),
                        (text_x + text_width + padding, result_y + text_height + padding)],
                        fill=text_color)
            draw.rectangle([(text_x - padding, result_y - padding),
                        (text_x - padding + border_thickness, result_y + text_height + padding)],
                        fill=text_color)
            draw.rectangle([(text_x + text_width + padding - border_thickness, result_y - padding),
                        (text_x + text_width + padding, result_y + text_height + padding)],
                        fill=text_color)
            
            # Vẽ text
            draw.text((text_x, result_y), result_text, 
                    fill=text_color, font=font_result)
            
            return cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
            
        except Exception as e:
            print(f"⚠️ Lỗi khi vẽ kết quả xác thực: {e}")
            return frame

    def extract_words_from_text(self, text):
        """Trích xuất 3-4 từ LIỀN MẠCH từ văn bản nhận diện (có thể ở bất kỳ vị trí nào)"""
        try:
            # Lấy phần câu sau dấu ':' nếu có
            if ':' in text:
                parts = text.split(':', 1)
                if len(parts) > 1:
                    sentence = parts[1].strip()
                else:
                    sentence = text
            else:
                sentence = text
            
            # Tách thành từ
            words = sentence.split()
            
            if len(words) <= 3:
                # Nếu câu có ít hơn hoặc bằng 3 từ, lấy toàn bộ
                return sentence
            
            # Xác định số từ cần lấy (3 hoặc 4)
            num_words = random.choice([4])
            
            # Xác định vị trí bắt đầu ngẫu nhiên
            max_start_index = len(words) - num_words
            if max_start_index > 0:
                start_index = random.randint(0, max_start_index)
            else:
                start_index = 0
            
            # Lấy các từ liền mạch
            selected_words = words[start_index:start_index + num_words]
            
            # Đảm bảo câu có nghĩa (không bắt đầu bằng dấu câu)
            if selected_words and selected_words[0] in [',', '.', '!', '?', ';', ':']:
                if start_index + 1 < len(words):
                    selected_words = words[start_index + 1:start_index + num_words + 1]
            
            return ' '.join(selected_words).strip()
            
        except Exception as e:
            print(f"⚠️ Lỗi khi trích xuất từ: {e}")
            return "xin chào hệ thống"
    
    def get_voice_sentence_for_user(self, user_id):
        """Lấy câu nói từ recognized_text.txt của user - CẢI THIỆN"""
        try:
            user_dir = f"data/users_data/{user_id}"
            text_file = os.path.join(user_dir, "voice", "recognized_text.txt")
            
            if os.path.exists(text_file):
                with open(text_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Tìm tất cả các câu trong file
                sentences = []
                for line in content.split('\n'):
                    if "Văn bản nhận diện:" in line:
                        # Lấy phần sau "Văn bản nhận diện:"
                        sentence = line.split("Văn bản nhận diện:", 1)[1].strip()
                        if sentence:  # Chỉ thêm nếu có nội dung
                            sentences.append(sentence)
                
                # Nếu tìm thấy câu
                if sentences:
                    # Chọn ngẫu nhiên một câu
                    full_sentence = random.choice(sentences)
                    
                    # Trích xuất 3-4 từ liền mạch từ bất kỳ vị trí nào
                    short_sentence = self.extract_words_from_text(full_sentence)
                    
                    # Đảm bảo câu có ít nhất 2 từ
                    if len(short_sentence.split()) >= 2:
                        return short_sentence
            
            # Nếu không có file hoặc không lấy được câu, dùng câu ngắn ngẫu nhiên
            return self.get_random_short_sentence()
            
        except Exception as e:
            print(f"⚠️ Lỗi khi đọc recognized_text.txt: {e}")
            return self.get_random_short_sentence()
    
    def get_random_short_sentence(self):
        """Lấy câu ngắn 3-4 từ LIỀN MẠCH từ sentences.txt"""
        try:
            sentences = self.voice_recognition.load_sentences()
            if sentences:
                # Chọn ngẫu nhiên một câu đầy đủ
                full_sentence = random.choice(sentences)
                
                # Trích xuất 3-4 từ liền mạch từ bất kỳ vị trí nào
                words = full_sentence.split()
                
                if len(words) <= 3:
                    # Nếu câu ngắn, lấy toàn bộ
                    return full_sentence
                
                # Xác định số từ cần lấy (3 hoặc 4)
                num_words = random.choice([4])
                
                # Xác định vị trí bắt đầu ngẫu nhiên
                max_start_index = len(words) - num_words
                if max_start_index > 0:
                    start_index = random.randint(0, max_start_index)
                else:
                    start_index = 0
                
                # Lấy các từ liền mạch
                selected_words = words[start_index:start_index + num_words]
                
                return ' '.join(selected_words)
        except Exception as e:
            print(f"⚠️ Lỗi khi lấy câu ngắn: {e}")
        
        # Mặc định nếu có lỗi
        default_short = ["xin chào hệ thống", "bảo mật sinh trắc", "công nghệ nhận diện"]
        return random.choice(default_short)
    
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
    
    def draw_guide_on_frame(self, frame, guide_message, face_in_oval):
        """Vẽ hướng dẫn lên frame"""
        try:
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(frame_pil)
            
            try:
                font_guide = ImageFont.truetype(self.font.path, 18) if hasattr(self.font, 'path') else self.font
            except:
                font_guide = self.font
            
            guide_y = self.capture_zone['center_y'] - self.capture_zone['height']//2 - 40
            
            text_bbox = draw.textbbox((0, 0), guide_message, font=font_guide)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            text_x = self.capture_zone['center_x'] - text_width//2
            
            text_color = (255, 255, 255)
            
            bg_padding = 10
            draw.rectangle([(text_x - bg_padding, guide_y - bg_padding),
                           (text_x + text_width + bg_padding, guide_y + text_height + bg_padding)],
                          fill=(0, 0, 0, 180))
            
            draw.text((text_x, guide_y), guide_message, fill=text_color, font=font_guide)
            
            status_text = "VỪA KHUNG" if face_in_oval else "ĐIỀU CHỈNH"
            status_color = (0, 255, 0) if face_in_oval else (255, 255, 255)
            
            status_bbox = draw.textbbox((0, 0), status_text, font=font_guide)
            status_bg_padding = 5
            draw.rectangle([(5, 5),
                           (5 + (status_bbox[2]-status_bbox[0]) + status_bg_padding*2, 
                            5 + (status_bbox[3]-status_bbox[1]) + status_bg_padding*2)],
                          fill=(0, 0, 0, 180))
            
            draw.text((5 + status_bg_padding, 5 + status_bg_padding), status_text, 
                     fill=status_color, font=font_guide)
            
            return cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
            
        except Exception as e:
            print(f"⚠️ Lỗi khi vẽ hướng dẫn: {e}")
            return frame
    
    # ==================== CÁC PHƯƠNG THỨC ĐIỀU KHIỂN CAMERA ====================
    
    def start_camera(self):
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Lỗi", "Không thể mở camera!")
                return
            
            self.camera_active = True
            self.start_camera_btn.config(state="disabled")
            self.stop_camera_btn.config(state="normal")
            self.auth_button_btn.config(state="normal")
            
            self.reset_auth_state()
            self.clear_log()  # Xóa log cũ khi bắt đầu camera
            
            self.update_camera_frame()
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi khởi động camera: {str(e)}")
    
    def stop_camera(self):
        self.camera_active = False
        self.is_authenticating = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.start_camera_btn.config(state="normal")
        self.stop_camera_btn.config(state="disabled")
        self.auth_button_btn.config(state="disabled")
        
        self.reset_auth_state()
        
        self.camera_label.config(
            text="Camera đã dừng\n\nNhấn 'Bắt đầu Camera' để tiếp tục",
            background="black",
            foreground="white",
            image=''
        )
    
    def reset_auth_state(self):
        """Reset trạng thái xác thực"""
        self.auth_state = "idle"
        self.face_detected_time = 0
        self.face_lost_time = 0
        self.current_user_data = None
        self.face_similarity_score = 0
        self.voice_similarity_score = 0
        self.target_sentence = ""
        self.auth_start_time = 0
        self.current_face_in_oval = False
        self.current_perfect_face = None
        
        # Reset kết quả hiển thị
        self.auth_result_text = ""
        self.show_auth_result = False
        self.auth_result_success = False
        self.auth_result_time = 0
        
        # Reset icon trạng thái
        self.face_status_icon.config(text="❌")
        self.voice_status_icon.config(text="❌")
        self.countdown_label.config(text="")
    
    def update_camera_frame(self):
        if self.camera_active and self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.current_frame = frame_rgb.copy()
                
                self.current_face_in_oval = False
                self.current_perfect_face = None
                guide_message = self.guide_messages['perfect']
                
                if self.current_frame is not None:
                    gray = cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2GRAY)
                    faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
                    
                    for (x, y, w, h) in faces:
                        if self.check_face_in_oval((x, y, w, h)):
                            self.current_face_in_oval = True
                            self.current_perfect_face = (x, y, w, h)
                            break
                    
                    if not self.current_face_in_oval and len(faces) > 0:
                        guide_message = self.get_face_adjustment_guide(faces[0])
                
                # Kiểm tra mất khuôn mặt trong khi xác thực
                self.check_face_lost_during_auth()
                
                # Xử lý trạng thái xác thực
                self.process_auth_state()
                
                frame_with_oval = self.draw_oval_zone(frame_rgb, self.current_face_in_oval)
                frame_with_guide = self.draw_guide_on_frame(frame_with_oval, guide_message, self.current_face_in_oval)
                
                # Hiển thị câu nói nếu đang trong quá trình voice
                if self.auth_state in ["voice_prompt", "voice_recording", "voice_verifying"] and self.target_sentence:
                    frame_with_guide = self.draw_sentence_on_camera(frame_with_guide, self.target_sentence)
                
                # HIỂN THỊ KẾT QUẢ XÁC THỰC NẾU CÓ
                if self.show_auth_result and self.auth_result_text:
                    current_time = time.time()
                    if current_time - self.auth_result_time < self.result_display_duration:
                        frame_with_guide = self.draw_auth_result_on_camera(
                            frame_with_guide, 
                            self.auth_result_text,
                            self.auth_result_success
                        )
                    else:
                        # Hết thời gian hiển thị
                        self.show_auth_result = False
                        self.auth_result_text = ""
                
                frame_resized = cv2.resize(frame_with_guide, (640, 480))
                img = Image.fromarray(frame_resized)
                imgtk = ImageTk.PhotoImage(image=img)
                
                self.camera_label.configure(image=imgtk)
                self.camera_label.image = imgtk
            
            self.frame.after(10, self.update_camera_frame)
    
    def check_face_lost_during_auth(self):
        """Kiểm tra mất khuôn mặt trong khi đang xác thực"""
        current_time = time.time()
        
        # Chỉ kiểm tra khi đang trong quá trình xác thực
        if self.is_authenticating and self.auth_state not in ["idle", "complete"]:
            if not self.current_face_in_oval:
                if self.face_lost_time == 0:
                    self.face_lost_time = current_time
                else:
                    elapsed = current_time - self.face_lost_time
                    if elapsed >= self.face_lost_threshold:
                        # Mất mặt quá 2 giây, hủy chu trình
                        self.face_auth_failed("Khuôn mặt bị lệch khỏi khung quá lâu")
            else:
                self.face_lost_time = 0
    
    def process_auth_state(self):
        """Xử lý logic trạng thái xác thực"""
        current_time = time.time()
        
        # Kiểm tra cooldown giữa các chu trình
        if current_time - self.last_auth_time < self.auth_cooldown:
            return
        
        if self.auth_state == "idle":
            # Chỉ bắt đầu khi có khuôn mặt vừa khung và không đang xác thực
            if (self.current_face_in_oval and self.current_perfect_face 
                and not self.is_authenticating
                and (self.auto_auth_mode or self.auto_auth_var.get())):
                
                self.auth_state = "face_detected"
                self.face_detected_time = current_time
                self.last_auth_time = current_time
                self.auth_start_time = current_time
                self.face_lost_time = 0
                self.is_authenticating = True
        
        elif self.auth_state == "face_detected":
            if self.current_face_in_oval and self.current_perfect_face:
                elapsed = current_time - self.face_detected_time
                
                if elapsed >= self.face_hold_threshold:
                    self.auth_state = "face_verifying"
                    
                    auth_thread = threading.Thread(target=self.perform_face_authentication, 
                                                  args=(self.current_frame, self.current_perfect_face))
                    auth_thread.daemon = True
                    auth_thread.start()
            else:
                # Mất mặt trong khi đang đếm
                self.auth_state = "idle"
                self.face_detected_time = 0
                self.is_authenticating = False
                self.face_status_icon.config(text="❌")
    
    # src/ui/auth_tab.py - CHỈ SỬA HÀM perform_face_authentication
# Tìm hàm này (khoảng dòng 393) và sửa:

    def perform_face_authentication(self, frame, face_rect):
        """Thực hiện xác thực khuôn mặt - ĐÃ SỬA ĐỂ XỬ LÝ NHIỀU NGƯỜI"""
        try:
            print(f"🔍 Bắt đầu xác thực khuôn mặt...")
            print(f"   Khuôn mặt trong khung: {face_rect}")
            
            # SỬA: Truyền thêm thông tin face_rect để tìm đúng khuôn mặt
            embedding = self.face_recognition.extract_face_embedding(frame, face_rect)
            
            if embedding is None:
                self.frame.after(0, lambda: self.face_auth_failed("Không thể trích xuất embedding"))
                return
            
            print(f"✅ Đã trích xuất embedding thành công")
            
            self.database.load_data()
            users = self.database.users
            
            if not users:
                self.frame.after(0, lambda: self.face_auth_failed("Database trống!"))
                return
            
            best_match = None
            best_score = 0
            best_user_id = None
            
            for user_id, user_data in users.items():
                face_embeddings = user_data.get("face_embeddings", [])
                
                if not face_embeddings:
                    continue
                
                for stored_embedding in face_embeddings:
                    if stored_embedding:
                        try:
                            score = self.cosine_similarity(embedding, np.array(stored_embedding))
                            
                            if score > best_score:
                                best_score = score
                                best_match = user_data
                                best_user_id = user_id
                        except Exception as e:
                            print(f"⚠️ Lỗi khi tính similarity cho {user_id}: {e}")
            
            self.frame.after(0, lambda: self.face_auth_complete(best_match, best_user_id, best_score))
            
        except Exception as e:
            print(f"❌ Lỗi trong quá trình xác thực khuôn mặt: {e}")
            self.frame.after(0, lambda: self.face_auth_failed(f"Lỗi hệ thống: {str(e)}"))
    
    def face_auth_complete(self, user_data, user_id, similarity_score):
        """Xử lý khi xác thực khuôn mặt hoàn tất"""
        threshold = 0.6
        
        if user_data and similarity_score >= threshold:
            self.face_status_icon.config(text="✅")
            self.face_similarity_score = similarity_score
            self.current_user_data = user_data
            
            # Lấy câu nói từ recognized_text.txt
            self.target_sentence = self.get_voice_sentence_for_user(user_id)
            
            # Lấy voice embedding từ database để so sánh
            self.target_voice_embedding = None
            voice_embeddings_data = user_data.get("voice_embeddings", [])
            if voice_embeddings_data:
                try:
                    # Lấy embedding đầu tiên (gốc) cho target
                    self.target_voice_embedding = np.array(voice_embeddings_data[0])
                except Exception as e:
                    pass
            
            self.auth_state = "voice_prompt"
            
            # BẮT ĐẦU GHI ÂM NGAY (không chờ)
            self.start_voice_recording()
            
        else:
            self.face_auth_failed(f"Không khớp với user nào ({similarity_score:.0%})")
    
    def start_voice_recording(self):
        """Bắt đầu ghi âm giọng nói NGAY LẬP TỨC"""
        if self.auth_state != "voice_prompt" or not self.target_sentence:
            return
        
        self.auth_state = "voice_recording"
        
        voice_thread = threading.Thread(target=self.perform_voice_recording)
        voice_thread.daemon = True
        voice_thread.start()
    
    def perform_voice_recording(self):
        """Thực hiện ghi âm và xác thực giọng nói"""
        temp_audio_path = None
        try:
            temp_audio_path = f"temp_auth_voice_{int(time.time())}.wav"
            audio_path = self.voice_recognition.record_audio(duration=5, output_path=temp_audio_path)
            
            self.frame.after(0, lambda: self.start_voice_verification(audio_path))
                
        except Exception as e:
            print(f"❌ Lỗi ghi âm: {e}")
            # XÓA FILE TEMP NẾU CÓ LỖI
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                    print(f"🗑️ Đã xóa file temp do lỗi: {temp_audio_path}")
                except:
                    pass
            # SỬA LỖI SCOPE TRONG LAMBDA
            self.frame.after(0, lambda error=e: self.voice_auth_failed_exact("", 0, 0, f"Lỗi ghi âm: {error}"))
    
    def start_voice_verification(self, audio_path):
        """Bắt đầu xác minh giọng nói"""
        self.auth_state = "voice_verifying"
        
        verify_thread = threading.Thread(target=self.perform_voice_verification, args=(audio_path,))
        verify_thread.daemon = True
        verify_thread.start()
    
    def perform_voice_verification(self, audio_path):
        """Thực hiện xác thực giọng nói - KẾT HỢP 2 TIÊU CHÍ"""
        try:
            # 1. Nhận diện văn bản
            recorded_text = self.voice_recognition.recognize_speech(audio_path)
            
            # 2. Trích xuất embedding với Resemblyzer
            current_embedding = self.voice_recognition.extract_voice_embedding(audio_path)
            
            # Kiểm tra file audio
            if not os.path.exists(audio_path):
                self.frame.after(0, lambda: self.voice_auth_failed_exact("", 0, 0, "File audio không tồn tại"))
                return
            
            # 1. KIỂM TRA VĂN BẢN (PHẢI ĐÚNG TỪNG TỪ)
            recorded_words = recorded_text.lower().split() if recorded_text else []
            target_words = self.target_sentence.lower().split()
            
            # Kiểm tra số từ
            if len(recorded_words) != len(target_words):
                self.frame.after(0, lambda: self.voice_auth_failed_exact(
                    recorded_text, 0, 0, f"Số từ không khớp: {len(recorded_words)}/{len(target_words)}"
                ))
                return
            
            # Kiểm tra từng từ
            correct_words = 0
            wrong_words_info = []
            
            for i in range(len(target_words)):
                if i < len(recorded_words) and recorded_words[i] == target_words[i]:
                    correct_words += 1
                else:
                    if i < len(recorded_words):
                        wrong_words_info.append(f"'{recorded_words[i]}' (đúng: '{target_words[i]}')")
            
            text_similarity = correct_words / len(target_words)
            
            # 2. KIỂM TRA EMBEDDING VỚI DATABASE (BEST MATCH)
            embedding_similarity = 0.0
            if current_embedding is not None and self.current_user_data:
                user_id = self.current_user_data.get("user_id")
                
                # Sử dụng BEST MATCH từ database mới
                embedding_similarity = self.database.get_best_voice_match(user_id, current_embedding)
                
                self.log_message(f"🎤 Voice similarity (best match): {embedding_similarity:.2%}")
            
            # 3. KẾT HỢP 2 TIÊU CHÍ:
            # - Phải đúng 100% từng từ (text_similarity == 1.0)
            # - Embedding similarity ≥ 70%
            text_correct = text_similarity == 1.0
            embedding_ok = embedding_similarity >= 0.70
            
            if text_correct and embedding_ok:
                self.voice_similarity_score = embedding_similarity
                self.frame.after(0, lambda: self.voice_auth_complete(
                    recorded_text, text_similarity, embedding_similarity
                ))
            else:
                reason = ""
                if not text_correct:
                    reason += f"Sai {len(target_words)-correct_words}/{len(target_words)} từ. "
                if not embedding_ok:
                    reason += f"Giọng nói không khớp ({embedding_similarity:.0%}<70%)"
                
                self.frame.after(0, lambda: self.voice_auth_failed_exact(
                    recorded_text, text_similarity, embedding_similarity, reason
                ))
            
                        # Xóa file tạm
            try:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
                    print(f"🗑️ Đã xóa file temp sau xác thực: {audio_path}")
            except Exception as e:
                print(f"⚠️ Không thể xóa file temp: {e}")
                
        except Exception as e:
            print(f"❌ Lỗi xác thực giọng nói: {e}")
            # XÓA FILE TEMP NẾU CÓ LỖI
            if audio_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                    print(f"🗑️ Đã xóa file temp do lỗi xác thực: {audio_path}")
                except:
                    pass
            # SỬA LỖI SCOPE TRONG LAMBDA
            self.frame.after(0, lambda error=e: self.voice_auth_failed_exact(
                "", 0, 0, f"Lỗi hệ thống: {error}"
            ))
    
    def voice_auth_failed_exact(self, recorded_text, text_similarity, embedding_similarity, reason):
        """Xử lý khi xác thực giọng nói thất bại"""
        self.voice_status_icon.config(text="❌")
        
        # HIỂN THỊ KẾT QUẢ TRÊN CAMERA
        self.show_auth_result_on_camera(" XÁC THỰC THẤT BẠI", False)

        # Log thất bại
        self.show_final_result(
            success=False,
            user_name=self.current_user_data.get("user_name") if self.current_user_data else None,
            user_id=self.current_user_data.get("user_id") if self.current_user_data else None,
            face_score=self.face_similarity_score,
            text_score=text_similarity,
            voice_score=embedding_similarity,
            reason=reason,
            recorded_text=recorded_text
        )
        
        # XÓA FILE TEMP
        self.cleanup_temp_files()

        # Kết thúc chu trình
        self.end_auth_cycle()
        
    
    def voice_auth_complete(self, recorded_text, text_similarity, embedding_similarity):
        """Xử lý khi xác thực giọng nói thành công"""
        self.voice_status_icon.config(text="✅")
        
        # Tính tổng thời gian xác thực
        total_time = time.time() - self.auth_start_time

        # HIỂN THỊ KẾT QUẢ TRÊN CAMERA
        self.show_auth_result_on_camera("XÁC THỰC THÀNH CÔNG",True)
        
        # Hiển thị kết quả thành công
        self.show_final_result(
            success=True,
            user_name=self.current_user_data.get("user_name", "Unknown"),
            user_id=self.current_user_data.get("user_id", "Unknown"),
            face_score=self.face_similarity_score,
            text_score=text_similarity,
            voice_score=embedding_similarity,
            reason=None,
            recorded_text=recorded_text,
            total_time=total_time
        )
        
        # XÓA FILE TEMP
        self.cleanup_temp_files()

        # Kết thúc chu trình
        self.end_auth_cycle()
    
    def end_auth_cycle(self):
        """Kết thúc một chu trình xác thực"""
        self.auth_state = "complete"
        self.is_authenticating = False
        
        # Reset trạng thái sau 3 giây (cooldown)
        self.frame.after(3000, self.reset_auth_state)

    def show_auth_result_on_camera(self, result_text, is_success=True):
        """Hiển thị kết quả xác thực trên camera"""
        self.auth_result_text = result_text
        self.auth_result_success = is_success
        self.auth_result_time = time.time()
        self.show_auth_result = True
    
    def face_auth_failed(self, reason):
        """Xử lý khi xác thực khuôn mặt thất bại"""
        self.face_status_icon.config(text="❌")

        # HIỂN THỊ KẾT QUẢ TRÊN CAMERA
        self.show_auth_result_on_camera("XÁC THỰC THẤT BẠI", False)
        
        # Log thất bại
        self.show_final_result(
            success=False,
            user_name=None,
            user_id=None,
            face_score=0,
            text_score=0,
            voice_score=0,
            reason=reason
        )
        
        # Kết thúc chu trình
        self.end_auth_cycle()
        
           
    def show_final_result(self, success, user_name, user_id, face_score, text_score, voice_score, 
                         reason=None, recorded_text=None, total_time=0):
        """Hiển thị kết quả cuối cùng trong log"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        separator = "=" * 50
        
        self.log_text.delete(1.0, tk.END)  # CHỈ HIỂN THỊ KẾT QUẢ CUỐI CÙNG
        
        if success:
            result_text = f"\n{separator}\n"
            result_text += "✅ XÁC THỰC THÀNH CÔNG\n"
            result_text += f"{separator}\n"
            result_text += f"🕒 Thời gian: {timestamp}\n"
            result_text += f"👤 Người dùng: {user_name}\n"
            result_text += f"🆔 User ID: {user_id}\n"
            result_text += f"📊 Độ tương đồng khuôn mặt: {face_score:.2%}\n"
            result_text += f"🔤 Độ chính xác văn bản: {text_score:.2%}\n"
            result_text += f"🎤 Độ tương đồng giọng nói: {voice_score:.2%}\n"
            result_text += f"🎤 Câu đã xác minh: '{self.target_sentence}'\n"
            if recorded_text:
                result_text += f"🗣️ Câu đã nói: '{recorded_text}'\n"
            result_text += f"⏱️ Tổng thời gian: {total_time:.1f} giây\n"
            result_text += f"{separator}\n"
            
            self.log_text.insert(tk.END, result_text)
            self.log_text.tag_config("success", foreground="green")
            self.log_text.tag_add("success", "1.0", "end")
            
        else:
            result_text = f"\n{separator}\n"
            result_text += "❌ XÁC THỰC THẤT BẠI\n"
            result_text += f"{separator}\n"
            result_text += f"🕒 Thời gian: {timestamp}\n"
            if user_name:
                result_text += f"👤 Người dùng: {user_name}\n"
                result_text += f"🆔 User ID: {user_id}\n"
            result_text += f"📊 Độ tương đồng khuôn mặt: {face_score:.2%}\n"
            result_text += f"🔤 Độ chính xác văn bản: {text_score:.2%}\n"
            result_text += f"🎤 Độ tương đồng giọng nói: {voice_score:.2%}\n"
            if recorded_text:
                result_text += f"🎤 Câu cần nói: '{self.target_sentence}'\n"
                result_text += f"🗣️ Câu đã nói: '{recorded_text}'\n"
            result_text += f"❌ Lý do: {reason}\n"
            result_text += f"{separator}\n"
            
            self.log_text.insert(tk.END, result_text)
            self.log_text.tag_config("error", foreground="red")
            self.log_text.tag_add("error", "1.0", "end")
        
        self.log_text.see(tk.END)
    
    def toggle_auto_auth(self):
        self.auto_auth_mode = self.auto_auth_var.get()
        
        if self.auto_auth_mode:
            self.countdown_label.config(text="Tự động: BẬT", foreground="green")
            self.auth_button_btn.config(state="disabled")
        else:
            self.countdown_label.config(text="Tự động: TẮT", foreground="red")
            self.auth_button_btn.config(state="normal")
    
    def manual_authentication(self):
        if not self.camera_active or self.current_frame is None:
            messagebox.showwarning("Cảnh báo", "Camera chưa được bật!")
            return
        
        if self.is_authenticating or self.auth_state != "idle":
            return
        
        if not self.current_face_in_oval or not self.current_perfect_face:
            messagebox.showwarning("Cảnh báo", "Vui lòng đưa khuôn mặt vào khung hình bầu dục!")
            return
        
        current_time = time.time()
        if current_time - self.last_auth_time < self.auth_cooldown:
            remaining = self.auth_cooldown - (current_time - self.last_auth_time)
            messagebox.showwarning("Cảnh báo", f"Vui lòng chờ thêm {remaining:.1f} giây!")
            return
        
        self.is_authenticating = True
        self.auth_state = "face_detected"
        self.face_detected_time = time.time()
        self.last_auth_time = time.time()
        self.auth_start_time = time.time()
        
        self.frame.after(3000, lambda: self.start_face_authentication(self.current_perfect_face))
    
    def start_face_authentication(self, perfect_face):
        if self.auth_state != "face_detected":
            return
        
        self.auth_state = "face_verifying"
        
        auth_thread = threading.Thread(target=self.perform_face_authentication, 
                                      args=(self.current_frame, perfect_face))
        auth_thread.daemon = True
        auth_thread.start()
    
    def cosine_similarity(self, vec1, vec2):
        """Tính cosine similarity giữa hai vector"""
        try:
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
        except:
            return 0
    
    def clear_log(self):
        """Xóa toàn bộ log kết quả"""
        self.log_text.delete(1.0, tk.END)

    def cleanup_temp_files(self):
        """Xóa tất cả file temp_auth_voice_*.wav"""
        try:
            import glob
            temp_files = glob.glob("temp_auth_voice_*.wav")
            for temp_file in temp_files:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                    print(f"🗑️ Đã xóa file temp: {temp_file}")
        except Exception as e:
            print(f"⚠️ Không thể xóa file temp: {e}")