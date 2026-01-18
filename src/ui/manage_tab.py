# src/ui/manage_tab.py
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import json
import os
from datetime import datetime
from PIL import Image, ImageTk
import cv2
from src.data.database import DatabaseManager

class ManageTab:
    def __init__(self, parent):
        self.parent = parent
        self.frame = ttk.Frame(parent)
        self.database = DatabaseManager()
        self.setup_ui()
        self.load_users()
        
    def setup_ui(self):
        title_label = ttk.Label(self.frame, text="QUẢN LÝ NGƯỜI DÙNG", 
                               font=("Arial", 16, "bold"))
        title_label.pack(pady=10)
        
        controls_frame = ttk.Frame(self.frame)
        controls_frame.pack(fill="x", padx=20, pady=10)
        
        refresh_btn = ttk.Button(controls_frame, text="Làm mới danh sách", 
                                command=self.load_users)
        refresh_btn.pack(side="left", padx=5)
        
        view_json_btn = ttk.Button(controls_frame, text="Mở file JSON", 
                                  command=self.open_json_file)
        view_json_btn.pack(side="left", padx=5)
        
        delete_btn = ttk.Button(controls_frame, text="Xóa User đã chọn", 
                               command=self.delete_selected_user)
        delete_btn.pack(side="left", padx=5)
        
        export_btn = ttk.Button(controls_frame, text="Export dữ liệu", 
                               command=self.export_data)
        export_btn.pack(side="left", padx=5)
        
        table_frame = ttk.LabelFrame(self.frame, text="Danh sách người dùng")
        table_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        columns = ("user_id", "user_name", "created_at", "face_data", "voice_data")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=15)
        
        self.tree.heading("user_id", text="User ID")
        self.tree.heading("user_name", text="Tên người dùng")
        self.tree.heading("created_at", text="Ngày tạo")
        self.tree.heading("face_data", text="Dữ liệu khuôn mặt")
        self.tree.heading("voice_data", text="Dữ liệu giọng nói")
        
        self.tree.column("user_id", width=150, anchor="center")
        self.tree.column("user_name", width=150, anchor="center")
        self.tree.column("created_at", width=120, anchor="center")
        self.tree.column("face_data", width=120, anchor="center")
        self.tree.column("voice_data", width=120, anchor="center")
        
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        details_frame = ttk.LabelFrame(self.frame, text="Thông tin chi tiết")
        details_frame.pack(fill="x", padx=20, pady=10)
        
        self.details_text = scrolledtext.ScrolledText(details_frame, height=10, wrap="word", font=("Arial", 10))
        self.details_text.pack(fill="both", expand=True, padx=10, pady=10)
        
        stats_frame = ttk.Frame(self.frame)
        stats_frame.pack(fill="x", padx=20, pady=5)
        
        self.stats_label = ttk.Label(stats_frame, text="Tổng số user: 0", font=("Arial", 10, "bold"))
        self.stats_label.pack(side="left")
        
        self.tree.bind("<<TreeviewSelect>>", self.on_user_select)
        
    def load_users(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        self.database.load_data()
        users = self.database.get_all_users()
        
        print(f"🔍 Đang tải {len(users)} users từ database...")
        
        for user in users:
            user_id, user_name, created_at = user
            
            user_details = self.database.get_user_details(user_id)
            face_info = "Không có"
            voice_info = "Không có"
            
            if user_details:
                face_embeddings = user_details.get("face_embeddings", [])
                voice_embedding = user_details.get("voice_embedding")
                
                if face_embeddings and len(face_embeddings) > 0:
                    face_info = f"{len(face_embeddings)} embeddings"
                if voice_embedding:
                    voice_info = "Có dữ liệu"
            
            formatted_date = created_at
            
            self.tree.insert("", "end", values=(
                user_id, 
                user_name, 
                formatted_date, 
                face_info, 
                voice_info
            ))
            
            print(f"✅ Đã thêm user: {user_name} ({user_id})")
        
        total_users = len(users)
        users_with_face = 0
        users_with_voice = 0
        
        for user in users:
            user_details = self.database.get_user_details(user[0])
            if user_details:
                if user_details.get("face_embeddings"):
                    users_with_face += 1
                if user_details.get("voice_embedding"):
                    users_with_voice += 1
        
        stats_text = f"Tổng số user: {total_users} | Có khuôn mặt: {users_with_face} | Có giọng nói: {users_with_voice}"
        self.stats_label.config(text=stats_text)
        
        self.details_text.delete(1.0, tk.END)
        if total_users > 0:
            self.details_text.insert(1.0, f"Đã tải {total_users} user. Chọn một user để xem thông tin chi tiết...")
        else:
            self.details_text.insert(1.0, "Chưa có user nào. Hãy đăng ký user mới trong tab Đăng ký.")
    
    def on_user_select(self, event):
        selected_items = self.tree.selection()
        if not selected_items:
            return
        
        selected_item = selected_items[0]
        user_data = self.tree.item(selected_item, "values")
        user_id = user_data[0]
        
        self.database.load_data()
        user_details = self.database.get_user_details(user_id)
        
        if user_details:
            self.display_user_details(user_details)
    
    def display_user_details(self, user_data):
        user_id = user_data["user_id"]
        user_name = user_data["user_name"]
        created_at = user_data["created_at"]
        face_embeddings = user_data.get("face_embeddings", [])
        voice_embedding = user_data.get("voice_embedding")
        face_images = user_data.get("face_images", [])
        voice_file = user_data.get("voice_file")
        user_directory = user_data.get("user_directory")
        
        details = "📋 THÔNG TIN CHI TIẾT USER\n"
        details += "=" * 50 + "\n"
        details += f"👤 Tên người dùng: {user_name}\n"
        details += f"🆔 User ID: {user_id}\n"
        details += f"📅 Ngày đăng ký: {created_at}\n"
        
        details += "\n📊 DỮ LIỆU SINH TRẮC HỌC\n"
        details += "-" * 30 + "\n"
        
        if face_embeddings and len(face_embeddings) > 0:
            details += f"📷 DỮ LIỆU KHUÔN MẶT:\n"
            details += f"   • Số lượng embeddings: {len(face_embeddings)}\n"
            details += f"   • Kích thước mỗi vector: {len(face_embeddings[0])} dimensions\n"
        else:
            details += f"📷 DỮ LIỆU KHUÔN MẶT: Chưa có dữ liệu\n"
        
        if voice_embedding:
            details += f"\n🎤 DỮ LIỆU GIỌNG NÓI:\n"
            details += f"   • Kích thước vector: {len(voice_embedding)} dimensions\n"
        else:
            details += f"\n🎤 DỮ LIỆU GIỌNG NÓI: Chưa có dữ liệu\n"
        
        details += "\n📁 DỮ LIỆU MEDIA ĐÃ LƯU\n"
        details += "-" * 30 + "\n"
        
        if face_images and len(face_images) > 0:
            details += f"🖼️ ẢNH KHUÔN MẶT: {len(face_images)} ảnh\n"
            for i, img_path in enumerate(face_images):
                if os.path.exists(img_path):
                    details += f"   • Ảnh {i+1}: {os.path.basename(img_path)}\n"
        else:
            details += f"🖼️ ẢNH KHUÔN MẶT: Chưa có ảnh\n"
        
        if voice_file and os.path.exists(voice_file):
            file_size = os.path.getsize(voice_file)
            details += f"🎵 FILE GHI ÂM: {os.path.basename(voice_file)}\n"
            details += f"   • Kích thước: {file_size} bytes\n"
        else:
            details += f"🎵 FILE GHI ÂM: Chưa có file\n"
        
        details += "\n💾 THÔNG TIN LƯU TRỮ\n"
        details += "-" * 30 + "\n"
        details += f"📍 Thư mục user: {user_directory}\n"
        details += f"📝 Định dạng: JSON + Media files\n"
        
        self.details_text.delete(1.0, tk.END)
        self.details_text.insert(1.0, details)
        
        self.add_media_buttons(user_data)
    
    def add_media_buttons(self, user_data):
        for widget in self.frame.winfo_children():
            if hasattr(widget, 'is_media_button') and widget.is_media_button:
                widget.destroy()
        
        face_images = user_data.get("face_images", [])
        voice_file = user_data.get("voice_file")
        
        media_frame = ttk.Frame(self.frame)
        media_frame.pack(fill="x", padx=20, pady=5)
        media_frame.is_media_button = True
        
        if face_images and len(face_images) > 0:
            view_faces_btn = ttk.Button(media_frame, text="Xem ảnh khuôn mặt", 
                                      command=lambda: self.view_face_images(face_images))
            view_faces_btn.pack(side="left", padx=5)
            view_faces_btn.is_media_button = True
        
        if voice_file and os.path.exists(voice_file):
            play_voice_btn = ttk.Button(media_frame, text="Nghe giọng nói", 
                                      command=lambda: self.play_voice(voice_file))
            play_voice_btn.pack(side="left", padx=5)
            play_voice_btn.is_media_button = True
    
    def view_face_images(self, image_paths):
        if not image_paths:
            messagebox.showinfo("Thông tin", "Không có ảnh để hiển thị!")
            return
        
        image_window = tk.Toplevel(self.frame)
        image_window.title("Ảnh khuôn mặt đã lưu")
        image_window.geometry("800x600")
        
        notebook = ttk.Notebook(image_window)
        
        for i, img_path in enumerate(image_paths):
            if os.path.exists(img_path):
                frame = ttk.Frame(notebook)
                notebook.add(frame, text=f"Ảnh {i+1}")
                
                img = Image.open(img_path)
                img = img.resize((600, 400), Image.Resampling.LANCZOS)
                img_tk = ImageTk.PhotoImage(img)
                
                img_label = ttk.Label(frame, image=img_tk)
                img_label.image = img_tk
                img_label.pack(pady=10)
                
                path_label = ttk.Label(frame, text=f"Đường dẫn: {img_path}", font=("Arial", 9))
                path_label.pack()
        
        notebook.pack(fill="both", expand=True, padx=10, pady=10)
    
    def play_voice(self, voice_path):
        if not voice_path or not os.path.exists(voice_path):
            messagebox.showinfo("Thông tin", "Không có file ghi âm!")
            return
        
        try:
            if os.name == 'nt':
                os.startfile(voice_path)
            elif os.name == 'posix':
                os.system(f'open "{voice_path}"')
            
            messagebox.showinfo("Thành công", f"Đang mở file ghi âm: {os.path.basename(voice_path)}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở file ghi âm: {str(e)}")
    
    def delete_selected_user(self):
        selected_items = self.tree.selection()
        if not selected_items:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn user để xóa!")
            return
        
        selected_item = selected_items[0]
        user_data = self.tree.item(selected_item, "values")
        user_id = user_data[0]
        user_name = user_data[1]
        
        confirm = messagebox.askyesno(
            "Xác nhận xóa", 
            f"Bạn có chắc muốn xóa user này?\n\n👤 {user_name}\n🆔 {user_id}\n\nDữ liệu sinh trắc học sẽ bị mất vĩnh viễn!"
        )
        
        if confirm:
            success = self.database.delete_user(user_id)
            if success:
                messagebox.showinfo("Thành công", f"Đã xóa user {user_name} thành công!")
                self.load_users()
            else:
                messagebox.showerror("Lỗi", "Không thể xóa user!")
    
    def open_json_file(self):
        json_path = "data/database/users.json"
        
        if not os.path.exists(json_path):
            messagebox.showinfo("Thông tin", "Chưa có file users.json nào được tạo!")
            return
        
        try:
            file_size = os.path.getsize(json_path)
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                user_count = len(data)
            
            if os.name == 'nt':
                os.startfile(json_path)
            elif os.name == 'posix':
                os.system(f'open "{json_path}"')
            
            messagebox.showinfo(
                "Thành công", 
                f"Đã mở file JSON!\n\n"
                f"📍 Vị trí: {json_path}\n"
                f"📊 Số user: {user_count}\n"
                f"💾 Kích thước: {file_size} bytes"
            )
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở file: {str(e)}")
    
    def export_data(self):
        try:
            self.database.load_data()
            users = self.database.get_all_users()
            
            if not users:
                messagebox.showinfo("Thông tin", "Không có dữ liệu để export!")
                return
            
            export_path = "data/user_export.txt"
            os.makedirs(os.path.dirname(export_path), exist_ok=True)
            
            with open(export_path, 'w', encoding='utf-8') as f:
                f.write("=== EXPORT DỮ LIỆU NGƯỜI DÙNG ===\n")
                f.write(f"Thời gian export: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 50 + "\n\n")
                
                for i, user in enumerate(users, 1):
                    user_id, user_name, created_at = user
                    user_details = self.database.get_user_details(user_id)
                    
                    f.write(f"USER {i}:\n")
                    f.write(f"  ID: {user_id}\n")
                    f.write(f"  Tên: {user_name}\n")
                    f.write(f"  Ngày tạo: {created_at}\n")
                    
                    if user_details:
                        face_embeddings = user_details.get("face_embeddings", [])
                        voice_embedding = user_details.get("voice_embedding")
                        
                        f.write(f"  Khuôn mặt: {len(face_embeddings)} embeddings\n")
                        f.write(f"  Giọng nói: {'Có' if voice_embedding else 'Không'}\n")
                    
                    f.write("\n")
            
            messagebox.showinfo(
                "Export thành công", 
                f"Đã export dữ liệu của {len(users)} user!\n\n"
                f"📍 File: {export_path}"
            )
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể export dữ liệu: {str(e)}")