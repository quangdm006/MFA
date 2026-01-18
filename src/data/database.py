import json
import librosa
import librosa.effects
import os
from datetime import datetime
import numpy as np
import cv2
from scipy import signal

class DatabaseManager:
    def __init__(self, db_path="data/database/users.json"):
        self.db_path = db_path
        self.users_data_dir = "data/users_data"
        self.users = {}
        self.init_database()
    
    def init_database(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        os.makedirs(self.users_data_dir, exist_ok=True)
        
        if os.path.exists(self.db_path):
            self.load_data()
        else:
            self.users = {}
            self.save_data()
        print("✅ JSON database initialized successfully")
    
    def load_data(self):
        try:
            with open(self.db_path, 'r', encoding='utf-8') as f:
                self.users = json.load(f)
            print(f"✅ Loaded {len(self.users)} users from database")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"⚠️ Error loading database: {e}")
            self.users = {}
    
    def save_data(self):
        try:
            with open(self.db_path, 'w', encoding='utf-8') as f:
                json.dump(self.users, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"❌ Error saving data: {e}")
            return False
    
    def create_user_directory(self, user_id):
        """Tạo thư mục cho user"""
        user_dir = os.path.join(self.users_data_dir, user_id)
        faces_dir = os.path.join(user_dir, "faces")
        voice_dir = os.path.join(user_dir, "voice")
        
        os.makedirs(faces_dir, exist_ok=True)
        os.makedirs(voice_dir, exist_ok=True)
        
        return user_dir, faces_dir, voice_dir
    
    def save_face_images(self, faces_dir, face_frames):
        """Lưu ảnh khuôn mặt vào thư mục"""
        saved_paths = []
        for i, frame in enumerate(face_frames):
            if frame is not None and frame.size > 0:
                # Chuyển RGB sang BGR cho OpenCV
                if len(frame.shape) == 3 and frame.shape[2] == 3:  # RGB
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                else:
                    frame_bgr = frame
                
                face_path = os.path.join(faces_dir, f"face_{i+1}.jpg")
                success = cv2.imwrite(face_path, frame_bgr)
                if success:
                    saved_paths.append(face_path)
                    print(f"✅ Đã lưu ảnh khuôn mặt: {face_path}")
                else:
                    print(f"❌ Lỗi khi lưu ảnh: {face_path}")
        return saved_paths
    
    def save_voice_recording(self, voice_dir, audio_path=None):
        """Lưu file ghi âm với preprocessing"""
        try:
            voice_path = os.path.join(voice_dir, "voice.wav")
            
            print(f"🔊 Đang lưu voice recording...")
            print(f"   - Thư mục đích: {voice_dir}")
            print(f"   - File nguồn: {audio_path}")
            
            if audio_path and os.path.exists(audio_path):
                # PREPROCESS AUDIO TRƯỚC KHI LƯU
                processed_path = self.preprocess_audio(audio_path, voice_path)
                print(f"✅ Đã xử lý và lưu file ghi âm: {processed_path}")
                
                # Kiểm tra kích thước file
                if os.path.exists(processed_path):
                    file_size = os.path.getsize(processed_path)
                    print(f"✅ Kích thước file: {file_size} bytes")
                return processed_path
            else:
                print(f"❌ Không thể lưu file ghi âm: file nguồn không tồn tại")
                return None
                
        except Exception as e:
            print(f"❌ Lỗi khi lưu file ghi âm: {e}")
            return None
    
    def preprocess_audio(self, input_path, output_path):
        """
        PREPROCESSING ÂM THANH - CẢI THIỆN CHẤT LƯỢNG
        """
        try:
            import librosa
            import soundfile as sf
            
            print(f"🎵 Đang xử lý audio: {os.path.basename(input_path)}")
            
            # Load audio với sampling rate 16000 (Resemblyzer yêu cầu)
            y, sr = librosa.load(input_path, sr=16000)
            
            if y is None or len(y) == 0:
                print(f"❌ Audio file rỗng: {input_path}")
                # Fallback: copy file gốc
                import shutil
                shutil.copy2(input_path, output_path)
                return output_path
            
            original_length = len(y) / sr
            print(f"   📏 Độ dài gốc: {original_length:.2f}s")
            
            # 1. NORMALIZE VOLUME
            y = self.normalize_volume(y)
            
            # 2. NOISE REDUCTION (đơn giản)
            y = self.simple_noise_reduction(y, sr)
            
            # 3. VOICE ACTIVITY DETECTION (VAD)
            y = self.voice_activity_detection(y, sr)
            
            # 4. REMOVE SILENCE
            y = self.remove_silence(y)
            
            # 5. BANDPASS FILTER (300-3400Hz cho giọng nói)
            y = self.bandpass_filter(y, sr)
            
            processed_length = len(y) / sr
            print(f"   📏 Độ dài sau xử lý: {processed_length:.2f}s")
            
            # Kiểm tra độ dài tối thiểu
            if processed_length < 0.5:  # Ít nhất 0.5 giây
                print(f"⚠️ Âm thanh quá ngắn sau xử lý, dùng bản gốc")
                # Load lại bản gốc
                y, sr = librosa.load(input_path, sr=16000)
                y = self.normalize_volume(y)
            
            # Lưu file đã xử lý
            sf.write(output_path, y, sr)
            
            print(f"✅ Đã xử lý và lưu: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"❌ Lỗi trong audio preprocessing: {e}")
            # Fallback: copy file gốc
            try:
                import shutil
                shutil.copy2(input_path, output_path)
                return output_path
            except:
                return input_path
    
    def normalize_volume(self, y):
        """Chuẩn hóa âm lượng"""
        try:
            rms = np.sqrt(np.mean(y**2))
            if rms > 0:
                target_rms = 0.1  # RMS mục tiêu
                y_normalized = y * (target_rms / rms)
                # Giới hạn amplitude để tránh clipping
                y_normalized = np.clip(y_normalized, -1.0, 1.0)
                return y_normalized
        except Exception as e:
            print(f"⚠️ Lỗi volume normalization: {e}")
        return y
    
    def simple_noise_reduction(self, y, sr):
        """Giảm nhiễu đơn giản bằng spectral gating"""
        try:
            if len(y) > sr * 0.3:  # Ít nhất 0.3 giây
                # Tính spectrogram
                D = librosa.stft(y)
                magnitude = np.abs(D)
                
                # Ước tính noise từ 50 frame đầu
                noise_estimate = np.mean(magnitude[:, :50], axis=1, keepdims=True)
                
                # Spectral subtraction
                magnitude_clean = np.maximum(magnitude - 0.3 * noise_estimate, 0)
                
                # Khôi phục phase
                phase = np.angle(D)
                D_clean = magnitude_clean * np.exp(1j * phase)
                
                # Inverse STFT
                y_clean = librosa.istft(D_clean)
                return y_clean
        except Exception as e:
            print(f"⚠️ Lỗi noise reduction: {e}")
        return y
    
    def voice_activity_detection(self, y, sr):
        """Phát hiện phần có giọng nói"""
        try:
            frame_length = int(sr * 0.025)  # 25ms
            hop_length = int(sr * 0.01)     # 10ms
            
            if len(y) < frame_length:
                return y
            
            # Tính energy
            energy = np.array([
                np.sum(y[i:i+frame_length]**2)
                for i in range(0, len(y)-frame_length, hop_length)
            ])
            
            if len(energy) == 0:
                return y
            
            # Ngưỡng energy (lấy 30th percentile)
            threshold = np.percentile(energy, 30)
            
            # Tìm frames có voice
            voice_frames = energy > threshold
            
            if not np.any(voice_frames):
                return y
            
            # Tìm khoảng liên tục có voice
            indices = np.where(voice_frames)[0]
            start_idx = indices[0] * hop_length
            end_idx = min(indices[-1] * hop_length + frame_length, len(y))
            
            return y[start_idx:end_idx]
            
        except Exception as e:
            print(f"⚠️ Lỗi VAD: {e}")
        return y
    
    def remove_silence(self, y, top_db=20):
        """Cắt bỏ khoảng lặng"""
        try:
            if len(y) > 0:
                y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
                return y_trimmed
        except Exception as e:
            print(f"⚠️ Lỗi remove silence: {e}")
        return y
    
    def bandpass_filter(self, y, sr):
        """Lọc bandpass cho tần số giọng nói"""
        try:
            nyquist = sr / 2
            low = 300 / nyquist
            high = 3400 / nyquist
            
            # Butterworth filter order 4
            b, a = signal.butter(4, [low, high], btype='band')
            y_filtered = signal.filtfilt(b, a, y)
            
            return y_filtered
        except Exception as e:
            print(f"⚠️ Lỗi bandpass filter: {e}")
        return y
    
    def augment_embedding(self, original_embedding, num_augments=3):
        """
        TẠO AUGMENTED EMBEDDINGS TỪ EMBEDDING GỐC
        Giúp cải thiện độ ổn định xác thực
        """
        augmented = []
        
        if original_embedding is None:
            return []
        
        try:
            for i in range(num_augments):
                # 1. Add Gaussian noise (mức độ tăng dần)
                noise_level = 0.005 + (i * 0.003)
                noise = np.random.normal(0, noise_level, original_embedding.shape)
                aug1 = original_embedding + noise
                augmented.append(aug1)
                
                # 2. Scale embedding (nhẹ)
                scale = 0.95 + (i * 0.02)  # 0.95, 0.97, 0.99
                aug2 = original_embedding * scale
                augmented.append(aug2)
                
                # 3. Random dropout cho một số features
                if i < 2:  # Chỉ làm 2 lần đầu
                    dropout_mask = np.random.binomial(1, 0.85, original_embedding.shape)
                    aug3 = original_embedding * dropout_mask
                    augmented.append(aug3)
            
            # Chỉ lấy số lượng cần
            return augmented[:num_augments]
            
        except Exception as e:
            print(f"⚠️ Lỗi augment embedding: {e}")
            return []
    
    def save_user_with_augmented_embeddings(self, user_id, user_name, face_embeddings, voice_embedding, 
                                           face_frames=None, voice_path=None, augment_embeddings=True):
        """
        Lưu user với AUGMENTED VOICE EMBEDDINGS
        """
        try:
            # Tạo thư mục cho user
            user_dir, faces_dir, voice_dir = self.create_user_directory(user_id)
            
            # Lưu ảnh khuôn mặt
            face_image_paths = []
            if face_frames and len(face_frames) > 0:
                print(f"🖼️ Đang lưu {len(face_frames)} ảnh khuôn mặt...")
                face_image_paths = self.save_face_images(faces_dir, face_frames)
            else:
                print("⚠️ Không có ảnh khuôn mặt để lưu")
            
            # Lưu file ghi âm VỚI PREPROCESSING
            voice_file_path = None
            if voice_path:
                print(f"🎤 Đang lưu file ghi âm từ: {voice_path}")
                voice_file_path = self.save_voice_recording(voice_dir, voice_path)
            else:
                print("⚠️ Không có đường dẫn file ghi âm")
            
            # AUGMENT VOICE EMBEDDINGS
            voice_embeddings_list = []
            if voice_embedding is not None and augment_embeddings:
                # Tạo augmented embeddings
                augmented_embeddings = self.augment_embedding(voice_embedding, num_augments=3)
                
                # Kết hợp embedding gốc và augmented
                voice_embeddings_list = [voice_embedding] + augmented_embeddings
                print(f"🔊 Đã tạo {len(voice_embeddings_list)} voice embeddings (1 gốc + {len(augmented_embeddings)} augmented)")
            elif voice_embedding is not None:
                voice_embeddings_list = [voice_embedding]
            
            # Lưu dữ liệu
            user_data = {
                "user_id": user_id,
                "user_name": user_name,
                "face_embeddings": [emb.tolist() for emb in face_embeddings] if face_embeddings else [],
                "voice_embeddings": [emb.tolist() for emb in voice_embeddings_list],  # LƯU NHIỀU EMBEDDINGS
                "voice_embedding": voice_embedding.tolist() if voice_embedding is not None else None,  # Giữ cho tương thích
                "face_images": face_image_paths,
                "voice_file": voice_file_path,
                "user_directory": user_dir,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "embedding_version": "augmented_v2"  # Đánh dấu phiên bản
            }
            
            self.users[user_id] = user_data
            success = self.save_data()
            
            if success:
                print(f"✅ User {user_id} saved successfully!")
                print(f"   - Ảnh khuôn mặt: {len(face_image_paths)} files")
                print(f"   - Voice embeddings: {len(voice_embeddings_list)} embeddings")
                print(f"   - File ghi âm: {'Có' if voice_file_path else 'Không'}")
                print(f"   - Thư mục: {user_dir}")
                return True
            else:
                print(f"❌ Lỗi khi lưu dữ liệu JSON")
                return False
                
        except Exception as e:
            print(f"❌ Error saving user with augmented embeddings: {e}")
            return False
    
    def save_user(self, user_id, user_name, face_embeddings, voice_embedding, face_frames=None, voice_path=None):
        """
        GỌI PHƯƠNG THỨC MỚI VỚI AUGMENTED EMBEDDINGS
        (Tương thích ngược)
        """
        return self.save_user_with_augmented_embeddings(
            user_id, user_name, face_embeddings, voice_embedding,
            face_frames, voice_path, augment_embeddings=True
        )
    
    def get_best_voice_match(self, user_id, current_embedding):
        """
        TÌM EMBEDDING KHỚP NHẤT TRONG NHIỀU EMBEDDINGS
        Trả về điểm số cao nhất
        """
        user_data = self.get_user_details(user_id)
        if not user_data:
            return 0.0
        
        # Ưu tiên lấy từ voice_embeddings (nhiều embeddings)
        voice_embeddings = user_data.get("voice_embeddings", [])
        
        # Fallback: nếu không có voice_embeddings, dùng voice_embedding cũ
        if not voice_embeddings:
            voice_embedding = user_data.get("voice_embedding")
            if voice_embedding:
                voice_embeddings = [voice_embedding]
        
        if not voice_embeddings:
            return 0.0
        
        best_score = 0.0
        scores = []
        
        for stored_embedding in voice_embeddings:
            try:
                score = self.cosine_similarity(
                    current_embedding, 
                    np.array(stored_embedding)
                )
                scores.append(score)
                if score > best_score:
                    best_score = score
            except Exception as e:
                print(f"⚠️ Lỗi tính similarity: {e}")
                continue
        
        # BOOSTING: nếu có nhiều embeddings đạt ngưỡng
        good_matches = sum(1 for s in scores if s > 0.65)
        
        if good_matches >= 2:
            # Boost 8-15% tùy theo số lượng match
            boost_factor = 1.08 + (min(good_matches, 4) * 0.02)
            best_score = min(best_score * boost_factor, 1.0)
            print(f"📈 Boosting score: {good_matches} good matches → ×{boost_factor:.2f}")
        
        return best_score
    
    def cosine_similarity(self, vec1, vec2):
        """Tính cosine similarity giữa hai vector"""
        try:
            if vec1 is None or vec2 is None:
                return 0
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
        except Exception as e:
            print(f"⚠️ Lỗi cosine similarity: {e}")
            return 0
    
    def get_user_media_paths(self, user_id):
        """Lấy đường dẫn đến file media của user"""
        user_data = self.get_user_details(user_id)
        if user_data:
            return {
                "face_images": user_data.get("face_images", []),
                "voice_file": user_data.get("voice_file"),
                "user_directory": user_data.get("user_directory")
            }
        return None
    
    def user_exists(self, user_id):
        return user_id in self.users
    
    def get_all_users(self):
        users_list = []
        for user_id, user_data in self.users.items():
            users_list.append((
                user_data["user_id"],
                user_data["user_name"],
                user_data["created_at"]
            ))
        return users_list
    
    def delete_user(self, user_id):
        """Xóa user và toàn bộ dữ liệu media"""
        try:
            if user_id in self.users:
                user_data = self.users[user_id]
                user_dir = user_data.get("user_directory")
                if user_dir and os.path.exists(user_dir):
                    import shutil
                    shutil.rmtree(user_dir)
                    print(f"✅ Đã xóa thư mục user: {user_dir}")
                
                del self.users[user_id]
                success = self.save_data()
                if success:
                    print(f"✅ User {user_id} deleted successfully")
                    return True
            return False
        except Exception as e:
            print(f"❌ Error deleting user: {e}")
            return False
    
    def get_user_details(self, user_id):
        return self.users.get(user_id)
    
    def get_user_embeddings(self, user_id):
        """Lấy embeddings của user (tương thích ngược)"""
        user_data = self.get_user_details(user_id)
        if user_data:
            # Ưu tiên lấy từ voice_embeddings mới
            voice_embeddings = user_data.get("voice_embeddings", [])
            voice_embedding = None
            if voice_embeddings:
                # Lấy embedding đầu tiên (gốc) cho tương thích
                voice_embedding = voice_embeddings[0]
            else:
                # Fallback về voice_embedding cũ
                voice_embedding = user_data.get("voice_embedding")
            
            return {
                "face_embeddings": user_data.get("face_embeddings", []),
                "voice_embedding": voice_embedding,
                "voice_embeddings": voice_embeddings  # Thêm mới
            }
        return None
    
    def migrate_old_users(self):
        """
        MIGRATE USERS CŨ SANG FORMAT MỚI
        Tự động chuyển đổi khi database được load
        """
        migrated_count = 0
        
        for user_id, user_data in self.users.items():
            # Kiểm tra nếu user cũ chỉ có voice_embedding
            if "voice_embedding" in user_data and "voice_embeddings" not in user_data:
                voice_embedding = user_data.get("voice_embedding")
                if voice_embedding:
                    # Tạo voice_embeddings từ voice_embedding cũ
                    user_data["voice_embeddings"] = [voice_embedding]
                    migrated_count += 1
                    print(f"🔄 Đã migrate user: {user_id}")
        
        if migrated_count > 0:
            self.save_data()
            print(f"✅ Đã migrate {migrated_count} users sang format mới")
    
    def get_voice_embedding_stats(self, user_id):
        """Lấy thống kê về voice embeddings của user"""
        user_data = self.get_user_details(user_id)
        if not user_data:
            return None
        
        voice_embeddings = user_data.get("voice_embeddings", [])
        voice_embedding = user_data.get("voice_embedding")
        
        stats = {
            "total_embeddings": len(voice_embeddings),
            "has_original": voice_embedding is not None,
            "embedding_version": user_data.get("embedding_version", "legacy")
        }
        
        return stats