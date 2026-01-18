# src/core/face_recognition.py
import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
import os

class FaceRecognition:
    def __init__(self):
        self.app = None
        self.face_detected = False
        self.initialize_model()
    
    def initialize_model(self):
        try:
            self.app = FaceAnalysis()
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            print("Face recognition model loaded successfully")
        except Exception as e:
            print(f"Error loading face model: {e}")
            self.app = None
    
    def extract_face_embedding(self, image, face_rect=None):
        """Trích xuất embedding từ toàn bộ ảnh hoặc từ vùng khuôn mặt cụ thể
        
        Args:
            image: Ảnh đầu vào (RGB format)
            face_rect: Tuple (x, y, w, h) - tọa độ khuôn mặt CẦN trích xuất
                      Nếu None: trả về embedding đầu tiên tìm thấy
                      Nếu có: tìm khuôn mặt gần nhất với vị trí này
        """
        if self.app is None:
            print("⚠️ Face model not initialized")
            return None
        
        try:
            # InsightFace phát hiện TẤT CẢ khuôn mặt trong ảnh
            faces = self.app.get(image)
            
            if len(faces) == 0:
                print("⚠️ Không phát hiện khuôn mặt nào trong ảnh")
                return None
            
            # Nếu chỉ định vùng khuôn mặt cụ thể
            if face_rect is not None:
                x, y, w, h = face_rect
                face_center_x = x + w // 2
                face_center_y = y + h // 2
                
                print(f"🔍 Tìm khuôn mặt gần vị trí: ({face_center_x}, {face_center_y})")
                print(f"   Có {len(faces)} khuôn mặt được phát hiện")
                
                # TÌM KHUÔN MẶT GẦN NHẤT với vị trí chỉ định
                closest_face = None
                min_distance = float('inf')
                
                for idx, face in enumerate(faces):
                    # Lấy bounding box từ InsightFace (format: [x1, y1, x2, y2])
                    bbox = face.bbox.astype(int)
                    bbox_center_x = (bbox[0] + bbox[2]) // 2
                    bbox_center_y = (bbox[1] + bbox[3]) // 2
                    
                    # Tính khoảng cách Euclidean
                    distance = ((bbox_center_x - face_center_x)**2 + 
                               (bbox_center_y - face_center_y)**2)**0.5
                    
                    print(f"   Khuôn mặt {idx+1}: center=({bbox_center_x}, {bbox_center_y}), distance={distance:.1f}")
                    
                    if distance < min_distance:
                        min_distance = distance
                        closest_face = face
                
                # Trả về embedding của khuôn mặt gần nhất
                if closest_face:
                    print(f"✅ Chọn khuôn mặt gần nhất, distance={min_distance:.1f}")
                    return closest_face.embedding
                else:
                    print("⚠️ Không tìm thấy khuôn mặt phù hợp")
            
            # FALLBACK: nếu không chỉ định face_rect hoặc không tìm thấy khuôn mặt phù hợp
            print(f"✅ Trả về embedding đầu tiên (trong {len(faces)} khuôn mặt)")
            return faces[0].embedding
            
        except Exception as e:
            print(f"❌ Lỗi khi trích xuất face embedding: {e}")
            return None
    