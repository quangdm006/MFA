import pyaudio
import wave
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav
import speech_recognition as sr
import os
import random
from datetime import datetime
from src.core.audio_processor import AudioProcessor

class VoiceRecognition:
    def __init__(self):
        self.encoder = VoiceEncoder()
        self.recognizer = sr.Recognizer()
        self.sample_rate = 16000
        self.sentences = self.load_sentences()
        self.audio_processor = AudioProcessor(target_sr=self.sample_rate)
    
    def load_sentences(self):
        """Tải danh sách câu nói từ file"""
        sentences_path = "src/data/sentences.txt"
        default_sentences = [
            "Xin chào, tôi đang sử dụng hệ thống xác thực",
            "Công nghệ bảo mật sinh trắc học rất an toàn",
            "Tôi yêu Việt Nam và con người nơi đây"
        ]
        
        try:
            if os.path.exists(sentences_path):
                with open(sentences_path, 'r', encoding='utf-8') as f:
                    sentences = [line.strip() for line in f if line.strip()]
                print(f"✅ Đã tải {len(sentences)} câu nói từ file")
                return sentences
            else:
                print("⚠️ Không tìm thấy file sentences.txt, sử dụng câu mặc định")
                return default_sentences
        except Exception as e:
            print(f"❌ Lỗi khi tải câu nói: {e}")
            return default_sentences
    
    def get_random_sentence(self):
        """Lấy ngẫu nhiên một câu nói"""
        if self.sentences:
            return random.choice(self.sentences)
        return "Xin chào, tôi đang sử dụng hệ thống xác thực"
    
    def record_audio(self, duration=5, output_path="temp_audio.wav"):
        CHUNK = 1024
        FORMAT = pyaudio.paInt16
        CHANNELS = 1
        RATE = self.sample_rate
        
        p = pyaudio.PyAudio()
        
        stream = p.open(format=FORMAT,
                       channels=CHANNELS,
                       rate=RATE,
                       input=True,
                       frames_per_buffer=CHUNK)
        
        print("🎤 Đang ghi âm...")
        frames = []
        
        for i in range(0, int(RATE / CHUNK * duration)):
            data = stream.read(CHUNK)
            frames.append(data)
        
        print("✅ Ghi âm hoàn tất")
        
        stream.stop_stream()
        stream.close()
        p.terminate()
        
        wf = wave.open(output_path, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))
        wf.close()
        
        return output_path
    
    def extract_voice_embedding(self, audio_path, use_preprocessing=True):
        """Trích xuất embedding với preprocessing tùy chọn"""
        try:
            if use_preprocessing:
                # Xử lý âm thanh trước khi trích embedding
                processed_path = self.audio_processor.process_audio(audio_path)
                wav = preprocess_wav(processed_path)
                
                # Xóa file tạm nếu cần
                if processed_path != audio_path and os.path.exists(processed_path):
                    try:
                        os.remove(processed_path)
                    except:
                        pass
            else:
                wav = preprocess_wav(audio_path)
            
            embedding = self.encoder.embed_utterance(wav)
            return embedding
        except Exception as e:
            print(f"❌ Lỗi trích xuất embedding giọng nói: {e}")
            return None
    
    def recognize_speech(self, audio_path):
        """Nhận diện câu nói từ file audio"""
        try:
            # Kiểm tra file tồn tại
            if not os.path.exists(audio_path):
                print(f"❌ File audio không tồn tại: {audio_path}")
                return ""
            
            file_size = os.path.getsize(audio_path)
            if file_size < 1000:  # File quá nhỏ
                print(f"⚠️ File audio quá nhỏ: {file_size} bytes")
                return ""
            
            print(f"🔊 Đang nhận diện file: {audio_path} ({file_size} bytes)")
            
            with sr.AudioFile(audio_path) as source:
                # Điều chỉnh cho nhiễu môi trường
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self.recognizer.record(source)
                
                try:
                    # Thử với Google Speech Recognition
                    text = self.recognizer.recognize_google(audio, language="vi-VN")
                    print(f"✅ Nhận diện thành công: {text}")
                    return text.lower()
                except sr.UnknownValueError:
                    print("⚠️ Không thể nhận diện giọng nói")
                    return ""
                except sr.RequestError as e:
                    print(f"❌ Lỗi kết nối đến Google: {e}")
                    return ""
                
        except Exception as e:
            print(f"❌ Lỗi nhận diện giọng nói: {e}")
            return ""
    
    def verify_sentence(self, recorded_text, target_sentence, similarity_threshold=0.7):
        """Xác minh câu nói có khớp với câu mục tiêu không"""
        if not recorded_text:
            return False
        
        recorded_words = set(recorded_text.split())
        target_words = set(target_sentence.lower().split())
        
        # Tính độ tương đồng đơn giản
        common_words = recorded_words.intersection(target_words)
        similarity = len(common_words) / len(target_words)
        
        print(f"📊 Độ tương đồng câu nói: {similarity:.2f}")
        return similarity >= similarity_threshold
    
    def verify_sentence_exact(self, recorded_text, target_sentence):
        """Xác minh câu nói PHẢI ĐÚNG TỪNG TỪ"""
        if not recorded_text or not target_sentence:
            return False, 0.0
        
        recorded_words = recorded_text.lower().split()
        target_words = target_sentence.lower().split()
        
        # Kiểm tra số từ
        if len(recorded_words) != len(target_words):
            print(f"❌ Số từ không khớp: {len(recorded_words)} vs {len(target_words)}")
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
            print(f"❌ Từ sai: {', '.join(wrong_words)}")
        
        print(f"📊 Độ chính xác từng từ: {accuracy:.2%}")
        return accuracy == 1.0, accuracy
    
    def record_and_verify(self, target_sentence, duration=5, callback=None, save_path=None, use_preprocessing=True):
        """Ghi âm và xác minh với preprocessing"""
        if callback:
            callback("start", duration, target_sentence)
        
        # Ghi âm
        temp_audio_path = "temp_audio_verify.wav"
        audio_path = self.record_audio(duration, temp_audio_path)
        
        # PREPROCESSING AUDIO
        if use_preprocessing:
            processed_path = self.audio_processor.process_audio(audio_path)
            if processed_path != audio_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except:
                    pass
            audio_path = processed_path
        
        if callback:
            callback("processing", duration, target_sentence)
        
        # Nhận diện câu nói
        recorded_text = self.recognize_speech(audio_path)