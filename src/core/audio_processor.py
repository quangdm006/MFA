import librosa
import librosa.effects
import numpy as np
import soundfile as sf
import noisereduce as nr
from scipy import signal
import os

class AudioProcessor:
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr  # Resemblyzer yêu cầu 16kHz
        
    def load_audio(self, audio_path):
        """Load audio file với xử lý lỗi"""
        try:
            y, sr = librosa.load(audio_path, sr=self.target_sr)
            return y, sr
        except Exception as e:
            print(f"❌ Lỗi khi load audio {audio_path}: {e}")
            # Thử load với sr=None rồi resample
            try:
                y, sr = librosa.load(audio_path, sr=None)
                y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr)
                return y, self.target_sr
            except:
                return None, None
    
    def reduce_noise(self, y, sr):
        """Giảm nhiễu môi trường"""
        try:
            # Chỉ giảm nhiễu nếu âm thanh đủ dài
            if len(y) > sr * 0.5:  # Ít nhất 0.5 giây
                # Lấy mẫu nhiễu từ đầu file (thường có ít giọng nói)
                noise_sample = y[:int(sr * 0.1)]  # 100ms đầu
                y_denoised = nr.reduce_noise(y=y, sr=sr, y_noise=noise_sample)
                return y_denoised
        except Exception as e:
            print(f"⚠️ Lỗi noise reduction: {e}")
        return y
    
    def normalize_volume(self, y):
        """Chuẩn hóa âm lượng"""
        try:
            # RMS normalization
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
    
    def remove_silence(self, y, top_db=25):
        """Cắt bỏ khoảng lặng ở đầu và cuối"""
        try:
            y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
            return y_trimmed
        except Exception as e:
            print(f"⚠️ Lỗi khi remove silence: {e}")
        return y
    
    def spectral_gating(self, y, sr):
        """Spectral gating - giảm nhiễu trong miền tần số"""
        try:
            # Simple spectral subtraction
            stft = librosa.stft(y)
            magnitude = np.abs(stft)
            
            # Ước tính noise floor từ 100 frame đầu
            noise_estimate = np.mean(magnitude[:, :100], axis=1, keepdims=True)
            
            # Spectral subtraction
            magnitude_clean = np.maximum(magnitude - 0.5 * noise_estimate, 0)
            
            # Khôi phục phase và reconstruct
            phase = np.angle(stft)
            stft_clean = magnitude_clean * np.exp(1j * phase)
            y_clean = librosa.istft(stft_clean)
            
            return y_clean
        except Exception as e:
            print(f"⚠️ Lỗi spectral gating: {e}")
        return y
    
    def equalizer(self, y, sr):
        """tăng cường tần số giọng nói (300-3400Hz)"""
        try:
            # Bandpass filter cho giọng nói
            nyquist = sr / 2
            low = 300 / nyquist
            high = 3400 / nyquist
            
            # Butterworth filter
            b, a = signal.butter(4, [low, high], btype='band')
            y_filtered = signal.filtfilt(b, a, y)
            
            return y_filtered
        except Exception as e:
            print(f"⚠️ Lỗi equalizer: {e}")
        return y
    
    def vad_segmentation(self, y, sr):
        """Voice Activity Detection - chỉ giữ lại phần có giọng nói"""
        try:
            # Sử dụng energy-based VAD
            frame_length = int(sr * 0.025)  # 25ms
            hop_length = int(sr * 0.01)     # 10ms
            
            # Tính energy
            energy = np.array([
                np.sum(y[i:i+frame_length]**2)
                for i in range(0, len(y)-frame_length, hop_length)
            ])
            
            if len(energy) == 0:
                return y
            
            # Ngưỡng energy
            threshold = np.percentile(energy, 25)  # 25th percentile
            
            # Tìm frames có voice
            voice_frames = energy > threshold
            
            if not np.any(voice_frames):
                return y
            
            # Tìm khoảng liên tục có voice
            indices = np.where(voice_frames)[0]
            if len(indices) == 0:
                return y
            
            start_idx = indices[0] * hop_length
            end_idx = min(indices[-1] * hop_length + frame_length, len(y))
            
            return y[start_idx:end_idx]
        except Exception as e:
            print(f"⚠️ Lỗi VAD: {e}")
        return y
    
    def process_audio(self, input_path, output_path=None):
        """
        Xử lý âm thanh với pipeline đầy đủ
        """
        try:
            print(f"🎵 Đang xử lý audio: {os.path.basename(input_path)}")
            
            # Load audio
            y, sr = self.load_audio(input_path)
            if y is None:
                print(f"❌ Không thể load audio: {input_path}")
                return input_path
            
            original_length = len(y) / sr
            print(f"   📏 Độ dài gốc: {original_length:.2f}s")
            
            # Pipeline xử lý
            processed = y.copy()
            
            # 1. Giảm nhiễu
            processed = self.reduce_noise(processed, sr)
            
            # 2. Spectral gating
            processed = self.spectral_gating(processed, sr)
            
            # 3. Equalizer
            processed = self.equalizer(processed, sr)
            
            # 4. Voice Activity Detection
            processed = self.vad_segmentation(processed, sr)
            
            # 5. Cắt bỏ silence
            processed = self.remove_silence(processed, top_db=20)
            
            # 6. Chuẩn hóa âm lượng
            processed = self.normalize_volume(processed)
            
            processed_length = len(processed) / sr
            print(f"   📏 Độ dài sau xử lý: {processed_length:.2f}s")
            
            # Kiểm tra độ dài tối thiểu
            if processed_length < 0.5:  # Ít nhất 0.5 giây
                print(f"⚠️ Âm thanh quá ngắn sau xử lý: {processed_length:.2f}s")
                # Fallback về bản gốc nếu quá ngắn
                processed = y
            
            # Lưu file đã xử lý
            if output_path is None:
                output_path = input_path.replace(".wav", "_processed.wav")
            
            sf.write(output_path, processed, sr)
            
            print(f"✅ Đã xử lý và lưu: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"❌ Lỗi trong audio processing: {e}")
            return input_path  # Fallback về file gốc