"""
Main Attendance System
Run this to mark attendance using face recognition
"""

import cv2
import numpy as np
import os
import pickle
import csv
from datetime import datetime

class AttendanceSystem:
    def __init__(self):
        self.known_faces_dir = "known_faces"
        self.database_file = "face_database.pkl"
        self.attendance_dir = "attendance_records"
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Create directories
        for dir_name in [self.attendance_dir]:
            if not os.path.exists(dir_name):
                os.makedirs(dir_name)
        
        # Load database
        self.load_database()
        
        # Today's date
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.attendance_file = f"{self.attendance_dir}/attendance_{self.today}.csv"
        self.marked_today = set()
        
        # Load today's attendance
        self.load_todays_attendance()
        
        print("\n" + "="*60)
        print("✅ ATTENDANCE SYSTEM READY")
        print("="*60)
        print(f"📊 Registered people: {len(self.face_data)}")
        print(f"📅 Today's date: {self.today}")
        print(f"✅ Already marked: {len(self.marked_today)}")
        print("="*60)
    
    def load_database(self):
        """Load face database"""
        if os.path.exists(self.database_file):
            try:
                with open(self.database_file, 'rb') as f:
                    self.face_data = pickle.load(f)
                print(f"📚 Loaded {len(self.face_data)} registered people")
            except:
                self.face_data = {}
                print("⚠️ Could not load database, starting fresh")
        else:
            self.face_data = {}
            print("⚠️ No database found. Please register faces first.")
    
    def load_todays_attendance(self):
        """Load today's attendance records"""
        if os.path.exists(self.attendance_file):
            try:
                with open(self.attendance_file, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    next(reader, None)  # Skip header
                    for row in reader:
                        if row and len(row) >= 1:
                            self.marked_today.add(row[0])
            except:
                pass
    
    def mark_attendance(self, name):
        """Mark attendance for a person"""
        if name not in self.marked_today:
            current_time = datetime.now()
            time_str = current_time.strftime("%H:%M:%S")
            
            # Write to CSV
            file_exists = os.path.exists(self.attendance_file)
            with open(self.attendance_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['Name', 'Date', 'Time'])
                writer.writerow([name, self.today, time_str])
            
            self.marked_today.add(name)
            print(f"✅ ATTENDANCE MARKED: {name} at {time_str}")
            return True
        return False
    
    def compare_faces(self, face1, face2):
        """Compare two faces using histogram correlation"""
        # Convert to grayscale if needed
        if len(face1.shape) == 3:
            face1_gray = cv2.cvtColor(face1, cv2.COLOR_BGR2GRAY)
        else:
            face1_gray = face1
            
        if len(face2.shape) == 3:
            face2_gray = cv2.cvtColor(face2, cv2.COLOR_BGR2GRAY)
        else:
            face2_gray = face2
        
        # Resize to same size
        face1_resized = cv2.resize(face1_gray, (100, 100))
        face2_resized = cv2.resize(face2_gray, (100, 100))
        
        # Calculate histograms
        hist1 = cv2.calcHist([face1_resized], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([face2_resized], [0], None, [256], [0, 256])
        
        # Normalize histograms
        cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
        
        # Compare using correlation
        similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        
        return similarity
    
    def recognize_face(self, face_img):
        """Recognize a face by comparing with database"""
        if len(self.face_data) == 0:
            return "Unknown", 0
        
        best_match = "Unknown"
        best_similarity = 0
        
        # Compare with each registered person's faces
        for name, data in self.face_data.items():
            for img_path in data['images']:
                if os.path.exists(img_path):
                    # Load registered face
                    registered_face = cv2.imread(img_path)
                    if registered_face is not None:
                        # Compare
                        similarity = self.compare_faces(face_img, registered_face)
                        
                        # Update best match
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_match = name
        
        # Threshold for recognition (0.6 = 60% similarity)
        if best_similarity > 0.6:
            return best_match, best_similarity
        else:
            return "Unknown", best_similarity
    
    def run(self):
        """Run attendance mode"""
        if len(self.face_data) == 0:
            print("\n❌ No faces registered! Please run register_face.py first.")
            return
        
        print("\n" + "="*60)
        print("▶️ ATTENDANCE MODE RUNNING")
        print("="*60)
        print("Press Q to quit")
        print("="*60)
        
        # Open camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # For performance
        frame_count = 0
        recognition_cache = {}
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Convert to grayscale for detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
            
            for (x, y, w, h) in faces:
                # Extract face
                face_img = frame[y:y+h, x:x+w]
                
                # Recognize every 5 frames to save processing
                face_key = f"{x}_{y}"
                
                if frame_count % 5 == 0 or face_key not in recognition_cache:
                    name, confidence = self.recognize_face(face_img)
                    recognition_cache[face_key] = (name, confidence)
                else:
                    name, confidence = recognition_cache[face_key]
                
                # Mark attendance if recognized
                if name != "Unknown":
                    self.mark_attendance(name)
                    color = (0, 255, 0)  # Green
                    if name in self.marked_today:
                        display_name = f"{name} ✓ ({confidence:.0%})"
                    else:
                        display_name = f"{name} ({confidence:.0%})"
                else:
                    color = (0, 0, 255)  # Red
                    display_name = "Unknown"
                
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Draw name with background
                text_size = cv2.getTextSize(display_name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x, y-25), (x+text_size[0], y), color, -1)
                cv2.putText(frame, display_name, (x, y-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Display stats
            cv2.rectangle(frame, (0, 0), (300, 100), (0, 0, 0), cv2.FILLED)
            cv2.putText(frame, f"Marked: {len(self.marked_today)}", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Date: {self.today}", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Registered: {len(self.face_data)}", (10, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Face Attendance System', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n📊 Session ended. Total marked today: {len(self.marked_today)}")
        print(f"📁 Attendance saved to: {self.attendance_file}")

def main():
    # Create system instance
    system = AttendanceSystem()
    
    while True:
        print("\n" + "="*60)
        print("🏢 FACE ATTENDANCE SYSTEM")
        print("="*60)
        print("1. ▶️ Start Attendance")
        print("2. 📊 View Today's Attendance")
        print("3. ❌ Exit")
        print("="*60)
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            system.run()
        elif choice == '2':
            if os.path.exists(system.attendance_file):
                print(f"\n📋 Today's Attendance ({system.today}):")
                print("-" * 60)
                with open(system.attendance_file, 'r', encoding='utf-8') as f:
                    print(f.read())
            else:
                print("\n📋 No attendance records for today")
        elif choice == '3':
            print("\n👋 Goodbye!")
            break
        else:
            print("\n❌ Invalid choice")

if __name__ == "__main__":
    main()