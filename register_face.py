"""
Face Registration Module
Run this first to register faces into the system
"""

import cv2
import numpy as np
import os
import pickle
from datetime import datetime

class FaceRegister:
    def __init__(self):
        self.known_faces_dir = "known_faces"
        self.database_file = "face_database.pkl"
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Create directory if not exists
        if not os.path.exists(self.known_faces_dir):
            os.makedirs(self.known_faces_dir)
            print(f"📁 Created folder: {self.known_faces_dir}")
        
        # Load existing database
        self.load_database()
    
    def load_database(self):
        """Load existing face database"""
        if os.path.exists(self.database_file):
            try:
                with open(self.database_file, 'rb') as f:
                    self.face_data = pickle.load(f)
                print(f"📚 Loaded {len(self.face_data)} existing faces")
            except:
                self.face_data = {}
                print("📚 Starting fresh database")
        else:
            self.face_data = {}
            print("📚 New database created")
    
    def save_database(self):
        """Save face database"""
        with open(self.database_file, 'wb') as f:
            pickle.dump(self.face_data, f)
        print(f"💾 Database saved with {len(self.face_data)} faces")
    
    def register_face(self):
        """Register a new face"""
        print("\n" + "="*60)
        print("📝 FACE REGISTRATION")
        print("="*60)
        
        name = input("Enter person's name: ").strip()
        if not name:
            print("❌ Name cannot be empty")
            return False
        
        # Check if already registered
        if name in self.face_data:
            print(f"⚠️ {name} is already registered!")
            overwrite = input("Do you want to overwrite? (y/n): ").strip().lower()
            if overwrite != 'y':
                return False
        
        print(f"\n📸 Instructions for {name}:")
        print("1. Look directly at the camera")
        print("2. Press SPACE to capture 10 photos")
        print("3. Move your face slightly for each photo")
        print("4. Press Q to cancel\n")
        
        # Open camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return False
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        photos_taken = 0
        required_photos = 10
        face_images = []
        
        print(f"📸 Taking photos... (0/{required_photos})")
        
        while photos_taken < required_photos:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Create display frame
            display = frame.copy()
            
            # Convert to grayscale for detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
            
            # Draw rectangles
            for (x, y, w, h) in faces:
                cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Display info
            cv2.putText(display, f"Photos: {photos_taken}/{required_photos}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, "SPACE to capture | Q to quit", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Register Face', display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') and len(faces) > 0:
                # Save the largest face
                (x, y, w, h) = max(faces, key=lambda rect: rect[2] * rect[3])
                
                # Extract face
                face_img = frame[y:y+h, x:x+w]
                
                # Save image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{self.known_faces_dir}/{name}_{timestamp}.jpg"
                cv2.imwrite(filename, face_img)
                
                face_images.append(filename)
                photos_taken += 1
                print(f"  ✓ Photo {photos_taken}/{required_photos} taken", end='\r')
                
                # Show success
                cv2.putText(display, "✓ CAPTURED!", (200, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                cv2.imshow('Register Face', display)
                cv2.waitKey(300)
            
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print()  # New line
        
        if photos_taken >= 5:
            # Save to database
            self.face_data[name] = {
                'images': face_images,
                'count': photos_taken,
                'registered': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            self.save_database()
            print(f"\n✅ SUCCESS! {name} registered with {photos_taken} photos")
            return True
        else:
            print(f"\n❌ Registration failed - only {photos_taken} photos taken")
            return False
    
    def list_faces(self):
        """List all registered faces"""
        if not self.face_data:
            print("\n📋 No faces registered yet")
            return
        
        print("\n" + "="*60)
        print("📋 REGISTERED FACES")
        print("="*60)
        for i, (name, data) in enumerate(self.face_data.items(), 1):
            print(f"{i}. {name} - {data['count']} photos - {data['registered']}")

def main():
    register = FaceRegister()
    
    while True:
        print("\n" + "="*60)
        print("FACE REGISTRATION SYSTEM")
        print("="*60)
        print("1. 📝 Register New Face")
        print("2. 📋 List Registered Faces")
        print("3. ❌ Exit")
        print("="*60)
        
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == '1':
            register.register_face()
        elif choice == '2':
            register.list_faces()
        elif choice == '3':
            print("\n👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice")

if __name__ == "__main__":
    main()