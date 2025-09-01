import cv2
import pymysql
import numpy as np
import datetime
import dlib
import json

# Load the face detection model
face_detector = dlib.get_frontal_face_detector()

# Load the shape predictor for facial landmarks
shape_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Load the face recognition model
face_recognizer = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")

# Create a dictionary to store face encodings for known students
known_students = {}

# Open the laptop camera
cap = cv2.VideoCapture(0)

# Connect to the MySQL database
try:
    connection = pymysql.connect(
        host='localhost',
        user='root',
        password='Pravin9521@#/',
        database='qr'
    )
    if connection.open:
        print('Connected to MySQL database')

    # Create the 'students' table if it doesn't exist
    create_students_table_query = '''
        CREATE TABLE IF NOT EXISTS students (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(255) NOT NULL,
            encoding TEXT,
            image LONGBLOB
        )
    '''

    # Create the 'attendance' table if it doesn't exist
    create_attendance_table_query = '''
        CREATE TABLE IF NOT EXISTS attendance (
            id INT AUTO_INCREMENT PRIMARY KEY,
            student_id INT,
            timestamp DATETIME,
            FOREIGN KEY (student_id) REFERENCES students(id)
        )
    '''

    with connection.cursor() as cursor:
        cursor.execute(create_students_table_query)
        cursor.execute(create_attendance_table_query)

    def load_known_students():
        global known_students
        with connection.cursor() as cursor:
            cursor.execute("SELECT name, encoding, image FROM students")
            rows = cursor.fetchall()
            for row in rows:
                name, encoding_str, image_bytes = row
                encoding = json.loads(encoding_str)
                image = np.frombuffer(image_bytes, dtype=np.uint8)
                image = cv2.imdecode(image, cv2.IMREAD_COLOR)
                known_students[name] = (encoding, image)
        print(f"Loaded {len(known_students)} known students.")

    load_known_students()

    def add_student():
        name = input("Enter the name of the student: ")
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame.")
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector(gray)
        if len(faces) == 1:
            face = faces[0]
            shape = shape_predictor(gray, face)
            face_encoding = face_recognizer.compute_face_descriptor(frame, shape)

            # Compress image
            _, img_encoded = cv2.imencode('.jpg', frame)
            img_bytes = img_encoded.tobytes()

            # Save the student's image and encoding to the database
            with connection.cursor() as cursor:
                cursor.execute("INSERT INTO students (name, encoding, image) VALUES (%s, %s, %s)",
                               (name, json.dumps(list(face_encoding)), img_bytes))
                connection.commit()
                known_students[name] = (list(face_encoding), frame)
                print(f"Student {name} added.")
        else:
            print("No face or multiple faces detected. Unable to add student.")

    def mark_attendance(name):
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM students WHERE name = %s", (name,))
            student_id = cursor.fetchone()
            if student_id:
                student_id = student_id[0]
                timestamp = datetime.datetime.now()
                cursor.execute("INSERT INTO attendance (student_id, timestamp) VALUES (%s, %s)",
                               (student_id, timestamp))
                connection.commit()
                print(f"Attendance marked for {name} at {timestamp}")
            else:
                print(f"Student {name} not found.")

    def capture_faces():
        print("Starting real-time face recognition. Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector(gray)

            for face in faces:
                shape = shape_predictor(gray, face)
                face_encoding = face_recognizer.compute_face_descriptor(frame, shape)

                # Compare the captured face with known students
                recognized = False
                for known_name, (known_encoding, _) in known_students.items():
                    distance = np.linalg.norm(np.array(face_encoding) - np.array(known_encoding))
                    if distance < 0.5:
                        print(f"Verified as {known_name}")
                        mark_attendance(known_name)
                        recognized = True
                        break

                (x, y, w, h) = (face.left(), face.top(), face.width(), face.height())
                color = (0, 255, 0) if recognized else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            cv2.imshow('Capture Faces', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def main():
        while True:
            print("\nAttendance Monitoring System")
            print("1. Add Student")
            print("2. Start Face Recognition")
            print("3. Exit")
            choice = input("Enter your choice: ")
            if choice == '1':
                add_student()
            elif choice == '2':
                capture_faces()
            elif choice == '3':
                break
            else:
                print("Invalid choice.")

    main()
    connection.close()

except Exception as e:
    print('Error while connecting to MySQL database:', e)
