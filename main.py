import os
import sqlite3
from datetime import datetime

# Suppress TensorFlow informational messages in the terminal
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from flask import Flask, render_template, request, send_from_directory, redirect, url_for
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = load_model('models/model.h5')

# Class labels
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# Define the uploads folder
UPLOAD_FOLDER = './uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Database initialization
def init_db():
    conn = sqlite3.connect('oncomind.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS patients 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER, gender TEXT, contact TEXT, date TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS reports 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, image_path TEXT, tumor_type TEXT, 
                 confidence REAL, grading TEXT, survival_rate TEXT, recommendations TEXT, alert TEXT, date TEXT)''')
    conn.commit()
    conn.close()

init_db()

def get_db():
    conn = sqlite3.connect('oncomind.db')
    conn.row_factory = sqlite3.Row
    return conn

def get_tumor_details(tumor_type):
    if tumor_type == 'pituitary':
        return {
            'grading': 'Grade I (Usually Benign)',
            'survival_rate': '~95% (5-year survival)',
            'recommendations': 'Endocrinologist consultation, Vision testing, MRI follow-up in 6 months.',
            'alert': 'Low/Moderate Risk - Routine monitoring recommended.'
        }
    elif tumor_type == 'meningioma':
        return {
            'grading': 'Grade I-II (Mostly Benign, can be Atypical)',
            'survival_rate': '~85-90% (5-year survival)',
            'recommendations': 'Neurosurgical evaluation for potential resection, regular MRI monitoring.',
            'alert': 'Moderate Risk - Surgical evaluation needed.'
        }
    elif tumor_type == 'glioma':
        return {
            'grading': 'Grade II-IV (Malignant, e.g., Glioblastoma)',
            'survival_rate': '~30-40% (varies heavily by Sub-Grade)',
            'recommendations': 'Immediate oncology referral, Biopsy, Chemotherapy and Radiation planning.',
            'alert': 'High Risk - Urgent clinical intervention required.'
        }
    else:
        return {
            'grading': 'N/A (Healthy)',
            'survival_rate': 'N/A',
            'recommendations': 'No specific treatment required. Maintain healthy lifestyle. Routine checkups.',
            'alert': 'Clear - No anomalies detected.'
        }

def predict_tumor(image_path):
    IMAGE_SIZE = 128
    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions, axis=1)[0]
    
    tumor_type = class_labels[predicted_class_index]
    return tumor_type, confidence_score

@app.route('/')
def dashboard():
    conn = get_db()
    patients = conn.execute('SELECT * FROM patients ORDER BY id DESC').fetchall()
    conn.close()
    return render_template('dashboard.html', patients=patients)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        age = request.form['age']
        gender = request.form['gender']
        contact = request.form['contact']
        date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO patients (name, age, gender, contact, date) VALUES (?, ?, ?, ?, ?)",
                       (name, age, gender, contact, date_str))
        conn.commit()
        patient_id = cursor.lastrowid
        conn.close()
        return redirect(url_for('dashboard'))
    return render_template('register.html')

@app.route('/detect/<int:patient_id>', methods=['GET', 'POST'])
def detect(patient_id):
    conn = get_db()
    patient = conn.execute('SELECT * FROM patients WHERE id = ?', (patient_id,)).fetchone()
    
    if request.method == 'POST':
        file = request.files['file']
        if file:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            filename = f"pt{patient_id}_{timestamp}_{file.filename}"
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_location)

            tumor_type, confidence = predict_tumor(file_location)
            details = get_tumor_details(tumor_type)
            date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            file_path = f'/uploads/{filename}'
            
            cursor = conn.cursor()
            cursor.execute('''INSERT INTO reports 
                              (patient_id, image_path, tumor_type, confidence, grading, survival_rate, recommendations, alert, date) 
                              VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                           (patient_id, file_path, tumor_type, round(confidence*100, 2), 
                            details['grading'], details['survival_rate'], details['recommendations'], details['alert'], date_str))
            conn.commit()
            report_id = cursor.lastrowid
            conn.close()
            return redirect(url_for('report', report_id=report_id))
            
    conn.close()
    return render_template('detect.html', patient=patient)

@app.route('/patient_reports/<int:patient_id>')
def patient_reports(patient_id):
    conn = get_db()
    patient = conn.execute('SELECT * FROM patients WHERE id = ?', (patient_id,)).fetchone()
    reports = conn.execute('SELECT * FROM reports WHERE patient_id = ? ORDER BY id DESC', (patient_id,)).fetchall()
    conn.close()
    return render_template('patient_reports.html', patient=patient, reports=reports)

@app.route('/report/<int:report_id>')
def report(report_id):
    conn = get_db()
    report = conn.execute('SELECT * FROM reports WHERE id = ?', (report_id,)).fetchone()
    patient = conn.execute('SELECT * FROM patients WHERE id = ?', (report['patient_id'],)).fetchone()
    conn.close()
    return render_template('report.html', report=report, patient=patient)

@app.route('/delete_patient/<int:patient_id>', methods=['POST'])
def delete_patient(patient_id):
    conn = get_db()
    
    # Optional: Delete image files from disk to save space
    reports = conn.execute('SELECT image_path FROM reports WHERE patient_id = ?', (patient_id,)).fetchall()
    for report in reports:
        if report['image_path']:
            filename = report['image_path'].split('/')[-1]
            file_loc = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            if os.path.exists(file_loc):
                os.remove(file_loc)

    conn.execute('DELETE FROM reports WHERE patient_id = ?', (patient_id,))
    conn.execute('DELETE FROM patients WHERE id = ?', (patient_id,))
    conn.commit()
    conn.close()
    return redirect(url_for('dashboard'))

@app.route('/delete_report/<int:report_id>', methods=['POST'])
def delete_report(report_id):
    conn = get_db()
    report = conn.execute('SELECT patient_id, image_path FROM reports WHERE id = ?', (report_id,)).fetchone()
    if report:
        patient_id = report['patient_id']
        filename = report['image_path'].split('/')[-1]
        file_loc = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if os.path.exists(file_loc):
            os.remove(file_loc)
            
        conn.execute('DELETE FROM reports WHERE id = ?', (report_id,))
        conn.commit()
        conn.close()
        return redirect(url_for('patient_reports', patient_id=patient_id))
    
    conn.close()
    return redirect(url_for('dashboard'))

@app.route('/uploads/<path:filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    import webbrowser
    from threading import Timer
    
    def open_browser():
        webbrowser.open_new('http://127.0.0.1:5000/')
        
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        Timer(1.5, open_browser).start()
        
    app.run(debug=True)
