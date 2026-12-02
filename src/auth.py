import sqlite3
import hashlib
import os
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "farmer_database.db")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def hash_password(password: str, salt: str = None) -> tuple[str, str]:
    if not salt:
        salt = os.urandom(16).hex()
    hashed = hashlib.sha256((password + salt).encode('utf-8')).hexdigest()
    return hashed, salt

def verify_password(password: str, hashed: str, salt: str) -> bool:
    check_hash, _ = hash_password(password, salt)
    return check_hash == hashed

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Users table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        full_name TEXT NOT NULL,
        phone TEXT,
        state TEXT,
        created_at TEXT NOT NULL
    );
    """)
    
    # 2. Farms table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS farms (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        farm_name TEXT NOT NULL,
        district TEXT,
        state TEXT,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        soil_type TEXT NOT NULL,
        area_acres REAL DEFAULT 2.5,
        current_crop TEXT DEFAULT 'Paddy',
        created_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users (id)
    );
    """)
    
    # Graceful migration for existing database
    try:
        cursor.execute("ALTER TABLE farms ADD COLUMN current_crop TEXT DEFAULT 'Paddy'")
    except Exception:
        pass
    
    # 3. Irrigation & Prediction History
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS farm_telemetry_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        farm_id INTEGER,
        farm_name TEXT,
        timestamp TEXT NOT NULL,
        latitude REAL,
        longitude REAL,
        temperature REAL,
        humidity REAL,
        soil_moisture REAL,
        soil_type TEXT,
        recommended_crop TEXT,
        prescribed_fertilizer TEXT,
        pump_decision INTEGER,
        water_liters REAL,
        FOREIGN KEY (user_id) REFERENCES users (id)
    );
    """)
    
    conn.commit()
    conn.close()

def register_user(username, password, full_name, phone="", state=""):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    username = username.strip().lower()
    
    cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
    if cursor.fetchone():
        conn.close()
        return False, "Username already exists! Please choose another username."
        
    hashed, salt = hash_password(password)
    try:
        cursor.execute("""
        INSERT INTO users (username, password_hash, salt, full_name, phone, state, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (username, hashed, salt, full_name, phone, state, time.strftime("%Y-%m-%d %H:%M:%S")))
        conn.commit()
        user_id = cursor.lastrowid
        conn.close()
        return True, user_id
    except Exception as e:
        conn.close()
        return False, str(e)

def authenticate_user(username, password):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    username = username.strip().lower()
    
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()
    
    if not user:
        return False, "User not found. Please register an account first."
        
    if verify_password(password, user["password_hash"], user["salt"]):
        return True, dict(user)
    else:
        return False, "Incorrect password. Please try again."

def save_farm(user_id, farm_name, district, state, latitude, longitude, soil_type, area_acres=2.5, current_crop="Paddy"):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO farms (user_id, farm_name, district, state, latitude, longitude, soil_type, area_acres, current_crop, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (user_id, farm_name, district, state, latitude, longitude, soil_type, area_acres, current_crop, time.strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    farm_id = cursor.lastrowid
    conn.close()
    return farm_id

def update_farm_crop(farm_id, new_crop):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE farms SET current_crop = ? WHERE id = ?", (new_crop, farm_id))
    conn.commit()
    conn.close()

def get_user_farms(user_id):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM farms WHERE user_id = ? ORDER BY id DESC", (user_id,))
    farms = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return farms

def log_prediction_event(user_id, farm_id, farm_name, lat, lon, temp, hum, moist, soil_type, crop, fert, pump, liters):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO farm_telemetry_history (
        user_id, farm_id, farm_name, timestamp, latitude, longitude,
        temperature, humidity, soil_moisture, soil_type, recommended_crop,
        prescribed_fertilizer, pump_decision, water_liters
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (user_id, farm_id, farm_name, time.strftime("%Y-%m-%d %H:%M:%S"),
          lat, lon, temp, hum, moist, soil_type, crop, fert, pump, liters))
    conn.commit()
    conn.close()

def get_user_history(user_id, limit=20):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM farm_telemetry_history WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, limit))
    history = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return history

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully.")
