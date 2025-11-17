# run_system.py
import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    requirements = [
        'flask',
        'flask-cors', 
        'numpy',
        'scikit-learn',
        'pymongo',
        'pandas',
        'joblib'
    ]
    
    for package in requirements:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package} already installed")
        except ImportError:
            print(f"📦 Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

def start_system():
    """Start the enhanced Fever Scan system"""
    print("🚀 Starting Enhanced Fever Scan Pro...")
    print("📦 Checking requirements...")
    
    install_requirements()
    
    print("\n🎯 System Components:")
    print("✅ Backend: Flask server with enhanced AI model")
    print("✅ Frontend: Modern web dashboard with real-time updates")
    print("✅ Database: MongoDB (with JSON fallback)")
    print("✅ Features: 6 diseases, risk assessment, chat assistant")
    
    print("\n🌐 Starting server...")
    print("💡 The dashboard will open automatically in your browser")
    print("🛑 Press Ctrl+C to stop the server")
    
    # Import and run the backend
    from backend import app
    import webbrowser
    import threading
    
    def open_browser():
        import time
        time.sleep(3)
        webbrowser.open('http://localhost:5000')
    
    # Start browser in background
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Start Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)

if __name__ == '__main__':
    start_system()