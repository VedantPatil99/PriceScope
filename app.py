import os
import pandas as pd
from flask import Flask, jsonify, send_from_directory, Response
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

RESULTS_DIR = 'results'
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

@app.route('/api/data/<filename>')
def get_data(filename):
    if not filename.endswith('.csv'):
        filename = f"{filename}.csv"
        
    path = os.path.join(RESULTS_DIR, filename)
    
    if not os.path.exists(path):
        return jsonify({"error": f"File {filename} not found"}), 404
        
    try:
        df = pd.read_csv(path)
        json_str = df.to_json(orient='records')
        return Response(json_str, mimetype='application/json')
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/plots/<filename>')
def get_plot(filename):
    if not any(filename.endswith(ext) for ext in ['.png', '.jpg', '.jpeg']):
        filename = f"{filename}.png"
        
    if not os.path.exists(os.path.join(PLOTS_DIR, filename)):
        return jsonify({"error": f"Plot {filename} not found"}), 404
        
    return send_from_directory(PLOTS_DIR, filename)

@app.route('/api/status')
def get_status():
    plots = os.listdir(PLOTS_DIR) if os.path.exists(PLOTS_DIR) else []
    csvs = [f for f in os.listdir(RESULTS_DIR) if f.endswith('.csv')] if os.path.exists(RESULTS_DIR) else []
    
    return jsonify({
        "status": "online",
        "available_csvs": csvs,
        "available_plots": plots
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True, port=5001)
