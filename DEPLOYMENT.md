# Cloud & Container Deployment Guide for NeuroMix-DL

NeuroMix-DL ships with a zero-framework Python HTTP server (`app/app.py`) and compact FP16 5-seed ensemble weights (~27.8 MB total), enabling sub-second CPU inference (`<0.3 s` per query) on minimal cloud instances (2 vCPU, 2–4 GB RAM, no GPU required).

---

## 1. Quick Deployment with Docker Compose (Recommended)

```bash
docker compose up -d --build
```

Verify the service is healthy:

```bash
curl http://127.0.0.1:7860/health
```

Expected response:

```json
{"status": "ok", "device": "cpu"}
```

---

## 2. Direct Python Deployment on Linux Cloud Server (systemd)

### Step 1: Install CPU-only Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt
```

### Step 2: Create a `systemd` Service

Save `/etc/systemd/system/neuromix-dl.service`:

```ini
[Unit]
Description=NeuroMix-DL Interactive SMILES Web Server
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/NeuroMix-DL
Environment="OMP_NUM_THREADS=2"
# Optional footer filing identifiers (uncomment if required by hosting region)
# Environment="ICP_NUMBER=YOUR-ICP-ID"
# Environment="PSB_NUMBER=YOUR-PSB-LABEL"
# Environment="PSB_CODE=YOUR-14-DIGIT-CODE"
ExecStart=/opt/NeuroMix-DL/.venv/bin/python app/app.py --host 127.0.0.1 --port 7860
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable and start the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now neuromix-dl
sudo systemctl status neuromix-dl
```

---

## 3. Nginx Reverse Proxy with HTTPS

Example `/etc/nginx/sites-available/neuromix-dl`:

```nginx
server {
    listen 80;
    server_name neuromix.example.org;

    location / {
        proxy_pass http://127.0.0.1:7860;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
    }
}
```

Enable HTTPS with Certbot:

```bash
sudo ln -s /etc/nginx/sites-available/neuromix-dl /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d neuromix.example.org
```

---

## 4. Optional Footer Registration / ICP Configuration

If deploying on a domain requiring public filing numbers in the web footer, pass them via CLI flags or environment variables without editing source code:

```bash
python app/app.py --host 0.0.0.0 --port 7860 --icp "YOUR-ICP-NUMBER" --psb "YOUR-PSB-TEXT" --psb-code "00000000000000"
```

Or configure `ICP_NUMBER`, `PSB_NUMBER`, and `PSB_CODE` in `docker-compose.yml`.

---

## 5. REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive HTML/SVG/JS web interface |
| `GET` | `/health` | Health check (`{"status": "ok"}`) |
| `GET` | `/api/template.csv` | Download batch CSV input template |
| `POST` | `/api/predict_single` | JSON payload: `{"smiles": "...", "name": "..."}` |
| `POST` | `/api/predict_mixture` | JSON payload: `{"smiles_a": "...", "smiles_b": "...", "name_a": "...", "name_b": "..."}` |
| `POST` | `/api/predict_batch` | JSON payload: `{"rows": [...]}` |
