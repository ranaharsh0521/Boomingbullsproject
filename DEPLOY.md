# Deploying LiquidationAI on Oracle Cloud Always Free VM (Ubuntu)

This guide deploys the full stack (`redis`, `backend`, `collector`, and `frontend` on port `80`) using Docker Compose with persistent volumes and `env_file`-only secrets.

---

## 1. Provision Oracle Cloud Always Free VM

1. In **Oracle Cloud Infrastructure (OCI)** Console: **Compute -> Instances -> Create Instance**.
2. Choose **Ubuntu 24.04 LTS** (or 22.04 LTS).
3. Shape: **Always Free-eligible** `VM.Standard.A1.Flex` (Ampere ARM, up to 4 OCPU / 24 GB RAM) or `VM.Standard.E2.1.Micro`.
4. Add your SSH public key and assign a Public IPv4 address.
5. In **Networking -> Virtual Cloud Networks -> Subnets -> Default Security List**, add **Ingress Rules**:
   - `0.0.0.0/0` TCP Port `80` (HTTP dashboard + `/api` + `/ws/live` via Nginx)
   - `0.0.0.0/0` TCP Port `8000` (optional direct API access)
   - Restrict TCP Port `22` (SSH) to your IP.

---

## 2. Install Docker & Open Ubuntu Firewall

SSH into the VM:

```bash
ssh ubuntu@<YOUR_OCI_PUBLIC_IP>
```

Install Docker Engine + Docker Compose plugin:

```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y ca-certificates curl git ufw
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
newgrp docker
```

Open HTTP port `80` in Ubuntu's OCI iptables rules (Oracle Cloud Ubuntu images block port 80 by default before `ufw`):

```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo netfilter-persistent save || sudo sh -c 'iptables-save > /etc/iptables/rules.v4'
```

---

## 3. Clone Repository & Configure `backend/.env` (Env-File Only)

No secrets are stored in Docker images (`.dockerignore` blocks `.env` files). Create `backend/.env` directly on the VM:

```bash
git clone <YOUR_REPO_URL> liquidation-ai
cd liquidation-ai
cp backend/.env.example backend/.env
chmod 600 backend/.env
nano backend/.env
```

Minimum recommended settings in `backend/.env`:

```env
EXCHANGE_PROVIDER=multi
BINANCE_BASE_URL=https://fapi.binance.com
BYBIT_BASE_URL=https://api.bybit.com
OKX_BASE_URL=https://www.okx.com

# Backtest-selected Telegram threshold (see reports/backtest.md)
ALERT_SCORE_THRESHOLD=90
TELEGRAM_ALERT_THRESHOLD=90

TELEGRAM_BOT_TOKEN=<your_bot_token>
TELEGRAM_CHAT_ID=<your_chat_id>
GEMINI_API_KEY=<optional_gemini_key>
```

---

## 4. Handling Binance HTTP 451 / 403 (Geo-Restriction Note)

If your Oracle Cloud region (`us-ashburn-1`, etc.) causes Binance Futures (`fapi.binance.com`) to return **HTTP 451** or **HTTP 403**, switch providers or override base URLs in `backend/.env` without modifying code:

```env
# Switch active exchange scanner/feed away from blocked Binance endpoint:
EXCHANGE_PROVIDER=bybit
# Or use OKX:
# EXCHANGE_PROVIDER=okx

# Optional custom mirror / proxy base URLs:
BINANCE_BASE_URL=https://fapi.binance.com
BYBIT_BASE_URL=https://api.bybit.com
OKX_BASE_URL=https://www.okx.com
```

Then restart only the backend and collector containers:

```bash
docker compose up -d --force-recreate backend collector
```

---

## 5. Initial Data Backfill, Train, Backtest & Launch

Run an initial 30-day backfill + train + backtest (persisted inside the `app_data` volume), then bring all services up:

```bash
docker compose build
docker compose run --rm collector python ml_training/collect_forever.py --db /app/data/market_history.db --backfill-top 100 --days 30
docker compose run --rm backend python ml_training/train.py --db /app/data/market_history.db
docker compose run --rm backend python backtest/run.py --db /app/data/market_history.db
docker compose up -d
```

Verify all containers pass healthchecks:

```bash
docker compose ps
curl -s http://127.0.0.1/api/metrics/validation | python3 -m json.tool
```

Dashboard URL: `http://<YOUR_OCI_PUBLIC_IP>/`
